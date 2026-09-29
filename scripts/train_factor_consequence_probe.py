#!/usr/bin/env python3
"""Frozen-encoder, common-pool consequence probes; never reads test data.

Outcomes are 0=violated, 1=satisfied, 2=unknown. This is a representation
probe: neither parent encoder nor its pressure pathway is retrained.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
import torch.nn.functional as F

SCHEMA_VERSION = 1
FEATURES = ("a1_factor_states", "b0_graph", "b0_scope_features", "factor_metadata", "candidate_edit")
OUTCOMES = ["violated", "satisfied", "unknown"]
RISK_CONTRACT = "primary_not_satisfied+0.5*mean_secondary_pre_satisfied_post_not_satisfied+base_disappearance"


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_row(row, split):
    if split not in {"train", "val"} or row["identity"]["split"] != split:
        raise ValueError("Only matching train/val cache rows are supported")
    labels = row["candidate_outcome"]
    if labels.ndim != 2 or min(labels.shape) < 1:
        raise ValueError("Expected nonempty candidate x factor labels")
    c, f = labels.shape
    if labels.dtype != torch.long or not bool(((labels >= 0) & (labels <= 2)).all()):
        raise ValueError("Outcome labels must be int64 in [0, 2]")
    if row["factor_type"].shape != (f,) or row["pre_outcome"].shape != (f,):
        raise ValueError("Factor alignment mismatch")
    if not 0 <= int(row["primary_factor_index"]) < f:
        raise ValueError("Invalid primary factor")
    for name in FEATURES:
        value = row[name]
        if not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"Non-finite or non-floating feature {name}")
        expected = c if name == "candidate_edit" else f
        if name == "b0_graph":
            if value.ndim != 1:
                raise ValueError("b0_graph must be one vector")
        elif value.ndim != 2 or value.shape[0] != expected:
            raise ValueError(f"Feature alignment mismatch: {name}")
    for name in ("a1_scores", "b0_scores"):
        if row[name].shape != (c,) or not bool(torch.isfinite(row[name]).all()):
            raise ValueError(f"Invalid candidate scores: {name}")
    if row["base_preserved"].shape != (c,):
        raise ValueError("Base preservation alignment mismatch")
    if row["a1_existing_post_logits"].shape != (c, f) or not bool(torch.isfinite(row["a1_existing_post_logits"]).all()):
        raise ValueError("Existing post-head logits are invalid")
    return c, f


class Cache:
    def __init__(self, directory=None, *, train_directory=None, val_directory=None, validation_only=False):
        roots = {"train": train_directory or directory, "val": val_directory or directory}
        self.paths = {}
        self.receipts = {}
        self.provenance = {"chunks": {}}
        contracts = []
        for split in (("val",) if validation_only else ("train", "val")):
            if roots[split] is None:
                raise ValueError(f"Missing {split} cache root")
            root = Path(roots[split]).resolve()
            paths = sorted((root / split).glob("chunk-*.pt"))
            if not paths or not (root / split / "summary.json").exists():
                raise ValueError(f"Incomplete {split} cache")
            contract = json.loads((root / "manifest.json").read_text())
            contracts.append(contract)
            manifest = root / split / "manifest.json"
            split_manifest = json.loads(manifest.read_text())
            summary = json.loads((root / split / "summary.json").read_text())
            if summary.get("status") != "complete" or summary.get("split") != split:
                raise ValueError(f"Incomplete or mismatched {split} summary")
            if split_manifest.get("cache_contract_sha256") != digest_json(contract):
                raise ValueError("Cache root contract does not match split manifest")
            if summary.get("manifest_sha256") != sha256(manifest):
                raise ValueError("Cache split manifest hash does not match completion summary")
            listed = summary["chunks"]
            if [p.name for p in paths] != [r["path"] for r in listed]:
                raise ValueError("Cache chunks do not match complete manifest list")
            receipts, position, hashes = {}, 0, {}
            for path, entry in zip(paths, listed):
                receipt = json.loads(path.with_suffix(".json").read_text())
                actual = sha256(path)
                if (receipt.get("schema_version") != SCHEMA_VERSION or receipt.get("split_manifest_sha256") != digest_json(split_manifest)
                        or receipt.get("begin") != position or receipt.get("end", 0) <= position
                        or receipt.get("end") - position != entry["rows"]
                        or actual != receipt.get("sha256") or actual != entry["sha256"]
                        or path.stat().st_size != receipt.get("bytes")):
                    raise ValueError(f"Cache chunk receipt integrity failed: {path}")
                position = receipt["end"]
                receipts[path.name] = receipt
                hashes[path.name] = actual
            if position != summary.get("rows"):
                raise ValueError("Cache row total does not match completion summary")
            self.paths[split], self.receipts[split] = paths, receipts
            self.provenance["chunks"][split] = hashes
            self.provenance[f"{split}_root_manifest_sha256"] = sha256(root / "manifest.json")
            self.provenance[f"{split}_manifest_sha256"] = sha256(manifest)
        if any(contract != contracts[0] for contract in contracts[1:]):
            raise ValueError("Train and validation cache extraction contracts differ")

    def rows(self, split, seed=None):
        if split not in self.paths:
            raise ValueError("Test data is forbidden in this probe")
        rng = random.Random(seed)
        paths = list(self.paths[split])
        if seed is not None:
            rng.shuffle(paths)
        for path in paths:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"Unsupported cache schema at {path}")
            rows = payload["rows"]
            receipt = self.receipts[split][path.name]
            if len(rows) != receipt["end"] - receipt["begin"] or digest_json([r["identity"] for r in rows]) != receipt["row_identities_sha256"]:
                raise ValueError(f"Cache payload row count/identity receipt mismatch: {path}")
            order = list(range(len(rows)))
            if seed is not None:
                rng.shuffle(order)
            for index in order:
                row = rows[index]
                validate_row(row, split)
                yield row


def collect_training_statistics(cache, weight_cap=20.0):
    """Fit normalization and family/outcome weights on training rows only.

    Label counts use 1/(num_candidates*num_factors) within each source graph.
    Inverse counts then balance observed outcomes within each family and families
    overall. Unobserved train classes receive zero weight, never validation data.
    """
    moments = {}
    counts = defaultdict(lambda: torch.zeros(3, dtype=torch.float64))
    identities, nrows = set(), 0
    for row in cache.rows("train"):
        key = str(row["identity"]["source_key"])
        if key in identities:
            raise ValueError("Duplicate training source identity")
        identities.add(key)
        c, f = row["candidate_outcome"].shape
        for name in FEATURES:
            x = row[name].double().reshape(-1, row[name].shape[-1])
            if name not in moments:
                moments[name] = [torch.zeros(x.shape[1], dtype=torch.float64), torch.zeros(x.shape[1], dtype=torch.float64), 0]
            moments[name][0] += x.sum(0)
            moments[name][1] += x.square().sum(0)
            moments[name][2] += x.shape[0]
        for factor, family in enumerate(row["factor_type"].tolist()):
            counts[int(family)] += torch.bincount(row["candidate_outcome"][:, factor], minlength=3).double() / (c * f)
        nrows += 1
    if not nrows:
        raise ValueError("Empty training cache")
    types = sorted(counts)
    normalizers = {}
    for name, (total, squares, count) in moments.items():
        mean = total / count
        std = (squares / count - mean.square()).clamp_min(0).sqrt().clamp_min(1e-5)
        normalizers[name] = {"mean": mean.float(), "std": std.float()}
    class_weights, priors = [], []
    for family in types:
        count = counts[family]
        present = count > 0
        weight = torch.zeros(3)
        weight[present] = (nrows / (len(types) * int(present.sum()) * count[present])).float()
        class_weights.append(weight)
        priors.append((count / count.sum()).float())
    validation_ids = set()
    for row in cache.rows("val"):
        key = str(row["identity"]["source_key"])
        if key in identities or key in validation_ids:
            raise ValueError("Train/validation source overlap or duplicate validation identity")
        validation_ids.add(key)
        if not set(row["factor_type"].tolist()).issubset(types):
            raise ValueError("Validation contains a family absent from training")
    raw_weights = torch.stack(class_weights)
    return {"normalizers": normalizers, "types": types, "raw_weights": raw_weights,
            "weights": raw_weights.clamp(max=weight_cap), "weight_cap": weight_cap,
            "priors": torch.stack(priors), "train_rows": nrows, "val_rows": len(validation_ids),
            "weighted_label_counts": {str(k): v.tolist() for k, v in counts.items()},
            "train_source_sha256": hashlib.sha256("\n".join(sorted(identities)).encode()).hexdigest(),
            "val_source_sha256": hashlib.sha256("\n".join(sorted(validation_ids)).encode()).hexdigest()}


class ConsequenceHead(nn.Module):
    def __init__(self, model, dimensions, types, budget=1_000_000, dropout=0.1):
        super().__init__()
        self.kind, self.types = model, list(types)
        self.lookup = {family: index for index, family in enumerate(types)}
        common = dimensions["factor_metadata"] + dimensions["candidate_edit"]
        if model == "a1":
            self.input_dim = common + dimensions["a1_factor_states"]
            number = len(types)
        elif model == "b0":
            self.input_dim = common + dimensions["b0_graph"] + dimensions["b0_scope_features"] + len(types)
            number = 1
        else:
            raise ValueError("model must be a1 or b0")
        self.hidden = (int(budget) // number - 3) // (self.input_dim + 4)
        if self.hidden < 4:
            raise ValueError("Parameter budget too small")
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(self.input_dim, self.hidden), nn.ReLU(),
                                                 nn.Dropout(dropout), nn.Linear(self.hidden, 3)) for _ in range(number)])

    def forward(self, features, families):
        if self.kind == "b0":
            return self.heads[0](features)
        result = features.new_zeros((features.shape[0], 3))
        for family in torch.unique(families).tolist():
            mask = families == family
            result[mask] = self.heads[int(family)](features[mask])
        return result


def prepare_row(row, model, statistics, device):
    c, f = row["candidate_outcome"].shape
    norm = {}
    for name in FEATURES:
        normalizer = statistics["normalizers"][name]
        norm[name] = ((row[name].float() - normalizer["mean"]) / normalizer["std"]).to(device)
    lookup = {family: index for index, family in enumerate(statistics["types"])}
    family = torch.tensor([lookup[int(t)] for t in row["factor_type"].tolist()], device=device)
    parts = [norm["factor_metadata"].unsqueeze(0).expand(c, -1, -1), norm["candidate_edit"].unsqueeze(1).expand(-1, f, -1)]
    if model == "a1":
        parts.append(norm["a1_factor_states"].unsqueeze(0).expand(c, -1, -1))
    else:
        parts.extend([norm["b0_scope_features"].unsqueeze(0).expand(c, -1, -1),
                      norm["b0_graph"].reshape(1, 1, -1).expand(c, f, -1),
                      F.one_hot(family, len(lookup)).float().unsqueeze(0).expand(c, -1, -1)])
    return torch.cat(parts, -1).reshape(c * f, -1), family.repeat(c), row["candidate_outcome"].reshape(-1).to(device)


def probabilities_checked(logits, weights=None, families=None):
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Non-finite consequence logits")
    corrected = logits.float()
    if weights is not None:
        effective = weights.to(logits.device)[families]
        corrected = corrected - effective.clamp_min(1e-12).log()
        corrected = corrected.masked_fill(effective <= 0, -torch.inf)
    probabilities = corrected.softmax(-1)
    if not bool(torch.isfinite(probabilities).all()) or not torch.allclose(probabilities.sum(-1), torch.ones_like(probabilities[..., 0]), atol=1e-5):
        raise FloatingPointError("Invalid consequence probabilities")
    return probabilities


def candidate_risks(probabilities, row):
    """Conservative bounded-outcome risk; unknown is not treated as satisfied."""
    primary = int(row["primary_factor_index"])
    result = 1 - probabilities[:, primary, 1]
    eligible = row["pre_outcome"] == 1
    eligible[primary] = False
    if bool(eligible.any()):
        result = result + 0.5 * (1 - probabilities[:, eligible, 1]).mean(-1)
    return result + (~row["base_preserved"].bool()).float()


def selection_metrics(probabilities, row, prior_weights=(0.0, 0.05)):
    truth = F.one_hot(row["candidate_outcome"], 3).float()
    actual_risk = candidate_risks(truth, row)
    predicted_risk = candidate_risks(probabilities, row)
    prior = row["b0_scores"].float() - row["b0_scores"].float().max()
    result = {}
    for weight in prior_weights:
        index = int((predicted_risk - float(weight) * prior).argmin())
        difference = float(actual_risk[index] - actual_risk.min())
        spread = float(actual_risk.max() - actual_risk.min())
        actual_utility_cost = actual_risk - float(weight) * prior
        utility_regret = float(actual_utility_cost[index] - actual_utility_cost.min())
        utility_spread = float(actual_utility_cost.max() - actual_utility_cost.min())
        labels = row["candidate_outcome"][index]
        pre = row["pre_outcome"]
        primary = int(row["primary_factor_index"])
        secondary = pre == 1
        secondary[primary] = False
        known = pre != 2
        result[str(weight)] = {"candidate_index": index, "risk": float(actual_risk[index]),
            "oracle_risk": float(actual_risk.min()), "regret": difference,
            "normalized_regret": difference / spread if spread > 0 else 0.0,
            "combined_utility_regret": utility_regret,
            "normalized_combined_utility_regret": utility_regret / utility_spread if utility_spread > 0 else 0.0,
            "risk_contrast": spread > 0, "primary_fix": int(labels[primary] == 1),
            "base_preserved": int(row["base_preserved"][index]),
            "eppf": int(labels[primary] == 1 and row["base_preserved"][index]),
            "secondary_regressions": int(((labels == 0) & secondary).sum()),
            "secondary_eligible": int((secondary & (labels != 2)).sum()),
            "lost_checkable": int(((labels == 2) & known).sum()),
            "pre_checkable": int(known.sum())}
        if "candidate_events" in row:
            result[str(weight)]["validator_events"] = row["candidate_events"][index]
        if "candidate_fidelity" in row:
            result[str(weight)]["fidelity"] = row["candidate_fidelity"][index]
    return result


def known_contrast_accuracy(probabilities, labels):
    """Within-factor satisfied-versus-violated candidate ranking; ties score 1/2."""
    values = []
    for factor in range(labels.shape[1]):
        positive = probabilities[labels[:, factor] == 1, factor, 1]
        negative = probabilities[labels[:, factor] == 0, factor, 1]
        if positive.numel() and negative.numel():
            difference = positive[:, None] - negative[None, :]
            values.append(float(((difference > 0).float() + 0.5 * (difference == 0).float()).mean()))
    return sum(values) / len(values) if values else None


class ClassificationMetrics:
    def __init__(self):
        self.by_type = defaultdict(lambda: {"confusion": torch.zeros(3, 3, dtype=torch.long), "nll": 0.0,
            "brier": 0.0, "count": 0, "bins_count": torch.zeros(10), "bins_conf": torch.zeros(10), "bins_correct": torch.zeros(10)})

    def add(self, probabilities, labels, families, known_only=False):
        p, y = probabilities.reshape(-1, 3).cpu(), labels.reshape(-1).cpu()
        types = families.repeat(labels.shape[0]).cpu()
        for family in torch.unique(types).tolist():
            mask = types == family
            if known_only:
                mask &= y != 2
            q, target = p[mask], y[mask]
            if not target.numel():
                continue
            stat = self.by_type[int(family)]
            confidence, prediction = q.max(-1)
            stat["confusion"] += torch.bincount(3 * target + prediction, minlength=9).reshape(3, 3)
            stat["count"] += target.numel()
            stat["nll"] += float(-q.gather(1, target[:, None]).clamp_min(1e-7).log().sum())
            stat["brier"] += float((q - F.one_hot(target, 3)).square().sum())
            bins = (confidence * 10).long().clamp(max=9)
            stat["bins_count"].index_add_(0, bins, torch.ones_like(confidence))
            stat["bins_conf"].index_add_(0, bins, confidence)
            stat["bins_correct"].index_add_(0, bins, (prediction == target).float())

    def summary(self):
        output = {}
        for family, stat in self.by_type.items():
            matrix = stat["confusion"].double()
            support, predictions = matrix.sum(1), matrix.sum(0)
            present = support > 0
            recall = matrix.diag() / support.clamp_min(1)
            f1 = 2 * matrix.diag() / (support + predictions).clamp_min(1)
            bins = stat["bins_count"]
            ece = ((stat["bins_conf"] - stat["bins_correct"]).abs().sum() / stat["count"])
            output[str(family)] = {"count": stat["count"], "confusion": matrix.long().tolist(),
                "nll": stat["nll"] / stat["count"], "brier": stat["brier"] / stat["count"],
                "balanced_accuracy": float(recall[present].mean()), "macro_f1": float(f1[present].mean()),
                "ece_10bin": float(ece), "supported_classes": present.nonzero().view(-1).tolist(),
                "calibration_bins": {"count": bins.tolist(), "confidence_sum": stat["bins_conf"].tolist(), "correct_sum": stat["bins_correct"].tolist()}}
        macro = {metric: sum(v[metric] for v in output.values()) / len(output) if output else None
                 for metric in ("nll", "brier", "balanced_accuracy", "macro_f1", "ece_10bin")}
        return {"per_family": output, "macro_family": macro}


def aggregate_rows(rows):
    contrast = [r["known_contrast_accuracy"] for r in rows if r["known_contrast_accuracy"] is not None]
    result = {"rows": len(rows), "informative_rows": len(contrast),
              "known_contrast_accuracy": sum(contrast) / len(contrast) if contrast else None, "selection": {}}
    for weight in rows[0]["selection"]:
        selected = [r["selection"][weight] for r in rows]
        result["selection"][weight] = {key: sum(r[key] for r in selected) / len(selected)
            for key in ("risk", "oracle_risk", "regret", "normalized_regret", "combined_utility_regret",
                        "normalized_combined_utility_regret", "risk_contrast", "primary_fix", "base_preserved", "eppf")}
        for numerator, denominator, name in (("secondary_regressions", "secondary_eligible", "secondary_regression_rate"),
                                            ("lost_checkable", "pre_checkable", "checkability_loss_rate")):
            n, d = sum(r[numerator] for r in selected), sum(r[denominator] for r in selected)
            result["selection"][weight][name] = {"numerator": n, "denominator": d, "value": n / d if d else None}
        if all("fidelity" in record for record in selected):
            counts = {key: sum(action[key] for record in selected for action in record["fidelity"]["actions"].values()) for key in ("tp", "fp", "fn")}
            denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
            result["selection"][weight]["historical_fidelity"] = {**counts, "micro_f1": 2 * counts["tp"] / denominator if denominator else 0.0}
        if all("validator_events" in record for record in selected):
            events = {}
            for key in selected[0]["validator_events"]:
                n = sum(r["validator_events"][key]["numerator"] for r in selected)
                d = sum(r["validator_events"][key]["denominator"] for r in selected)
                events[key] = {"numerator": n, "denominator": d, "value": n / d if d else None}
            result["selection"][weight]["canonical_validator_metrics_unweighted"] = events
    return result


@torch.no_grad()
def evaluate(model, cache, statistics, device, prior_weights, controls=False):
    model.eval()
    metrics = defaultdict(ClassificationMetrics)
    records = defaultdict(list)
    lookup = {family: index for index, family in enumerate(statistics["types"])}
    for row in cache.rows("val"):
        x, family, _ = prepare_row(row, model.kind, statistics, device)
        c, f = row["candidate_outcome"].shape
        probabilities = {"learned": probabilities_checked(model(x, family), statistics["weights"], family).reshape(c, f, 3).cpu()}
        if controls:
            existing = row["a1_existing_post_logits"].float().sigmoid()
            probabilities["a1_existing_binary_head"] = torch.stack([1 - existing, existing, torch.zeros_like(existing)], -1)
            probabilities["train_family_class_prior"] = statistics["priors"][[lookup[int(t)] for t in row["factor_type"]]].unsqueeze(0).expand(c, -1, -1)
            probabilities["exact_symbolic_pool"] = F.one_hot(row["candidate_outcome"], 3).float()
        for name, probability in probabilities.items():
            metrics[name].add(probability, row["candidate_outcome"], row["factor_type"], known_only=name == "a1_existing_binary_head")
            records[name].append({"identity": row["identity"], "candidate_count": c,
                "unknown_pairs": int((row["candidate_outcome"] == 2).sum()),
                "known_contrast_accuracy": known_contrast_accuracy(probability, row["candidate_outcome"]),
                "selection": selection_metrics(probability, row, prior_weights)})
        if controls:
            for name, scores in (("original_b0_proposal", row["b0_scores"]), ("original_a1_proposal", row["a1_scores"])):
                index = int(scores.argmax())
                truth = F.one_hot(row["candidate_outcome"], 3).float()
                # Base preservation is itself a risk term, so directly obtain the
                # original index's metrics from a single-candidate view instead.
                single = {**row, "candidate_outcome": row["candidate_outcome"][index:index + 1],
                    "base_preserved": row["base_preserved"][index:index + 1], "b0_scores": torch.zeros(1)}
                if "candidate_events" in row:
                    single["candidate_events"] = row["candidate_events"][index:index + 1]
                if "candidate_fidelity" in row:
                    single["candidate_fidelity"] = row["candidate_fidelity"][index:index + 1]
                selected = selection_metrics(truth[index:index + 1], single, (0.0,))["0.0"]
                risks = candidate_risks(truth, row)
                regret, spread = float(risks[index] - risks.min()), float(risks.max() - risks.min())
                selected.update(candidate_index=index, oracle_risk=float(risks.min()), regret=regret,
                                normalized_regret=regret / spread if spread else 0.0, risk_contrast=spread > 0,
                                combined_utility_regret=regret, normalized_combined_utility_regret=regret / spread if spread else 0.0)
                records[name].append({"identity": row["identity"], "candidate_count": c,
                                     "known_contrast_accuracy": None, "selection": {"0.0": selected}})
    summary = {}
    for name, rows in records.items():
        summary[name] = aggregate_rows(rows)
        if name in metrics:
            summary[name]["classification"] = metrics[name].summary()
        if name == "a1_existing_binary_head":
            summary[name]["classification_support"] = {"classes": ["violated", "satisfied"],
                "unknown_class": "unsupported", "excluded_unknown_pairs": sum(r["unknown_pairs"] for r in rows),
                "selection_limitation": "Uses the binary satisfied probability; does not model unknown as a separate class"}
    return summary, records


def train_epoch(model, cache, statistics, optimizer, device, epoch_seed, batch_rows):
    model.train()
    weights = statistics["weights"].to(device)
    losses, rows_in_batch, total_rows, total = [], 0, 0, 0.0
    optimizer.zero_grad(set_to_none=True)

    def step():
        loss = torch.stack(losses).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(loss.detach()), float(norm)

    for row in cache.rows("train", seed=epoch_seed):
        x, family, labels = prepare_row(row, model.kind, statistics, device)
        logits = model(x, family)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Non-finite training logits")
        loss = (F.cross_entropy(logits, labels, reduction="none") * weights[family, labels]).mean()
        losses.append(loss)
        rows_in_batch += 1
        if rows_in_batch == batch_rows:
            value, _ = step()
            total += value * rows_in_batch
            total_rows += rows_in_batch
            losses.clear()
            rows_in_batch = 0
    if losses:
        value, _ = step()
        total += value * rows_in_batch
        total_rows += rows_in_batch
    return total / total_rows


def run(args):
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing probe run: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.set_num_threads(args.cpu_threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if args.evaluate_only:
            return evaluate_checkpoint(args, output)
        cache = Cache(args.cache_dir, train_directory=args.train_cache, val_directory=args.val_cache)
        statistics = collect_training_statistics(cache, args.weight_cap)
        dimensions = {k: len(v["mean"]) for k, v in statistics["normalizers"].items()}
        device = torch.device(args.device)
        model = ConsequenceHead(args.model, dimensions, statistics["types"], args.parameter_budget, args.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        parameter_count = sum(p.numel() for p in model.parameters())
        config = {**vars(args), "actual_parameters": parameter_count, "hidden": model.hidden,
                  "input_dim": model.input_dim, "dimensions": dimensions, "types": statistics["types"],
                  "outcomes": OUTCOMES, "risk_contract": RISK_CONTRACT, "checkpoint_selection": "validation_macro_family_nll",
                  "probability_correction": "subtract_log_effective_training_class_weight; absent_training_classes_zero_probability",
                  "cache_provenance": cache.provenance, "source_sha256": sha256(__file__),
                  "torch_version": torch.__version__, "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  "interpretation": "frozen_parent_representation_probe_not_architecture_or_generalization_claim"}
        atomic_torch(output / "training_statistics.pt", statistics)
        config["training_statistics_sha256"] = sha256(output / "training_statistics.pt")
        atomic_json(output / "config.json", config)
        curve, best, stale, started = [], math.inf, 0, time.time()
        for epoch in range(1, args.epochs + 1):
            tick = time.time()
            train_loss = train_epoch(model, cache, statistics, optimizer, device, args.seed + 1000 * epoch, args.batch_rows)
            validation, _ = evaluate(model, cache, statistics, device, args.prior_weights)
            criterion = validation["learned"]["classification"]["macro_family"]["nll"]
            record = {"epoch": epoch, "train_weighted_ce": train_loss, "validation": validation,
                      "seconds": time.time() - tick, "elapsed_seconds": time.time() - started}
            curve.append(record)
            checkpoint = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "config": config, "validation_macro_family_nll": criterion,
                          "rng": {"torch_cpu": torch.get_rng_state(), "python": random.getstate(),
                                  "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
            atomic_torch(output / "last.pt", checkpoint)
            if criterion < best:
                best, stale = criterion, 0
                atomic_torch(output / "best.pt", checkpoint)
            else:
                stale += 1
            atomic_json(output / "learning_curve.json", curve)
            atomic_json(output / "status.json", {"status": "running", "epoch": epoch, "best_nll": best,
                                                  "elapsed_seconds": time.time() - started})
            print(json.dumps({"epoch": epoch, "train_ce": train_loss, "val_macro_nll": criterion, "seconds": record["seconds"]}), flush=True)
            if stale >= args.patience:
                break
        checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        summary, records = evaluate(model, cache, statistics, device, args.prior_weights, controls=True)
        train_root = Path(args.train_cache or args.cache_dir).resolve()
        train_manifest = json.loads((train_root / "manifest.json").read_text())
        grouped = str(train_manifest.get("dataset_variant", "")).startswith("grouped_")
        caveats = (
            ["Grouped checkpoint-selection data are development data; confirmation remains sealed",
             "Frozen grouped parents were trained on the permitted historical-training split"]
            if grouped else
            ["Balanced diagnostic sample, not population-weighted repair estimates",
             "Frozen parent encoders were trained on the full original training population"]
        )
        caveats.extend(["Existing A1 head is binary and cannot predict unknown",
                        "Exact symbolic control scores only the shared finite candidate pool"])
        atomic_json(output / "summary.json", {"status": "complete", "best_epoch": checkpoint["epoch"],
            "config": config, "metrics": summary, "elapsed_seconds": time.time() - started,
            "caveats": caveats})
        records_path = output / "validation_rows.jsonl"
        with records_path.open("w") as stream:
            for name, rows in records.items():
                for row in rows:
                    stream.write(json.dumps({"method": name, **row}, allow_nan=False) + "\n")
        atomic_json(output / "status.json", {"status": "complete", "best_epoch": checkpoint["epoch"],
            "summary_sha256": sha256(output / "summary.json"), "best_checkpoint_sha256": sha256(output / "best.pt"),
            "validation_rows_sha256": sha256(records_path), "elapsed_seconds": time.time() - started})
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        raise


def evaluate_checkpoint(args, output):
    checkpoint_path = Path(args.evaluate_only).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    statistics_path = checkpoint_path.parent / "training_statistics.pt"
    if sha256(statistics_path) != config["training_statistics_sha256"]:
        raise ValueError("Training statistics checkpoint provenance mismatch")
    statistics = torch.load(statistics_path, map_location="cpu", weights_only=False)
    cache = Cache(args.cache_dir, val_directory=args.val_cache, validation_only=True)
    expected = config["cache_provenance"]
    for key in ("val_root_manifest_sha256", "val_manifest_sha256"):
        if cache.provenance[key] != expected[key]:
            raise ValueError(f"Canonical evaluation cache changed: {key}")
    if cache.provenance["chunks"]["val"] != expected["chunks"]["val"]:
        raise ValueError("Canonical validation chunk content changed")
    device = torch.device(args.device)
    model = ConsequenceHead(config["model"], config["dimensions"], config["types"],
                            config["parameter_budget"], config["dropout"]).to(device)
    model.load_state_dict(checkpoint["model"])
    summary, records = evaluate(model, cache, statistics, device, config["prior_weights"], controls=True)
    result = {"status": "complete", "evaluation_only": True, "checkpoint_sha256": sha256(checkpoint_path),
        "training_statistics_sha256": sha256(statistics_path), "best_epoch": checkpoint["epoch"],
        "config": config, "metrics": summary, "evaluation_source_sha256": sha256(__file__),
        "evaluation_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "evaluation_torch_version": torch.__version__, "cache_provenance": cache.provenance}
    atomic_json(output / "summary.json", result)
    records_path = output / "validation_rows.jsonl"
    with records_path.open("w") as stream:
        for name, rows in records.items():
            for row in rows:
                stream.write(json.dumps({"method": name, **row}, allow_nan=False) + "\n")
    atomic_json(output / "status.json", {"status": "complete", "evaluation_only": True,
        "summary_sha256": sha256(output / "summary.json"), "validation_rows_sha256": sha256(records_path)})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", help="Combined cache root; alternatively supply separate roots")
    p.add_argument("--train-cache")
    p.add_argument("--val-cache")
    p.add_argument("--evaluate-only", metavar="CHECKPOINT", help="Evaluate saved best.pt on exactly the canonical val cache")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", choices=("a1", "b0"), default="a1")
    p.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-rows", type=int, default=16)
    p.add_argument("--parameter-budget", type=int, default=1_000_000)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--weight-cap", type=float, default=20.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--prior-weights", type=float, nargs="+", default=[0.0, 0.05])
    return p


if __name__ == "__main__":
    run(parser().parse_args())
