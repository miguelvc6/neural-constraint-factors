#!/usr/bin/env python3
"""Audit label-blind oneOf candidate expansion on registered training rows.

The registered eight-action cache remains an immutable prefix. Training-only
validator outcomes audit support after a shared deterministic/A1/B0 expansion;
none of those outcomes chooses candidate membership.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def selected_train_rows(cache, *, limit: int, seed: int) -> tuple[list[dict], list[str], int]:
    by_key = {str(row["identity"]["source_key"]): row for row in cache.rows("train")
              if row["identity"]["constraint_type"] == "oneOf"}
    if len(by_key) != 1000:
        raise ValueError(f"Expected 1,000 registered training oneOf rows, found {len(by_key)}")
    keys = sorted(by_key, key=lambda key: (hashlib.sha256(
        f"{seed}:oneof:{key}".encode()).hexdigest(), key))
    if limit:
        keys = keys[:limit]
    chosen = sorted((by_key[key] for key in keys),
                    key=lambda row: int(row["identity"]["split_row_index"]))
    return chosen, keys, len(by_key)


def candidate_sources(context, heuristics, logits_a, logits_b):
    from modules.candidates import CandidateConfig, build_candidates, score_candidates_from_logits
    from modules.semantic_identity import ROLE_NAMES

    common = dict(context=context, heuristics=heuristics,
                  placeholder_ids=set(heuristics.placeholder_ids.values()),
                  num_target_ids=logits_a.shape[-1])
    deterministic, gold = build_candidates(
        **common, proposal_logits=torch.zeros_like(logits_a),
        cfg=CandidateConfig(topk_candidates=0, heuristic_max_candidates=30,
                            include_gold=False, max_candidates_total=80),
    )
    if gold is not None:
        raise ValueError("Gold edit was injected into deterministic candidates")
    lists = []
    for logits in (logits_a, logits_b):
        candidates, gold = build_candidates(
            **common, proposal_logits=logits,
            cfg=CandidateConfig(topk_candidates=20, heuristic_max_candidates=0,
                                include_gold=False, max_candidates_total=80),
        )
        if gold is not None:
            raise ValueError("Gold edit was injected into model candidates")
        scores = score_candidates_from_logits(logits, torch.tensor(candidates, dtype=torch.long))
        lists.append([candidates[index] for index in sorted(
            range(len(candidates)), key=lambda index: (-float(scores[index]), candidates[index])
        )])
    vocabulary = heuristics.output_vocabulary
    roles = [vocabulary.encoder.decode(getattr(context, name)) for name in ROLE_NAMES]
    focus_delete = vocabulary.encode_historical(["", "", "", *roles[:3]], roles)
    if any(value is None for value in focus_delete):
        raise ValueError("Observed focus deletion cannot be encoded")
    deterministic = [(0,) * 6, tuple(focus_delete), *deterministic]
    return deterministic, lists[0], lists[1]


def expand_preserving_first_eight(original: list[tuple[int, ...]],
                                  deterministic, a1, b0, *, cap: int,
                                  reverse: bool) -> tuple[list[tuple[int, ...]], list[str]]:
    if cap < len(original):
        raise ValueError("Expansion cap is smaller than the registered pool")
    selected = list(original)
    seen = set(selected)
    remaining = {"deterministic": list(deterministic), "a1": list(a1), "b0": list(b0)}
    order = ["deterministic", *(('b0', 'a1') if reverse else ('a1', 'b0'))]
    cursor = dict.fromkeys(order, 0)
    origins = ["registered_v2"] * len(selected)
    while len(selected) < cap:
        progress = False
        for name in order:
            candidates = remaining[name]
            while cursor[name] < len(candidates):
                candidate = tuple(map(int, candidates[cursor[name]]))
                cursor[name] += 1
                if candidate in seen:
                    continue
                if len(candidate) != 6:
                    raise ValueError("Candidate does not have six ordered slots")
                selected.append(candidate)
                origins.append(name)
                seen.add(candidate)
                progress = True
                break
            if len(selected) >= cap:
                break
        if not progress:
            break
    return selected, origins


def summarize_prefix(items: list[dict], cap: int) -> dict:
    subset = items[:cap]
    replacements = [item for item in subset if item["structural_replacement"]]
    fixes = [item for item in replacements if item["primary_fix"]]
    safe = [item for item in fixes if item["lost_checkable"] == 0
            and item["secondary_regressions"] == 0]
    return {"candidate_count": len(subset),
            "raw_primary_fix_count": sum(item["primary_fix"] for item in subset),
            "base_preserving_fix_count": sum(item["primary_fix"] and item["base_preserved"] for item in subset),
            "structural_replacement_count": len(replacements),
            "structural_fix_count": len(fixes),
            "safe_structural_fix_count": len(safe),
            "structural_fix_indices": [item["index"] for item in fixes],
            "safe_structural_fix_indices": [item["index"] for item in safe]}


def run(args) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite expanded-pool probe: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                          "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source = study / "source"
        os.chdir(source)
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        trainer = load_module("expanded_pool_trainer", study / "train_joint_consequence_pilot_v4.py")
        cache_builder = load_module("expanded_pool_builder", source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("expanded_pool_evaluation", source / "src/09_eval.py")
        probe = load_module("expanded_pool_probe", source / "scripts/train_factor_consequence_probe.py")
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy
        from modules.repair_eval import evaluate_paper_metric_instance

        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        chosen, keys, population = selected_train_rows(cache, limit=args.limit, seed=args.seed)
        configs = {
            kind: ModelConfig.from_mapping(json.loads((study / "parents" / kind / "config.json").read_text())["model_config"])
            for kind in ("a1", "b0")
        }
        graphs = {kind: trainer.load_selected_graphs(source, configs[kind], "train", chosen)[0]
                  for kind in ("a1", "b0")}
        torch.set_num_threads(args.cpu_threads)
        policy = InferencePolicy("fp32", deterministic=True)
        policy.prepare_environment()
        device = torch.device(args.device)
        policy.configure(device)
        models = {kind: evaluation.load_trained_model_for_eval(
            run_directory=study / "parents" / kind, model_cfg=configs[kind], device=device
        ).eval() for kind in ("a1", "b0")}
        repair = evaluation._maybe_prepare_repair_support(
            configs["a1"].dataset_variant, configs["a1"].min_occurrence,
            split="train", none_class=0,
        )
        symbolic = evaluation._maybe_prepare_global_support(
            configs["a1"].dataset_variant, configs["a1"].min_occurrence,
            split="train", none_class=0, strict=True, registry_dataset="full",
        )
        if repair is None or symbolic is None:
            raise RuntimeError("Original repair and symbolic support are unavailable")
        records = []
        for offset, row in enumerate(chosen, 1):
            index = int(row["identity"]["split_row_index"])
            with torch.inference_mode():
                logits = {
                    kind: models[kind].forward_for_evaluation(
                        Batch.from_data_list([graphs[kind][index]]).to(device)
                    )["edit_logits"][0].float().cpu()
                    for kind in ("a1", "b0")
                }
            reverse = bool(int(hashlib.sha256(row["identity"]["source_key"].encode()).hexdigest()[-1], 16) % 2)
            context = repair.contexts[index]
            deterministic, proposals_a1, proposals_b0 = candidate_sources(
                context, repair.heuristics, logits["a1"], logits["b0"]
            )
            reproduced, _ = cache_builder.build_shared_candidates(
                context, repair.heuristics, logits["a1"], logits["b0"], reverse=reverse
            )
            # The registered cache was generated on A30 with bf16 and 32-graph
            # batches. H100 fp32 single-graph inference can reorder proposal
            # ties. Preserve the checksum-verified cached eight exactly, and
            # record reproduction as a diagnostic rather than requiring it.
            registered = [tuple(candidate.tolist()) for candidate in row["candidates"]]
            reproduced_prefix_equal = [tuple(candidate) for candidate in reproduced] == registered
            candidates, origins = expand_preserving_first_eight(
                registered,
                deterministic, proposals_a1, proposals_b0, cap=args.cap, reverse=reverse,
            )
            source_row = symbolic.rows[index]
            details = symbolic.evaluator.evaluate_candidates(
                source_row, candidates=candidates, primary_factor_index=None
            )
            if len(details) != len(candidates):
                raise ValueError("Symbolic validator returned a different candidate count")
            primary = int(row["primary_factor_index"])
            pre = row["pre_outcome"].tolist()
            if cache_builder.encode_outcomes(details[0]["pre_checkable"], details[0]["pre_satisfied"]) != pre:
                raise ValueError("Pre-state validator outcomes differ from registered cache")
            values = []
            for candidate_index, (candidate, detail) in enumerate(zip(candidates, details)):
                if list(detail["local_constraint_ids"]) != row["factor_ids"].tolist():
                    raise ValueError("Constraint factor identity/order differs")
                outcomes = cache_builder.encode_outcomes(detail["post_checkable"], detail["post_satisfied"])
                paper = evaluate_paper_metric_instance(
                    row=source_row, evaluator=symbolic.evaluator,
                    candidate_slots=candidate, constraint_type=row["identity"]["constraint_type"],
                    row_index=index, none_class=0, details=detail,
                )
                base_preserved = bool(paper["post_base_present"])
                if candidate_index < len(registered):
                    if outcomes != row["candidate_outcome"][candidate_index].tolist():
                        raise ValueError("Registered symbolic outcomes changed")
                    if base_preserved != bool(row["base_preserved"][candidate_index]):
                        raise ValueError("Registered base-preservation label changed")
                secondary = [position for position, value in enumerate(pre) if value == 1 and position != primary]
                values.append({
                    "index": candidate_index, "origin": origins[candidate_index],
                    "slots": list(candidate), "primary_fix": outcomes[primary] == 1,
                    "base_preserved": base_preserved,
                    "structural_replacement": bool(not base_preserved
                        and len(candidate) == 6 and all(candidate)
                        and candidate[0] == candidate[3]
                        and candidate[1] == candidate[4]
                        and candidate[2] != candidate[5]),
                    "lost_checkable": sum(old != 2 and new == 2 for old, new in zip(pre, outcomes)),
                    "secondary_regressions": sum(outcomes[position] == 0 for position in secondary),
                })
            record = {"identity": row["identity"], "registered_count": len(registered),
                      "recomputed_eight_equal_registered": reproduced_prefix_equal,
                      "generated_count": len(candidates),
                      "prefixes": {str(cap): summarize_prefix(values, cap)
                                   for cap in (8, 16, 32, args.cap) if cap <= args.cap},
                      "candidates": values}
            records.append(record)
            print(json.dumps({"processed": offset, "total": len(chosen),
                              "source_key": row["identity"]["source_key"],
                              "structural_fix_at_8": record["prefixes"]["8"]["structural_fix_count"],
                              "structural_fix_at_cap": record["prefixes"][str(args.cap)]["structural_fix_count"]}), flush=True)
            atomic_json(output / "status.json", {"status": "running", "processed": offset,
                                                  "total": len(chosen),
                                                  "updated_at": datetime.now(timezone.utc).isoformat()})
        summary = {
            "stage": "train_oneof_label_blind_candidate_expansion_support",
            "interpretation_limit": "Training-only candidate support; added proposals are label-blind and validator outcomes are measured afterward. Encoded paired replacement does not establish factual correctness; no model was trained on this expanded pool.",
            "source_sha256": sha256(Path(__file__).resolve()),
            "split": "train", "registered_population_rows": population,
            "selection": {"mode": "train-oneof-sha", "limit": args.limit, "seed": args.seed,
                          "source_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest()},
            "cache_provenance": cache.provenance,
            "model_parent_checkpoint_sha256": {
                kind: sha256(study / "parents" / kind / "checkpoint.pth") for kind in models
            },
            "cap": args.cap, "rows": len(records),
            "proposal_inference": {"device": str(device), "precision": "fp32", "graph_batch_size": 1,
                                   "registered_cache_precision": "bf16", "registered_cache_graph_batch_size": 32,
                                   "registered_cache_device": "NVIDIA A30"},
            "recomputed_eight_equal_registered_rows": sum(
                record["recomputed_eight_equal_registered"] for record in records
            ),
            "prefix_support": {str(cap): {
                name: sum(record["prefixes"][str(cap)][name + "_count"] > 0 for record in records)
                for name in ("raw_primary_fix", "base_preserving_fix", "structural_replacement",
                             "structural_fix", "safe_structural_fix")}
                for cap in (8, 16, 32, args.cap) if cap <= args.cap},
        }
        atomic_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for item in records:
                stream.write(json.dumps(item, allow_nan=False) + "\n")
        atomic_json(output / "status.json", {"status": "complete",
                                              "completed_at": datetime.now(timezone.utc).isoformat(),
                                              "summary_sha256": sha256(output / "summary.json"),
                                              "rows_sha256": sha256(output / "rows.jsonl")})
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                              "error": str(error),
                                              "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument("--seed", type=int, default=91427)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    run(parser.parse_args())
