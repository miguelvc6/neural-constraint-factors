#!/usr/bin/env python3
"""Report the declared A1/B0 action-ranking contrast across all model seeds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time


REPOSITORY = Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
RUNTIME = Path(".runtime/factor-consequence-20260928")
TRANSFER = RUNTIME / "grouped_action_pathway_transfer_v1"
REMOTE_EVAL = RUNTIME / "grouped_action_aux_replication_v1_eval_v1"
SEED42_PAIRED = RUNTIME / "grouped_repair_preservation_mixed_pairs_seed42_v1.json"
SEED42_PAIRED_SHA256 = "3eb094ae1ba63cef4e1dbf0556fb00dc8c9c51fe351c972c62524e35c2020143"
LOCAL_EVALS = {
    "graph_only": RUNTIME / "grouped_safe_existence_aux_seed42_v1_eval_v1",
    "graph_plus_action": RUNTIME / "grouped_repair_preservation_aux_seed42_v1_eval_v1",
    "labels": RUNTIME / "grouped_event_repairability_head_seed42_v1",
}
ROLES = {"selection_event": 7510, "selection_ordinary": 612}
SEEDS = (42, 43, 44)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checked_evaluation(root: Path, *, needs_summary: bool = True) -> tuple[dict, dict, dict | None]:
    status = read_json(root / "status.json")
    if status.get("status") != "complete":
        raise ValueError(f"Evaluation is incomplete: {root}")
    for name, expected in status.items():
        if name.endswith("_sha256"):
            filename = name[:-7]
            if Path(filename).name != filename or sha256(root / filename) != expected:
                raise ValueError(f"Evaluation artifact differs: {root}/{filename}")
    provenance = read_json(root / "provenance.json")
    if provenance.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("Evaluation source checkout differs")
    return status, provenance, read_json(root / "summary.json") if needs_summary else None


def normalize_pair(seed: int, paired: dict) -> dict:
    rows = paired["mixed_event_rows"] if seed == 42 else paired["rows"]
    groups = paired["canonical_subject_groups"]
    if (not isinstance(rows, int) or not isinstance(groups, int) or not 0 <= groups <= rows or
            (rows > 0 and groups == 0)):
        raise ValueError("Invalid informative population")
    result = {"seed": seed, "informative_rows": rows, "canonical_subject_groups": groups}
    for form, destination in (("max_product", "primary_product"),
                              ("max_min", "minimum_score_sensitivity")):
        item = paired["forms"][form]
        means = item["mean_pair_accuracy"]
        required = {f"{arm}_{variant}" for arm in ("a1", "b0")
                    for variant in ("graph_only", "graph_plus_action")}
        if set(means) != required:
            raise ValueError("Ranking conditions differ")
        if rows and any(value is None or not math.isfinite(value) or not 0 <= value <= 1
                        for value in means.values()):
            raise ValueError("Invalid pair accuracy")
        if not rows and any(value is not None for value in means.values()):
            raise ValueError("Pair accuracy exists without informative rows")
        if seed == 42:
            contrast = item["contrasts"]["action_a1_minus_b0"]
            delta, ci = contrast["observed"], contrast["paired_subject_bootstrap_ci95"]
        else:
            delta, ci = item["a1_minus_b0_graph_plus_action"], item["paired_subject_bootstrap_ci95"]
        expected = means["a1_graph_plus_action"] - means["b0_graph_plus_action"] if rows else None
        if ((delta is None) != (expected is None) or
                (delta is not None and (not math.isfinite(delta) or abs(delta - expected) > 1e-12)) or
                (rows and (ci is None or len(ci) != 2 or not all(math.isfinite(x) for x in ci) or ci[0] > ci[1]))):
            raise ValueError("Ranking contrast or interval differs")
        a1_gain = means["a1_graph_plus_action"] - means["a1_graph_only"] if rows else None
        b0_gain = means["b0_graph_plus_action"] - means["b0_graph_only"] if rows else None
        result[destination] = {"mean_pair_accuracy": means,
            "a1_minus_b0_action": delta, "paired_subject_ci95": ci,
            "a1_action_gain": a1_gain, "b0_action_gain": b0_gain,
            "descriptive_difference_in_action_gain": a1_gain - b0_gain if rows else None}
    return result


def policy_diagnostics(root: Path, summary: dict, *, seed42: bool,
                       variant: str | None = None) -> dict:
    result = {}
    for role, count in ROLES.items():
        result[role] = {}
        for arm in ("a1", "b0"):
            result[role][arm] = {}
            for condition in ([variant] if seed42 else ("graph_only", "graph_plus_action")):
                filename = f"{role}_{arm}_rows.jsonl" if seed42 else f"{role}_{arm}_{condition}_rows.jsonl"
                keys, supported, selected_safe, loss_supported, loss_unsupported = set(), 0, 0, 0, 0
                with (root / filename).open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["source_key"] in keys:
                            raise ValueError("Repeated evaluation source key")
                        keys.add(row["source_key"])
                        safe = bool(row["safe_exists"])
                        supported += safe
                        selected_safe += bool(row["selected_safe"]["max_product"]) and safe
                        loss = bool(row["selected_checkability_loss"]["max_product"])
                        loss_supported += loss and safe
                        loss_unsupported += loss and not safe
                if len(keys) != count:
                    raise ValueError("Evaluation population differs")
                item = summary[role][arm]["fine_tuned" if seed42 else condition]
                if item["rows"] != count or item["safe_supported_rows"] != supported:
                    raise ValueError("Summary and row support differ")
                if (item["max_product"]["selected_safe_on_supported"] != selected_safe or
                        item["max_product"]["selected_checkability_loss_rows"] != loss_supported + loss_unsupported):
                    raise ValueError("Summary and row policy counts differ")
                result[role][arm][condition] = {
                    "rows": count, "safe_supported_rows": supported,
                    "selected_safe_on_supported_product": selected_safe,
                    "checkability_loss_supported_product": loss_supported,
                    "checkability_loss_unsupported_product": loss_unsupported,
                    "safe_availability_auroc_noisy_or": item["noisy_or_product"]["graph_safe_support_auroc"],
                    "safe_availability_brier_noisy_or": item["noisy_or_product"]["brier"]}
    return result


def checked_seed42(repository: Path) -> tuple[dict, dict]:
    path = repository / SEED42_PAIRED
    if sha256(path) != SEED42_PAIRED_SHA256:
        raise ValueError("Original inspected seed-42 contrast differs")
    paired = read_json(path)
    if paired.get("status") != "complete" or paired.get("bootstrap", {}).get("draws") != 2000:
        raise ValueError("Original seed-42 analysis is incomplete")
    record = normalize_pair(42, paired)
    record["policy_diagnostics"] = {role: {arm: {} for arm in ("a1", "b0")} for role in ROLES}
    receipts = {"paired_sha256": sha256(path)}
    for variant, relative in LOCAL_EVALS.items():
        root = repository / relative
        status, provenance, summary = checked_evaluation(root, needs_summary=variant != "labels")
        if (sha256(root / "status.json") != paired["input_status_sha256"][variant] or
                provenance["selection_parquet_sha256"] != paired["selection_parquet_sha256"]):
            raise ValueError("Original seed-42 evaluator receipt differs")
        receipts[variant + "_status_sha256"] = sha256(root / "status.json")
        if variant != "labels":
            policies = policy_diagnostics(root, summary, seed42=True, variant=variant)
            for role in ROLES:
                for arm in ("a1", "b0"):
                    record["policy_diagnostics"][role][arm].update(policies[role][arm])
    receipts["selection_parquet_sha256"] = paired["selection_parquet_sha256"]
    return record, receipts


def report(records: list[dict]) -> str:
    def fmt(value):
        return "n/a" if value is None else f"{100 * value:.2f}"
    lines = ["# Action-supervision A1/B0 model-seed replication", "",
        "Product-score safe-versus-harmful primary-repair ranking is the declared",
        "development contrast. Seed 42 was inspected when this metric was chosen.",
        "All seeds use the same development cohort, with seed-specific proposal",
        "pools. Replication includes initialization and proposal variation; it",
        "does not provide independent dataset confirmation.", "",
        "| Seed | Informative subjects | A1 action accuracy (%) | B0 action accuracy (%) | A1 minus B0 (points) | 95% subject-paired interval |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for record in records:
        primary = record["primary_product"]
        means = primary["mean_pair_accuracy"]
        ci = primary["paired_subject_ci95"]
        interval = "n/a" if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]"
        lines.append(f"| {record['seed']} | {record['canonical_subject_groups']} | "
                     f"{fmt(means['a1_graph_plus_action'])} | {fmt(means['b0_graph_plus_action'])} | "
                     f"{fmt(primary['a1_minus_b0_action'])} | {interval} |")
    lines.extend(["", "The JSON also reports graph-only starting accuracy, descriptive action",
        "gains, minimum-score sensitivity, safe selections when candidates exist,",
        "checkability loss when they do not, and ordinary/event calibration.",
        "A conditional ranking advantage does not establish an overall safe policy",
        "or attribute a benefit to outgoing factor messages; the separate pathway",
        "control and original joint development gate retain their own readouts.", ""])
    return "\n".join(lines)


def run(args) -> None:
    repository = Path(args.repository_root).resolve()
    output = Path(args.output_directory).resolve()
    if repository != REPOSITORY or not output.is_relative_to(repository) or output.exists():
        raise ValueError("Expected A30 isolated checkout and fresh output")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip() != SOURCE_COMMIT:
        raise ValueError("Report checkout differs")
    local, local_receipts = checked_seed42(repository)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "seed42_primary_delta": local["primary_product"]["a1_minus_b0_action"]}), flush=True)
        return
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "waiting_for_verified_import",
        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        began = time.monotonic()
        while True:
            imported = read_json(repository / TRANSFER / "import_status.json")
            if imported.get("status") == "failed":
                raise RuntimeError("H100 action result import failed")
            if imported.get("status") == "verified":
                break
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("H100 action result import did not finish")
            if subprocess.run(["tmux", "has-session", "-t", "=grouped-action-pathway-transfer-import"], capture_output=True).returncode:
                raise RuntimeError("H100 action result importer is not live")
            time.sleep(60)
        manifest = repository / TRANSFER / "manifest.json"
        if imported["manifest_sha256"] != sha256(manifest):
            raise ValueError("Verified import manifest differs")
        parent = read_json(repository / REMOTE_EVAL / "status.json")
        if parent.get("status") != "complete" or set(parent.get("completed_seeds", {})) != {"43", "44"}:
            raise ValueError("Replicated evaluator is incomplete")
        records, receipts = [local], {"42": local_receipts}
        for seed in (43, 44):
            root = repository / REMOTE_EVAL / f"seed{seed}"
            status, provenance, summary = checked_evaluation(root)
            if (status.get("seed") != seed or provenance.get("seed") != seed or
                    provenance.get("stage") != "exploratory_grouped_action_supervision_model_seed_replication" or
                    sha256(root / "status.json") != parent["completed_seeds"][str(seed)]["status_sha256"] or
                    provenance["selection_parquet_sha256"] != local_receipts["selection_parquet_sha256"]):
                raise ValueError("Replicated seed identity or selection cohort differs")
            paired = read_json(root / "paired_mixed.json")
            if paired.get("bootstrap_draws") != 2000:
                raise ValueError("Replicated subject bootstrap differs")
            record = normalize_pair(seed, paired)
            record["policy_diagnostics"] = policy_diagnostics(root, summary, seed42=False)
            records.append(record)
            receipts[str(seed)] = {"status_sha256": sha256(root / "status.json"),
                                  "paired_sha256": sha256(root / "paired_mixed.json")}
        deltas = [record["primary_product"]["a1_minus_b0_action"] for record in records]
        available = all(value is not None for value in deltas)
        result = {"status": "complete", "stage": "exploratory_three_seed_action_model_summary",
            "source_commit": SOURCE_COMMIT, "analysis_source_sha256": sha256(Path(__file__).resolve()),
            "per_seed": records, "input_receipts": receipts,
            "h100_manifest_sha256": sha256(manifest),
            "descriptive_mean_primary_delta": sum(deltas) / 3 if available else None,
            "positive_primary_seed_count": sum(value > 0 for value in deltas) if available else None,
            "model_seed_count": 3, "dataset_cohort_count": 1,
            "interpretation_limit": "Inspected development cohort with seed-specific proposal pools; informative support varies across seeds. Primary product/subset chosen after seed 42. Subject intervals condition on each trained checkpoint and pool. Conditional ranking is not an overall safe-policy or message-pathway claim."}
        write_json(output / "summary.json", result)
        (output / "report.md").write_text(report(records))
        write_json(output / "status.json", {"status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
            "report_sha256": sha256(output / "report.md")})
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
            "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=1209600)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.timeout_seconds < 1:
        parser.error("Timeout must be positive")
    run(args)
