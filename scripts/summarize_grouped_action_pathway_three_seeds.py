#!/usr/bin/env python3
"""Consolidate three paired model-seed action/pathway readouts on A30."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


REPOSITORY = Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
RUNTIME = Path(".runtime/factor-consequence-20260928")
LOCAL_EVAL = RUNTIME / "grouped_pressure_off_action_aux_eval_v1"
TRANSFER = RUNTIME / "grouped_action_pathway_transfer_v1"
SEEDS = (42, 43, 44)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def session_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def wait_for_inputs(repository: Path, timeout: int) -> tuple[dict, dict]:
    began = time.monotonic()
    while True:
        local = read_json(repository / LOCAL_EVAL / "status.json")
        transfer = read_json(repository / TRANSFER / "import_status.json")
        if local.get("status") == "failed" or transfer.get("status") == "failed":
            raise RuntimeError("Local pathway evaluation or H100 import failed")
        if local.get("status") == "complete" and transfer.get("status") == "verified":
            return local, transfer
        if time.monotonic() - began >= timeout:
            raise TimeoutError("Action/pathway three-seed inputs did not finish")
        if local.get("status") != "complete" and not session_alive(
                "grouped-pressure-off-action-eval-a30"):
            raise RuntimeError("A30 pathway evaluator is not live")
        if transfer.get("status") != "verified" and not session_alive(
                "grouped-action-pathway-transfer-import"):
            raise RuntimeError("H100 action result import is not live")
        print(json.dumps({"status": "waiting_for_three_seed_inputs",
                          "local": local.get("status"),
                          "import": transfer.get("status")}), flush=True)
        time.sleep(60)


def checked_seed(repository: Path, seed: int,
                 parent_status: dict) -> tuple[dict, dict, dict]:
    root = repository / LOCAL_EVAL / f"seed{seed}"
    status_path = root / "status.json"
    status = read_json(status_path)
    if (status.get("status") != "complete" or
            status.get("seed") != seed or
            sha256(status_path) !=
            parent_status["completed_seeds"][str(seed)]["status_sha256"]):
        raise ValueError(f"Seed {seed} pathway status differs")
    for name, expected in status.items():
        if name.endswith("_sha256") and sha256(root / name[:-7]) != expected:
            raise ValueError(f"Seed {seed} pathway file differs: {name}")
    provenance = read_json(root / "provenance.json")
    if (provenance.get("seed") != seed or
            provenance.get("source_commit") != SOURCE_COMMIT or
            provenance.get("stage") !=
            "exploratory_grouped_action_supervision_pressure_pathway_comparison"):
        raise ValueError(f"Seed {seed} provenance differs")
    paired = read_json(root / "paired_contrast.json")
    summary = read_json(root / "summary.json")
    rows, groups = paired.get("mixed_event_rows"), paired.get("canonical_subject_groups")
    if (not isinstance(rows, int) or not isinstance(groups, int) or not 1 <= groups <= rows or
            summary["selection_event"]["on"]["graph_plus_action"]["rows"] != 7510 or
            summary["selection_ordinary"]["off"]["graph_only"]["rows"] != 612):
        raise ValueError(f"Seed {seed} evaluation population differs")
    if seed != 42:
        full = repository / RUNTIME / "grouped_action_aux_replication_v1_eval_v1" / f"seed{seed}"
        full_status = read_json(full / "status.json")
        if (full_status.get("status") != "complete" or
                sha256(full / "paired_mixed.json") != full_status["paired_mixed.json_sha256"]):
            raise ValueError("Full A1/B0 informative-population receipt differs")
        full_pair = read_json(full / "paired_mixed.json")
        if (full_pair["rows"] != rows or full_pair["canonical_subject_groups"] != groups):
            raise ValueError("Pathway and full-model informative populations differ")
    return paired, summary, {
        "status_sha256": sha256(status_path),
        "provenance_sha256": sha256(root / "provenance.json"),
        "paired_contrast_sha256": sha256(root / "paired_contrast.json"),
        "summary_sha256": sha256(root / "summary.json"),
    }


def seed_record(seed: int, paired: dict, summary: dict) -> dict:
    product = paired["forms"]["max_product"]
    minimum = paired["forms"]["max_min"]
    event = summary["selection_event"]
    ordinary = summary["selection_ordinary"]
    metrics = {}
    for mode in ("on", "off"):
        metrics[mode] = {}
        for variant in ("graph_only", "graph_plus_action"):
            event_item = event[mode][variant]
            ordinary_item = ordinary[mode][variant]
            metrics[mode][variant] = {
                "event_safe_supported_rows": event_item["safe_supported_rows"],
                "event_selected_safe_on_supported_product":
                event_item["max_product"]["selected_safe_on_supported"],
                "event_checkability_loss_product":
                event_item["max_product"]["selected_checkability_loss_rows"],
                "event_checkability_loss_unsupported_product":
                event_item["max_product"]["checkability_loss_on_unsupported"],
                "event_safe_availability_auroc_noisy_or":
                event_item["noisy_or_product"]["graph_safe_support_auroc"],
                "event_safe_availability_brier_noisy_or":
                event_item["noisy_or_product"]["brier"],
                "ordinary_safe_availability_auroc_noisy_or":
                ordinary_item["noisy_or_product"]["graph_safe_support_auroc"],
                "ordinary_safe_availability_brier_noisy_or":
                ordinary_item["noisy_or_product"]["brier"],
            }
    return {"seed": seed,
            "mixed_event_rows": paired["mixed_event_rows"],
            "mixed_subject_groups": paired["canonical_subject_groups"],
            "primary_product": product,
            "minimum_score_sensitivity": minimum,
            "policy_diagnostics": metrics}


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def report(records: list[dict], descriptive: dict) -> str:
    lines = [
        "# Matched action-supervision factor-pathway replication",
        "",
        "This is a post-seed-42 development study on the same held-out grouped",
        "event cohort and fixed eight-candidate pools. Seed changes test model",
        "initialization and seed-specific proposal pools; they do not supply independent dataset",
        "confirmation. Product-score mixed-repair pair accuracy is the fixed",
        "primary exploratory pathway readout. The table reports each seed's informative",
        "canonical subjects. Paired intervals resample those subjects within",
        "each seed. The original frozen joint gate remains separate.",
        "",
        "| Seed | Informative subjects | Full action gain | Pressure-off action gain | Difference in differences | 95% paired interval | Full minus off action |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in records:
        product = row["primary_product"]
        ci = product["paired_subject_ci95"]["difference_in_differences"]
        lines.append("| {seed} | {subjects} | {on} | {off} | {did} | [{low}, {high}] | {direct} |".format(
            seed=row["seed"], subjects=row["mixed_subject_groups"], on=fmt(product["on_action_gain"]),
            off=fmt(product["off_action_gain"]),
            did=fmt(product["difference_in_differences"]),
            low=fmt(ci[0]), high=fmt(ci[1]),
            direct=fmt(product["direct_on_minus_off_action"])))
    lines.extend(["", "The across-seed mean difference in differences is " +
                  fmt(descriptive["mean_primary_product_difference_in_differences"]) +
                  "; " + str(descriptive["positive_primary_product_seed_count"]) +
                  " of 3 model seeds are positive. This descriptive mean is",
                  "not an independent-cohort confidence interval.", "",
                  "The accompanying JSON contains minimum-score sensitivity,",
                  "safe selections when a safe candidate exists, checkability",
                  "loss when none exists, graph AUROC and Brier scores on",
                  "ordinary and withheld-event cohorts, and all artifact hashes.",
                  "Any ranking gain must be judged against the overall",
                  "checkability-loss tradeoff; it does not imply a safe policy.", ""])
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    output = Path(args.output_directory).resolve()
    if (repository != REPOSITORY or output.exists() or
            not output.is_relative_to(repository) or
            args.wait_timeout_seconds < 1):
        raise ValueError("Expected A30 frozen checkout, fresh output and wait")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Three-seed summary checkout differs")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "source_commit": commit,
                          "seeds": SEEDS}, sort_keys=True), flush=True)
        return
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "waiting_for_inputs",
                                        "started_at": now()})
    try:
        local, imported = wait_for_inputs(repository, args.wait_timeout_seconds)
        remote_status_path = repository / TRANSFER / "h100_off_evaluation_status.json"
        remote = read_json(remote_status_path)
        manifest_path = repository / TRANSFER / "manifest.json"
        if (local.get("status") != "complete" or
                set(local.get("completed_seeds", {})) != {"42"} or
                remote.get("status") != "complete" or
                set(remote.get("completed_seeds", {})) != {"43", "44"} or
                imported.get("manifest_sha256") != sha256(manifest_path)):
            raise ValueError("Three-seed local or imported status differs")
        records, receipts = [], {}
        for seed in SEEDS:
            paired, summary, receipt = checked_seed(
                repository, seed, local if seed == 42 else remote)
            records.append(seed_record(seed, paired, summary))
            receipts[str(seed)] = receipt
        values = [item["primary_product"]["difference_in_differences"]
                  for item in records]
        direct = [item["primary_product"]["direct_on_minus_off_action"]
                  for item in records]
        descriptive = {
            "mean_primary_product_difference_in_differences": sum(values) / 3,
            "range_primary_product_difference_in_differences":
                [min(values), max(values)],
            "positive_primary_product_seed_count": sum(value > 0 for value in values),
            "mean_direct_on_minus_off_action": sum(direct) / 3,
            "model_seed_count": 3,
            "dataset_cohort_count": 1,
        }
        result = {
            "status": "complete", "stage":
                "exploratory_three_seed_action_supervision_pathway_summary",
            "completed_at": now(), "source_commit": SOURCE_COMMIT,
            "analysis_source_sha256": sha256(Path(__file__).resolve()),
            "seeds": list(SEEDS), "per_seed": records,
            "descriptive_across_seeds": descriptive,
            "input_receipts": receipts,
            "local_evaluator_status_sha256": sha256(
                repository / LOCAL_EVAL / "status.json"),
            "h100_evaluator_status_sha256": sha256(remote_status_path),
            "h100_transfer_manifest_sha256": sha256(manifest_path),
            "interpretation_limit": "Same inspected grouped development cohort for all model seeds; seed-specific proposal pools and informative support vary. Post-seed-42 product/subset choice; no independent confirmation. Pathway control disables explicit residual factor messages while retaining factor heads. Candidate pool and all symbolic labels are fixed within each paired seed; no safe-policy claim from pair ranking alone.",
        }
        write_json(output / "summary.json", result)
        temporary = output / "report.md.tmp"
        temporary.write_text(report(records, descriptive))
        temporary.replace(output / "report.md")
        write_json(output / "status.json", {
            "status": "complete", "completed_at": now(),
            "summary_sha256": sha256(output / "summary.json"),
            "report_sha256": sha256(output / "report.md")})
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                    "error_type": type(error).__name__, "error": str(error),
                    "updated_at": now()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--wait-timeout-seconds", type=int, default=1209600)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
