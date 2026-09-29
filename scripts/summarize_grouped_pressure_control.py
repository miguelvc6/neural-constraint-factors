#!/usr/bin/env python3
"""Consolidate all three grouped pressure-on/off development seeds on A30."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time


REPO = Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
RUNTIME = Path(".runtime/factor-consequence-20260928")
OFF = RUNTIME / "grouped_pressure_off_consequence_v1"
FULL = RUNTIME / "grouped_full_consequence_v1"
IMPORT = OFF / "result_transfer_h100_v1/import_status.json"
MANIFEST = OFF / "result_transfer_h100_v1/manifest.json"
LOCAL = OFF / "queue_a30_status_v1.json"
H100 = OFF / "queue_h100_status_v1.json"
STATUS = OFF / "three_seed_pressure_summary_status_v1.json"
SUMMARY = OFF / "three_seed_pressure_summary_v1.json"
SCOPES = {"all": 15_659, "selection_event": 7_510,
          "selection_ordinary": 8_149}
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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                   allow_nan=False) + "\n")
    temporary.replace(path)


def check_source(repo: Path) -> None:
    if repo != REPO:
        raise ValueError("Grouped pressure summary requires A30 isolated checkout")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if actual != SOURCE_COMMIT:
        raise ValueError("Grouped pressure summary source checkout moved")


def prerequisites(repo: Path) -> tuple[bool, str]:
    for name, path, session, terminal in (
        ("local", LOCAL, "grouped-pressure-off-consequence-a30", "complete"),
        ("import", IMPORT, "grouped-pressure-off-results-import", "verified"),
    ):
        state = read_json(repo / path)
        if state.get("status") == "failed":
            raise RuntimeError(f"Grouped pressure {name} prerequisite failed: {state}")
        if state.get("status") != terminal:
            if subprocess.run(["tmux", "has-session", "-t", session],
                              capture_output=True).returncode:
                raise RuntimeError(f"Grouped pressure {name} session is missing")
            return False, f"waiting_for_{name}"
    return True, "ready"


def verified_comparisons(repo: Path) -> tuple[dict, dict]:
    local = read_json(repo / LOCAL)
    imported = read_json(repo / IMPORT)
    manifest_path = repo / MANIFEST
    manifest = read_json(manifest_path)
    h100 = read_json(repo / H100)
    if (local.get("status") != "complete" or
            local.get("completed_seeds", {}).keys() != {"42"} or
            imported.get("status") != "verified" or
            imported.get("manifest_sha256") != sha256(manifest_path) or
            h100.get("status") != "complete" or
            set(h100.get("completed_seeds", {})) != {"43", "44"} or
            manifest.get("queue_status_sha256") != sha256(repo / H100)):
        raise ValueError("Three-seed pressure-control ownership receipts differ")
    full_collection = read_json(repo / FULL / "collection_status_v1.json")
    if full_collection.get("status") != "complete":
        raise ValueError("Original three-seed grouped collection is incomplete")
    comparisons = {}
    source_hashes = []
    metadata = None
    metric_names = None
    subjects_by_scope = {}
    for seed in SEEDS:
        path = repo / OFF / f"seed{seed}/paired_pressure_analysis_v1.json"
        analysis = read_json(path)
        owner = local if seed == 42 else h100
        receipt = owner["completed_seeds"][str(seed)]
        if (receipt["comparison_sha256"] != sha256(path) or
                analysis.get("status") != "complete" or
                analysis.get("stage") != "grouped_independent_pressure_parent_comparison" or
                analysis.get("bootstrap", {}).get("draws") != 2000 or
                set(analysis.get("analyses", {})) != set(SCOPES)):
            raise ValueError(f"Pressure-control seed {seed} analysis differs")
        if seed != 42:
            item = manifest.get("files", {}).get(str(OFF / f"seed{seed}/paired_pressure_analysis_v1.json"))
            if item is None or item.get("sha256") != sha256(path):
                raise ValueError(f"Pressure-control imported seed {seed} analysis differs")
        source_hashes.append(analysis["metadata"]["source_keys_sha256"])
        if metadata is None:
            metadata = analysis["metadata"]
        elif analysis["metadata"] != metadata:
            raise ValueError("Pressure-control subject/role metadata differ across seeds")
        for scope, rows in SCOPES.items():
            observed = analysis["analyses"][scope]
            if observed.get("rows") != rows or observed.get("subject_groups", 0) < 1:
                raise ValueError(f"Pressure-control seed {seed} {scope} row count differs")
            if scope in subjects_by_scope and observed["subject_groups"] != subjects_by_scope[scope]:
                raise ValueError(f"Pressure-control seed {seed} {scope} subject count differs")
            subjects_by_scope[scope] = observed["subject_groups"]
            names = set(observed.get("metrics", {}))
            if metric_names is None:
                metric_names = names
            elif names != metric_names:
                raise ValueError("Pressure-control metric names differ across seeds")
            for name, value in observed["metrics"].items():
                on, off, delta = (value.get(key) for key in
                                  ("pressure_on", "pressure_off", "delta_on_minus_off"))
                if ((on is None) != (off is None) or
                        (delta is None) != (on is None) or
                        (delta is not None and (not all(math.isfinite(float(x))
                        for x in (on, off, delta)) or abs((on - off) - delta) > 1e-8))):
                    raise ValueError(f"Pressure-control seed {seed} metric {name} is inconsistent")
        comparisons[str(seed)] = analysis
    if len(set(source_hashes)) != 1:
        raise ValueError("Pressure-control source identity sets differ across seeds")
    receipts = {"local_status_sha256": sha256(repo / LOCAL),
        "h100_import_status_sha256": sha256(repo / IMPORT),
        "h100_manifest_sha256": sha256(manifest_path),
        "primary_collection_status_sha256": sha256(repo / FULL / "collection_status_v1.json"),
        "comparison_sha256": {str(seed): sha256(repo / OFF / f"seed{seed}/paired_pressure_analysis_v1.json")
                              for seed in SEEDS}}
    return comparisons, receipts


def summarize(comparisons: dict) -> dict:
    result = {}
    for scope in SCOPES:
        names = comparisons["42"]["analyses"][scope]["metrics"]
        metrics = {}
        for name in names:
            items = {seed: comparisons[str(seed)]["analyses"][scope]["metrics"][name]
                     for seed in SEEDS}
            deltas = [items[seed]["delta_on_minus_off"] for seed in SEEDS]
            direction = items[42]["favorable_direction"]
            if (direction not in {"positive", "negative"} or
                    any(items[seed]["favorable_direction"] != direction for seed in SEEDS)):
                raise ValueError(f"Pressure-control metric direction differs: {name}")
            available = all(delta is not None for delta in deltas)
            mean = sum(deltas) / len(deltas) if available else None
            favorable = (sum(delta < 0 for delta in deltas) if direction == "negative"
                         else sum(delta > 0 for delta in deltas)) if available else None
            metrics[name] = {
                "mean_seed_delta_on_minus_off": mean,
                "min_seed_delta": min(deltas) if available else None,
                "max_seed_delta": max(deltas) if available else None,
                "favorable_seed_count": favorable,
                "favorable_direction": direction,
                "per_seed": {str(seed): items[seed] for seed in SEEDS},
            }
        result[scope] = {"rows_per_seed": SCOPES[scope],
                         "subjects": comparisons["42"]["analyses"][scope]["subject_groups"],
                         "metrics": metrics}
    return result


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    check_source(repo)
    ready, reason = prerequisites(repo)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "ready": ready,
                          "reason": reason}), flush=True)
        return
    status_path = repo / STATUS
    summary_path = repo / SUMMARY
    if status_path.exists() or summary_path.exists():
        raise FileExistsError("Three-seed pressure summary already started")
    write_json(status_path, {"status": "waiting_for_prerequisites",
        "source_sha256": sha256(Path(__file__).resolve()), "started_at": now()})
    source_hash = sha256(Path(__file__).resolve())
    started = time.monotonic()
    try:
        while not ready:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Three-seed pressure-control inputs did not finish")
            time.sleep(args.poll_seconds)
            if sha256(Path(__file__).resolve()) != source_hash:
                raise ValueError("Pressure summary source changed while waiting")
            ready, reason = prerequisites(repo)
            write_json(status_path, {"status": "preparing" if ready else
                "waiting_for_prerequisites", "reason": reason,
                "source_sha256": source_hash,
                "updated_at": now()})
        comparisons, receipts = verified_comparisons(repo)
        result = {"status": "complete",
            "stage": "grouped_three_seed_pressure_path_development_summary",
            "completed_at": now(), "source_sha256": sha256(Path(__file__).resolve()),
            "source_commit": SOURCE_COMMIT, "seeds": list(SEEDS),
            "receipt_sha256": receipts, "analyses": summarize(comparisons),
            "interpretation_limit": "Three grouped development seeds and one inspected selection cohort; candidate pools include pressure-on A1 proposals. This isolates explicit factor residual messages within A1, not the entire factor architecture. Confirmation remains sealed."}
        write_json(summary_path, result)
        write_json(status_path, {"status": "complete", "completed_at": now(),
            "summary_sha256": sha256(summary_path),
            "source_sha256": sha256(Path(__file__).resolve())})
        print(json.dumps({"status": "complete", "seeds": SEEDS,
                          "rows_per_seed": SCOPES["all"]}), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=1209600)
    result.add_argument("--preflight-only", action="store_true")
    return result


if __name__ == "__main__":
    command = parser()
    arguments = command.parse_args()
    if arguments.poll_seconds < 1 or arguments.timeout_seconds < 1:
        command.error("Pressure-control summary intervals must be positive")
    run(arguments)
