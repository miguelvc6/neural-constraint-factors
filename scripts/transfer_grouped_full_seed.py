#!/usr/bin/env python3
"""Export one completed H100 grouped seed's results and verify it on A30.

Candidate caches remain on H100. The bundle contains all non-cache seed
outputs, the durable runner ledger/logs, the execution plan, and the recipe.
Its manifest is sent last through the existing repository-restricted rsync
channel. Verification on A30 is independent and writes a separate receipt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


RUNTIME = Path(".runtime/factor-consequence-20260928")
FULL = RUNTIME / "grouped_full_consequence_v1"
PARENT_PLAN = RUNTIME / "grouped_parent_plan_v1/plan.json"
PILOT = RUNTIME / "grouped_profile_pilot_seed42_v1/status.json"
READINESS = RUNTIME / "grouped_full_readiness_v1.json"
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
TRAIN_ROWS = 10_000
VAL_ROWS = 15_659
VAL_ROLES = {"selection_event": 7_510, "selection_ordinary": 8_149}
JOB_IDS = ("cache_train", "cache_val", "head_a1", "head_b0",
           "joint_a1", "joint_b0", "replay_all", "compare")
CACHE_NAMES = {"cache_train", "cache_val"}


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


def regular_files(root: Path, *, omit_cache: bool = False) -> dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    result = {}
    for current, dirs, files in os.walk(root):
        directory = Path(current)
        relative = directory.relative_to(root)
        if omit_cache and relative == Path("."):
            dirs[:] = [name for name in dirs if name not in CACHE_NAMES]
        for name in list(dirs) + files:
            path = directory / name
            if path.is_symlink():
                raise ValueError(f"Bundle source contains symlink: {path}")
        for name in files:
            path = directory / name
            if not path.is_file() or name.endswith(".tmp") or ".pending." in name:
                raise ValueError(f"Bundle source contains incomplete file: {path}")
            result[str(path.relative_to(root))] = path
    return result


def verify_manifest(directory: Path, manifest: dict) -> None:
    if (manifest.get("stage") != "grouped_full_seed_h100_results_v1" or
            manifest.get("source_commit") != SOURCE_COMMIT or
            manifest.get("parent_plan_sha256") != PARENT_PLAN_SHA256):
        raise ValueError("Grouped full result bundle identity differs")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Grouped full result bundle has no files")
    actual = regular_files(directory)
    actual.pop("manifest.json", None)
    if set(actual) != set(files):
        raise ValueError("Grouped full result bundle inventory differs")
    for name, item in files.items():
        if (".." in Path(name).parts or Path(name).is_absolute() or
                not isinstance(item, dict) or
                actual[name].stat().st_size != item.get("bytes") or
                sha256(actual[name]) != item.get("sha256")):
            raise ValueError(f"Grouped full result artifact differs: {name}")


def seed_sources(repo: Path, seed: int, plan_path: Path,
                 recipe_path: Path) -> tuple[dict[str, Path], dict]:
    if sha256(repo / PARENT_PLAN) != PARENT_PLAN_SHA256:
        raise ValueError("Grouped parent plan changed")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Grouped checkout moved")
    plan = read_json(plan_path)
    ledger_path = repo / FULL / "runner" / f"h100-seed{seed}.json"
    ledger = read_json(ledger_path)
    if (plan.get("host") != f"h100-seed{seed}" or
            plan.get("source_commit") != SOURCE_COMMIT or
            ledger.get("status") != "complete" or
            ledger.get("plan_sha256") != sha256(plan_path) or
            set(ledger.get("jobs", {})) != set(JOB_IDS) or
            any(ledger["jobs"][job]["status"] != "complete" for job in JOB_IDS)):
        raise ValueError("H100 grouped full seed runner is not complete")
    for name, expected in plan["source_files"].items():
        path = (repo / name).resolve()
        if not path.is_relative_to(repo) or sha256(path) != expected:
            raise ValueError(f"H100 grouped full source differs: {name}")
    for job in JOB_IDS:
        artifacts = ledger["jobs"][job].get("artifacts", {})
        if not artifacts:
            raise ValueError(f"H100 grouped full job lacks artifacts: {job}")
        for name, item in artifacts.items():
            path = (repo / name).resolve()
            if (not path.is_relative_to(repo) or
                    path.stat().st_size != item["size"] or
                    sha256(path) != item["sha256"]):
                raise ValueError(f"H100 grouped full job artifact differs: {job}:{name}")
    if (sha256(recipe_path) != plan["source_files"].get(str(recipe_path.relative_to(repo))) or
            plan.get("research_scope") !=
            "grouped checkpoint-selection development; confirmation sealed"):
        raise ValueError("Grouped full recipe or confirmation scope differs")
    seed_root = repo / FULL / f"seed{seed}"
    for arm in ("a1", "b0"):
        for name in ("head", "joint"):
            directory = seed_root / f"{name}_{arm}"
            status = read_json(directory / "status.json")
            if status.get("status") != "complete" or not (directory / "best.pt").is_file():
                raise ValueError(f"Grouped full {name}_{arm} is incomplete")
    replay = seed_root / "replay_all"
    if (read_json(replay / "status.json").get("status") != "complete" or
            read_json(replay / "paired_subject_analysis_v2.json").get("status") != "complete"):
        raise ValueError("Grouped full replay or comparison is incomplete")
    cache_receipts = {}
    for split in ("train", "val"):
        cache = seed_root / f"cache_{split}"
        summary = cache / split / "summary.json"
        if read_json(summary).get("status") != "complete":
            raise ValueError(f"Grouped full {split} cache is incomplete")
        rows = read_json(summary)["rows"]
        if rows != (TRAIN_ROWS if split == "train" else VAL_ROWS):
            raise ValueError(f"Grouped full {split} cache has wrong row count")
        cache_receipts[split] = {
            "root_manifest_sha256": sha256(cache / "manifest.json"),
            "summary_sha256": sha256(summary),
            "rows": rows}
    files = {f"seed{seed}/{name}": path
             for name, path in regular_files(seed_root, omit_cache=True).items()}
    runner_files = regular_files(repo / FULL / "runner" / "logs" / f"h100-seed{seed}")
    files.update({f"runner/logs/{name}": path for name, path in runner_files.items()})
    files["runner/ledger.json"] = ledger_path
    files["plan.json"] = plan_path
    files["recipe.json"] = recipe_path
    files["pilot_status.json"] = repo / PILOT
    if sha256(files["pilot_status.json"]) != plan["source_files"].get(
            str(PILOT)):
        raise ValueError("Grouped engineering pilot receipt changed")
    files["readiness_audit.json"] = repo / READINESS
    if sha256(files["readiness_audit.json"]) != plan["source_files"].get(str(READINESS)):
        raise ValueError("Grouped full readiness receipt changed")
    return files, cache_receipts


def make_export(repo: Path, seed: int, plan_path: Path,
                recipe_path: Path) -> Path:
    files, cache_receipts = seed_sources(repo, seed, plan_path, recipe_path)
    destination = repo / FULL / f"export_h100_seed{seed}_v1"
    if destination.exists():
        verify_manifest(destination, read_json(destination / "manifest.json"))
        return destination
    pending = destination.with_name(destination.name + ".building")
    if pending.exists():
        raise FileExistsError(f"Inspect interrupted grouped export staging: {pending}")
    pending.mkdir(parents=True)
    try:
        manifest_files = {}
        for name, source in files.items():
            target = pending / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
            manifest_files[name] = {"sha256": sha256(target),
                                    "bytes": target.stat().st_size}
        manifest = {
            "stage": "grouped_full_seed_h100_results_v1",
            "seed": seed, "source_commit": SOURCE_COMMIT,
            "parent_plan_sha256": PARENT_PLAN_SHA256,
            "plan_sha256": sha256(plan_path),
            "recipe_sha256": sha256(recipe_path),
            "parent_checkpoint_sha256": read_json(plan_path)["parent_checkpoint_sha256"],
            "cache_receipts_not_transferred": cache_receipts,
            "excluded_bulk_artifacts": sorted(CACHE_NAMES),
            "files": manifest_files,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(pending / "manifest.json", manifest)
        verify_manifest(pending, manifest)
        pending.rename(destination)
    except Exception:
        # Leave the partial staging directory for inspection; never publish it.
        raise
    return destination


def transfer(repo: Path, directory: Path) -> None:
    transfer_root = repo.parents[1]
    if repo != transfer_root / ".runtime/grouped-training-worktree":
        raise ValueError("Expected isolated H100 grouped worktree")
    rsync = transfer_root / ".runtime/tools/rsync"
    ssh_config = transfer_root / ".runtime/ssh/config"
    if not rsync.is_file() or not ssh_config.is_file():
        raise FileNotFoundError("Restricted H100-to-A30 transfer tools are absent")
    seed = read_json(directory / "manifest.json")["seed"]
    remote = (".runtime/grouped-training-worktree/" +
              str(FULL / f"incoming_h100_seed{seed}_v1") + "/")
    source = "./" + str(directory.relative_to(transfer_root)) + "/"
    base = [str(rsync), "-rlt", "--partial-dir=.rsync-partial",
            "-e", "ssh -F .runtime/ssh/config"]
    subprocess.run([*base, "--exclude=manifest.json", source,
                    "a30-experiments:./" + remote], cwd=transfer_root, check=True)
    subprocess.run([*base, "./" + str(
                    (directory / "manifest.json").relative_to(transfer_root)),
                    "a30-experiments:./" + remote + "manifest.json"],
                   cwd=transfer_root, check=True)


def verify_imported_runner_artifacts(incoming: Path, seed: int,
                                     ledger: dict, manifest: dict) -> None:
    for job in JOB_IDS:
        artifacts = ledger["jobs"][job].get("artifacts", {})
        if not artifacts:
            raise ValueError(f"Imported H100 job lacks artifacts: {job}")
        for name, item in artifacts.items():
            relative = Path(name)
            seed_prefix = FULL / f"seed{seed}"
            if not relative.is_relative_to(seed_prefix):
                raise ValueError(f"Imported runner artifact is outside seed: {name}")
            after_seed = relative.relative_to(seed_prefix)
            if after_seed.parts[0] in CACHE_NAMES:
                split = after_seed.parts[0].removeprefix("cache_")
                cache = manifest["cache_receipts_not_transferred"][split]
                expected = (
                    cache["summary_sha256"]
                    if after_seed == Path(f"cache_{split}/{split}/summary.json")
                    else cache["root_manifest_sha256"]
                    if after_seed == Path(f"cache_{split}/manifest.json")
                    else None
                )
                if expected is None or expected != item["sha256"]:
                    raise ValueError(f"Imported cache receipt differs: {name}")
                continue
            bundled = incoming / f"seed{seed}" / after_seed
            if (sha256(bundled) != item["sha256"] or
                    bundled.stat().st_size != item["size"]):
                raise ValueError(f"Imported runner artifact differs: {name}")


def verify_imported_gate_receipts(repo: Path, incoming: Path) -> None:
    recipe = read_json(incoming / "recipe.json")
    imported_plan = read_json(incoming / "plan.json")
    if (sha256(incoming / "pilot_status.json") != recipe.get("pilot_status_sha256") or
            sha256(incoming / "pilot_status.json") != sha256(repo / PILOT) or
            sha256(incoming / "readiness_audit.json") !=
            recipe.get("readiness_audit_sha256") or
            sha256(incoming / "readiness_audit.json") != sha256(repo / READINESS) or
            imported_plan.get("source_files", {}).get(str(READINESS)) !=
            recipe.get("readiness_audit_sha256")):
        raise ValueError("Imported H100 full gate receipts differ from A30")


def verify_import(repo: Path, seed: int) -> dict:
    if sha256(repo / PARENT_PLAN) != PARENT_PLAN_SHA256:
        raise ValueError("A30 grouped parent plan changed")
    incoming = repo / FULL / f"incoming_h100_seed{seed}_v1"
    manifest_path = incoming / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("seed") != seed:
        raise ValueError("Imported H100 grouped seed identity differs")
    verify_manifest(incoming, manifest)
    if (manifest.get("excluded_bulk_artifacts") != sorted(CACHE_NAMES) or
            manifest.get("plan_sha256") != sha256(incoming / "plan.json") or
            manifest.get("recipe_sha256") != sha256(incoming / "recipe.json") or
            {split: manifest.get("cache_receipts_not_transferred", {}).get(split, {}).get("rows")
             for split in ("train", "val")} !=
            {"train": TRAIN_ROWS, "val": VAL_ROWS}):
        raise ValueError("Imported H100 full plan, recipe or cache scope differs")
    verify_imported_gate_receipts(repo, incoming)
    ledger = read_json(incoming / "runner/ledger.json")
    if (ledger.get("status") != "complete" or
            ledger.get("plan_sha256") != manifest["plan_sha256"] or
            set(ledger.get("jobs", {})) != set(JOB_IDS) or
            any(ledger["jobs"][job]["status"] != "complete" for job in JOB_IDS)):
        raise ValueError("Imported H100 full runner receipt differs")
    verify_imported_runner_artifacts(incoming, seed, ledger, manifest)
    replay = incoming / f"seed{seed}" / "replay_all"
    status = read_json(replay / "status.json")
    comparison = read_json(replay / "paired_subject_analysis_v2.json")
    if (status.get("status") != "complete" or
            comparison.get("status") != "complete" or
            comparison.get("replay_status_sha256") != sha256(replay / "status.json") or
            comparison.get("replay_provenance_sha256") != sha256(replay / "provenance.json")):
        raise ValueError("Imported H100 replay/comparison receipt differs")
    provenance = read_json(replay / "provenance.json")
    plan = read_json(repo / PARENT_PLAN)
    local_val = (repo / "data/interim" / plan["variant"] / "df_val.parquet")
    role_receipt = provenance.get("grouped_role_receipt", {})
    if (provenance.get("stage") != "grouped_common_device_joint_replay" or
            provenance.get("validation_scope") != "all" or
            provenance.get("rows_per_model") != VAL_ROWS or
            role_receipt.get("role_counts") != VAL_ROLES or
            role_receipt.get("parquet_sha256") != sha256(local_val) or
            comparison.get("analyses", {}).get("all", {}).get("rows") != VAL_ROWS):
        raise ValueError("Imported H100 replay is not the complete grouped selection cohort")
    for arm in ("a1", "b0"):
        parent = repo / Path(plan["runs"][f"{arm.upper()}:{seed}"]["config"]).parent
        joint = incoming / f"seed{seed}" / f"joint_{arm}"
        joint_config = joint / "config.json"
        binding = provenance.get("joint_runs", {}).get(arm, {})
        if (sha256(joint_config) != binding.get("config_sha256") or
                sha256(joint / "best.pt") != binding.get("best_sha256")):
            raise ValueError(f"Imported H100 {arm} joint receipt differs")
        config = read_json(joint_config)
        if (config.get("parent_config_sha256") != sha256(parent / "config.json") or
                config.get("parent_checkpoint_sha256") != sha256(parent / "checkpoint.pth") or
                manifest["parent_checkpoint_sha256"].get(arm) !=
                config["parent_checkpoint_sha256"]):
            raise ValueError(f"Imported H100 {arm} parent differs from A30")
    receipt = {"status": "verified", "seed": seed,
               "manifest_sha256": sha256(manifest_path),
               "plan_sha256": manifest["plan_sha256"],
               "comparison_sha256": sha256(replay / "paired_subject_analysis_v2.json"),
               "parent_checkpoint_sha256": manifest["parent_checkpoint_sha256"],
               "verified_at": datetime.now(timezone.utc).isoformat()}
    receipt_path = repo / FULL / f"collection_h100_seed{seed}_v1.json"
    if receipt_path.exists():
        previous = read_json(receipt_path)
        if any(previous.get(key) != value for key, value in receipt.items()
               if key != "verified_at"):
            raise ValueError("Existing H100 grouped collection receipt differs")
        return previous
    write_json(receipt_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--repository-root", required=True)
    export.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    export.add_argument("--plan", required=True)
    export.add_argument("--recipe", required=True)
    export.add_argument("--preflight-only", action="store_true")
    receive = subparsers.add_parser("verify")
    receive.add_argument("--repository-root", required=True)
    receive.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    args = parser.parse_args()
    repo = Path(args.repository_root).resolve()
    if args.mode == "export":
        plan = Path(args.plan).resolve()
        recipe = Path(args.recipe).resolve()
        if not plan.is_relative_to(repo) or not recipe.is_relative_to(repo):
            raise ValueError("Grouped export plan and recipe must lie inside checkout")
        if args.preflight_only:
            files, caches = seed_sources(repo, args.seed, plan, recipe)
            print(json.dumps({"status": "preflight_ok", "files": len(files),
                              "cache_receipts": caches}, sort_keys=True), flush=True)
            return
        directory = make_export(repo, args.seed, plan, recipe)
        transfer(repo, directory)
        print(json.dumps({"status": "sent_unverified", "seed": args.seed,
                          "manifest_sha256": sha256(directory / "manifest.json")},
                         sort_keys=True), flush=True)
    else:
        receipt = verify_import(repo, args.seed)
        print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
