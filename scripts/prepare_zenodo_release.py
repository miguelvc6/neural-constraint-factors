#!/usr/bin/env python3
"""Package and verify the preserved evidence for the current manuscript."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_URL = "https://github.com/miguelvc6/fidelity-safety-gap-validator-work"
TITLE = "Learning Repair Consequences with Neural Constraint Factors and Symbolic Verification"
ORDINARY = "bounded_identity_v2_minocc100"
GROUPED = "grouped_conflictwith_type_20260929_minocc100"
STABILITY = ".runtime/stability-full-worktree"
PRECISION = ".runtime/stability-precision-worktree"
GROUP = ".runtime/grouped-training-worktree"
RUNS = f"{GROUP}/.runtime/factor-consequence-20260928"
VERIFY = f"{RUNS}/verification_efficiency_v1"
BF16 = f"{PRECISION}/.runtime/bf16-deterministic-b32-v1"
BASELINES = ".runtime/consolidation-20261009/laptop/workspace/outputs/non-neural-baselines-20261009"
FROZEN = {
    STABILITY: "dda58ccc6aee150f8b7aa2a0f04df33afef8e675",
    PRECISION: "0d3d09339fe0a6d1f897677ea0ae157275bb7ef1",
    GROUP: "85d47d9cba30f148f25554fa17773f61305b456a",
}
SEEDS = (42, 43, 44)
SELECTION_SHA256 = "35b7d477872f04c8b705555b59e4e27307e6be7dabdc664c6656687b63a3b3f9"
SELECTION_PATH = f"{GROUP}/data/interim/{GROUPED}/df_val.parquet"
EXPECTED_DIGESTS = {
    SELECTION_PATH: SELECTION_SHA256,
    f"{BF16}/final-audit/audit-result.json": "ba2166d193fdaf87c02b484b17a07f4a7e7f9ce663b0edfadd6a5b18c12f58f5",
    f"{RUNS}/grouped_action_model_three_seed_v1/summary.json": "102baa1741e517722e8f88a646f48797086c8d3abc986b68a4a0177bf02eed24",
    f"{RUNS}/grouped_action_pathway_three_seed_v1/summary.json": "c5711d2facdb31a9415b623619ec1166d72b2ff5cb50a0101f20ce08eebff743",
    f"{RUNS}/grouped_campaign_completion_audit_20261003.json": "301408ed8641833aa02c87f13ab82b9a746136b970bacadc2dfb784e680dc72e",
    f"{VERIFY}/summary.json": "47664a1c1675b42018c471eb94252a79dd9d27827f16d7e27ed420993fec1920",
    f"{VERIFY}/row_expectations.jsonl": "90cdc61754f373a79cb2333badf8506fb82a15d041b9139b5719ce2f7992d943",
    f"{VERIFY}/timing/measurements.jsonl": "d7b6ca81ad4d0ab88cd81ca093ad5d53c7800ac4eb1012df9480a053ecdd4fb5",
}


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def files(root: Path, *patterns: str) -> set[str]:
    selected = set()
    for pattern in patterns:
        matches = {p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file()}
        if not matches:
            raise FileNotFoundError(f"no release files match {pattern}")
        selected.update(matches)
    return selected


def verified_plan(root: Path) -> tuple[set[str], set[str]]:
    plan = json.loads((root / VERIFY / "plan.json").read_text())
    protocol = plan["protocol"]
    if (plan["source_commit"] != FROZEN[GROUP] or protocol["seeds"] != list(SEEDS)
            or protocol["confirmation_rows_used"] != 0
            or plan["selection_parquet_sha256"] != SELECTION_SHA256):
        raise ValueError("verification plan does not match the manuscript cohort")
    groups = []
    for field in ("input_files", "source_files"):
        selected = set()
        for original, expected in plan[field].items():
            path = Path(original)
            try:
                relative = path.relative_to(root)
            except ValueError:
                prefix = ".runtime/grouped-training-worktree/"
                if prefix not in original:
                    raise ValueError(f"cannot locate preserved plan input {original}") from None
                relative = Path(prefix + original.split(prefix, 1)[1])
            if sha256(root / relative) != expected:
                raise ValueError(f"verification plan checksum mismatch: {relative}")
            selected.add(relative.as_posix())
        groups.append(selected)
    return groups[0], groups[1]


def release_files(root: Path) -> dict[str, set[str]]:
    source = set(git(root, "ls-files", "--", "paper_latex", "src", "scripts", "tests",
                     "models", "LICENSE", "LICENSES", "README.md", "CITATION.cff",
                     "docs-conceptual", "docs-technical", "pyproject.toml", "uv.lock").splitlines())
    for directory, expected in FROZEN.items():
        worktree = root / directory
        if git(worktree, "rev-parse", "HEAD") != expected or git(worktree, "status", "--porcelain"):
            raise ValueError(f"unexpected frozen source state: {directory}")
        tracked = git(worktree, "ls-files", "--", "src", "scripts", "pyproject.toml", "uv.lock", "LICENSE")
        source.update(f"{directory}/{path}" for path in tracked.splitlines())
    inputs, verification_source = verified_plan(root)
    source.update(verification_source)
    source.update(files(root, f"{BF16}/run_precision_evaluations.py", f"{BF16}/audit_precision_campaign.py"))

    benchmark = files(root, "data/static/wikidata-p279-2018-07-01.v2.json")
    for prefix, cohort, splits in (
        ("", ORDINARY, ("train", "val", "test", "test_verified")),
        (f"{GROUP}/", GROUPED, ("train", "val")),
    ):
        interim = f"{prefix}data/interim"
        processed = f"{prefix}data/processed/{cohort}"
        benchmark.update(files(
            root, f"{interim}/constraint_registry_{cohort}.parquet",
            *(f"{interim}/{cohort}/df_{split}.parquet" for split in splits),
            *(f"{interim}/{cohort}/{name}" for name in
              ("dataset_manifest.json", "label_manifest.json", "identity_contract.json",
               "globalintencoder.txt", "target_vocabs.json")),
            f"{processed}/*.pkl.manifest.json", f"{processed}/target_vocabs.json",
        ))
        benchmark.update(p.relative_to(root).as_posix()
                         for p in root.glob(f"{processed}/*.pkl.build-contract.json"))
    benchmark.update(files(root, f"data/processed/{ORDINARY}/generation_manifest.json"))

    models = set()
    results = set(inputs)
    results.update(EXPECTED_DIGESTS.keys() - benchmark)
    for arm in ("a1", "b0"):
        run = f"models/stability_full_{arm}__{ORDINARY}__node_id"
        models.update(files(root, *(f"{STABILITY}/{run}/{name}" for name in
                                    ("checkpoint.pth", "config.json", "training_complete.json",
                                     "training_history.json"))))
        evaluation = f"{PRECISION}/{run}/evaluations/protocols/bf16-deterministic-b32-v1"
        for split in ("", "/splits/test_verified"):
            results.update(files(root, *(f"{evaluation}{split}/{name}" for name in
                                         ("model.json", "predictions.parquet", "predictions.manifest.json",
                                          "per_constraint.csv", "historical_strata.csv"))))
    results.update(files(root, f"{BF16}/a30-plan.json", f"{BF16}/h100-plan.json",
                         f"{BASELINES}/summary.json", f"{BASELINES}/report.md"))
    for host in ("a30", "h100"):
        baseline = f"{BASELINES}/{host}"
        prediction_files = files(root, f"{baseline}/artifacts/**/*")
        if len(prediction_files) != 20:
            raise ValueError(f"expected 20 baseline outputs for {host}, found {len(prediction_files)}")
        results.update(prediction_files)
        results.update(files(root, f"{baseline}/audit.json", f"{baseline}/plan.json",
                             f"{baseline}/artifacts.json", f"{baseline}/status.json"))
    joint = f"{RUNS}/grouped_full_consequence_v1"
    pressure = f"{RUNS}/grouped_pressure_off_consequence_v1"
    for seed in SEEDS:
        for arm in ("a1", "b0", "a1_pressureoff_v2"):
            parent = f"{GROUP}/models/grouped_parent_{arm}_seed{seed}__{GROUPED}__node_id"
            models.update(files(root, f"{parent}/config.json", f"{parent}/checkpoint.pth",
                                f"{parent}/training_complete.json"))
        for run, arms in ((joint, ("head_a1", "head_b0", "joint_a1", "joint_b0")),
                          (pressure, ("head_a1", "joint_a1"))):
            for arm in arms:
                head = f"{run}/seed{seed}/{arm}"
                models.update(files(root, f"{head}/config.json", f"{head}/best.pt", f"{head}/status.json",
                                    f"{head}/learning_curve.json"))
                if arm.startswith("head_"):
                    models.update(files(root, f"{head}/training_statistics.pt",
                                        f"{head}/summary.json", f"{head}/validation_rows.jsonl"))
                else:
                    models.update(files(root, f"{head}/best_validation_rows.jsonl"))
        for scope, arms in (("grouped_pressure_off_action_aux_v1", ("a1_off",)),
                            ("grouped_action_aux_replication_v1", ("a1", "b0") if seed != 42 else ())):
            for objective in ("graph_only", "graph_plus_action"):
                for arm in arms:
                    head = f"{RUNS}/{scope}/seed{seed}/{objective}/{arm}"
                    models.update(files(root, f"{head}/config.json", f"{head}/final.pt"))
        results.update(files(root, f"{joint}/seed{seed}/cache_train/manifest.json",
                             f"{joint}/seed{seed}/cache_val/manifest.json",
                             f"{pressure}/seed{seed}/cache/manifest.json",
                             f"{joint}/seed{seed}/replay_all/*_rows.jsonl",
                             f"{joint}/seed{seed}/replay_all/*.json",
                             f"{pressure}/seed{seed}/replay_a1/*_rows.jsonl",
                             f"{pressure}/seed{seed}/replay_a1/*.json",
                             f"{pressure}/seed{seed}/paired_pressure_analysis_v1.json"))
    for arm in ("a1", "b0"):
        head = f"{RUNS}/grouped_repair_preservation_aux_seed42_v1/{arm}"
        models.update(files(root, f"{head}/config.json", f"{head}/final.pt"))
    results.update(files(
        root, f"{joint}/three_seed_summary_v1.json", f"{pressure}/three_seed_pressure_summary_v1.json",
        f"{RUNS}/grouped_action_model_three_seed_v1/*", f"{RUNS}/grouped_action_pathway_three_seed_v1/*",
        f"{VERIFY}/plan.json", f"{VERIFY}/completion_audit.json", f"{VERIFY}/report.md",
        f"{VERIFY}/status.json", f"{VERIFY}/timing/summary.json", f"{VERIFY}/figures/*",
    ))
    return {"source": source, "benchmark-inputs": benchmark, "checkpoints": models, "results": results}


def write_archive(root: Path, destination: Path, paths: set[str]) -> list[dict]:
    inventory = []
    with destination.open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0) as compressed:
        with tarfile.open(
                fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT, dereference=True,
        ) as archive:
            for relative in sorted(paths):
                source = (root / relative).resolve(strict=True)
                if not source.is_relative_to(root) or not source.is_file():
                    raise ValueError(f"not a regular file inside the preservation root: {relative}")
                info = archive.gettarinfo(str(source), arcname=relative)
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                with source.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    if relative in EXPECTED_DIGESTS and digest != EXPECTED_DIGESTS[relative]:
                        raise ValueError(f"documented result checksum mismatch: {relative}")
                    handle.seek(0)
                    archive.addfile(info, handle)
                inventory.append({"path": relative, "size_bytes": info.size, "sha256": digest})
    return inventory


def verify(output: Path) -> dict:
    checksums = (output / "SHA256SUMS").read_text().splitlines()
    expected = {}
    for line in checksums:
        digest, name = line.split("  ", 1)
        if name != Path(name).name or name in expected:
            raise ValueError(f"invalid checksum entry: {name}")
        expected[name] = digest
    if {p.name for p in output.iterdir()} != set(expected) | {"SHA256SUMS"}:
        raise ValueError("bundle file set does not match SHA256SUMS")
    for name, digest in expected.items():
        if sha256(output / name) != digest:
            raise ValueError(f"bundle file checksum mismatch: {name}")
    manifest = json.loads((output / "ARTIFACT_MANIFEST.json").read_text())
    if manifest["schema_version"] != 4:
        raise ValueError("unexpected manifest schema")
    filenames = {record["filename"] for record in manifest["archives"] + manifest["standalone_files"]}
    if filenames | {"ARTIFACT_MANIFEST.json", "README.md"} != set(expected):
        raise ValueError("manifest file set does not match SHA256SUMS")
    for record in manifest["archives"] + manifest["standalone_files"]:
        name = record["filename"]
        if record["sha256"] != expected[name] or record["size_bytes"] != (output / name).stat().st_size:
            raise ValueError(f"manifest file identity mismatch: {name}")
    for record in manifest["archives"]:
        files_by_path = {item["path"]: item for item in record["files"]}
        if not files_by_path or len(files_by_path) != len(record["files"]):
            raise ValueError(f"empty or duplicate archive inventory: {record['filename']}")
        with tarfile.open(output / record["filename"], mode="r|gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                item = files_by_path.pop(member.name, None)
                if (path.is_absolute() or ".." in path.parts or not member.isfile()
                        or item is None or member.size != item["size_bytes"]):
                    raise ValueError(f"unexpected archive member: {member.name}")
                handle = archive.extractfile(member)
                digest = hashlib.sha256()
                with handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != item["sha256"]:
                    raise ValueError(f"archive member checksum mismatch: {member.name}")
        if files_by_path:
            raise ValueError(f"missing archive members: {sorted(files_by_path)}")
    return manifest


def record(path: Path) -> dict:
    return {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def build(root: Path, output: Path, version: str, pdf: Path, doi: str | None) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to replace existing bundle: {output}")
    if git(root, "status", "--porcelain"):
        raise ValueError("commit the release source before packaging")
    with pdf.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            raise ValueError(f"expected the compiled paper_latex/main.tex PDF: {pdf}")
    groups = release_files(root)
    total = sum((root / path).stat().st_size for paths in groups.values() for path in paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < total + 1024**3:
        raise OSError(f"need {total + 1024**3:,} bytes free for the release and disk reserve")
    commit = git(root, "rev-parse", "HEAD")
    paper_tree = git(root, "rev-parse", "HEAD:paper_latex")
    tags = git(root, "tag", "--points-at", commit).splitlines()
    print(f"Selected {sum(map(len, groups.values()))} files, {total:,} uncompressed bytes.", flush=True)
    with tempfile.TemporaryDirectory(prefix=f".{version}-", dir=output.parent) as staging:
        staging_path = Path(staging) / "bundle"
        staging_path.mkdir()
        archives = []
        for kind, paths in groups.items():
            destination = staging_path / f"{version}-{kind}.tar.gz"
            print(f"Writing {destination.name} ({len(paths)} files)", flush=True)
            inventory = write_archive(root, destination, paths)
            archives.append({**record(destination), "kind": kind, "files": inventory})
        standalone = []
        for src, name in ((pdf, "manuscript-with-appendix.pdf"),
                          (root / "LICENSES/CC-BY-4.0.txt", "LICENSE.txt"),
                          (root / "LICENSES/README.md", "LICENSE_SCOPE.md")):
            destination = staging_path / name
            shutil.copyfile(src, destination)
            standalone.append(record(destination))
        manifest = {
            "schema_version": 4, "title": TITLE, "release_version": version, "zenodo_doi": doi,
            "repository": {"url": REPOSITORY_URL, "commit": commit, "paper_source_tree": paper_tree,
                           "release_tag_points_to_commit": version in tags},
            "frozen_source_commits": FROZEN, "seeds": SEEDS, "grouped_confirmation_rows_used": 0,
            "archives": archives, "standalone_files": standalone,
        }
        (staging_path / "ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (staging_path / "README.md").write_text(
            f"# Supplementary artifacts\n\n{TITLE}\n\n"
            f"Candidate {version}, source commit {commit} at {REPOSITORY_URL}.\n\n"
            "The PDF includes the manuscript and Appendix A–D. The source archive includes "
            "the manuscript, implementation, and exact frozen evaluator and training source. "
            "The remaining archives contain the benchmark inputs and graph metadata, selected "
            "model and head checkpoints with configurations, and result files with audit receipts.\n\n"
            "Extract the archives into a scratch checkout to retain their repository-relative paths. "
            "Archived plans retain their original absolute path provenance. Generated graph and "
            "feature caches, unselected checkpoints, and sealed grouped confirmation rows are outside "
            "the package. The upstream dataset DOI is 10.6084/m9.figshare.13338743.v2. "
            "See LICENSE_SCOPE.md for licence scope.\n\n"
            "Run sha256sum --check SHA256SUMS and use the release script's --verify-only option "
            "to verify all archive members. This is a local release candidate.\n"
        )
        checksum_targets = sorted(staging_path.iterdir())
        (staging_path / "SHA256SUMS").write_text(
            "".join(f"{sha256(path)}  {path.name}\n" for path in checksum_targets))
        print("Verifying archive members and checksums", flush=True)
        verify(staging_path)
        if git(root, "rev-parse", "HEAD") != commit or git(root, "status", "--porcelain"):
            raise RuntimeError("the release source changed during packaging")
        staging_path.rename(output)
    print(f"Verified bundle: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-version", required=True)
    parser.add_argument("--doi", help="DOI assigned to this version, if available")
    parser.add_argument("--manuscript-pdf", type=Path, help="compiled paper_latex/main.tex with Appendix A–D")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?", args.release_version):
        parser.error("--release-version must be a version tag, such as v2.0.0-rc.1")
    if args.doi and not re.fullmatch(r"10\.\d{4,9}/[-._;()/A-Za-z0-9]+", args.doi):
        parser.error("--doi must be a DOI without the URL prefix")
    release = (ROOT / "release").resolve()
    output = (args.output_dir or release / "zenodo" / args.release_version).resolve()
    if not output.is_relative_to(release) or output == release:
        parser.error(f"--output-dir must be below {release}")
    if args.verify_only:
        manifest = verify(output)
        if manifest["release_version"] != args.release_version:
            raise ValueError("bundle release version does not match the requested version")
        print(f"Verified bundle: {output}")
    else:
        if not args.manuscript_pdf:
            parser.error("--manuscript-pdf is required when building a bundle")
        build(ROOT, output, args.release_version, args.manuscript_pdf, args.doi)


if __name__ == "__main__":
    main()
