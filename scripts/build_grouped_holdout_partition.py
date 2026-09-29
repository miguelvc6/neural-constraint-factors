#!/usr/bin/env python3
"""Freeze label-blind training-origin subject groups for a focus interaction."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

PAIR = "conflictWith|type"
PRIMARY = "conflictWith"
DATASET_VARIANT = "bounded_identity_v2_minocc100"
DEVELOPMENT_SOURCE_KEYS_SHA256 = "525cc4de8719b8e97bbe74b27928c31e4da0a1520ff1d52d91efefa165064ddb"
HASH_SALT = "factor-consequence-subject-holdout-20260929-v1"
HASH_DENOMINATOR = 1_000_000
EVENT_SELECTION_CUTOFF = 100_000
EVENT_CONFIRMATION_CUTOFF = 350_000
ORDINARY_SELECTION_CUTOFF = 30_000
ORDINARY_CONFIRMATION_CUTOFF = 80_000
ROLE_NAMES = (
    "quarantine", "train", "selection_event", "confirmation_event",
    "selection_ordinary", "confirmation_ordinary",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def subject_bucket(subject: int) -> int:
    digest = hashlib.sha256(f"{HASH_SALT}|{int(subject)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % HASH_DENOMINATOR


def assign_subjects(subjects, event, inspected) -> tuple[dict[int, str], dict[int, tuple[bool, bool]]]:
    """Use no target, candidate, validator, or historical outcome information."""
    if not (len(subjects) == len(event) == len(inspected)):
        raise ValueError("Subject, interaction and inspection vectors differ in length")
    group_flags: dict[int, list[bool]] = {}
    for subject, is_event, was_inspected in zip(subjects, event, inspected):
        flags = group_flags.setdefault(int(subject), [False, False])
        flags[0] |= bool(is_event)
        flags[1] |= bool(was_inspected)
    assignments = {}
    for subject, (has_event, was_inspected) in group_flags.items():
        bucket = subject_bucket(subject)
        if has_event:
            if was_inspected:
                role = "quarantine"
            elif bucket < EVENT_SELECTION_CUTOFF:
                role = "selection_event"
            elif bucket < EVENT_CONFIRMATION_CUTOFF:
                role = "confirmation_event"
            else:
                role = "quarantine"
        elif was_inspected:
            role = "train"
        elif bucket < ORDINARY_SELECTION_CUTOFF:
            role = "selection_ordinary"
        elif bucket < ORDINARY_CONFIRMATION_CUTOFF:
            role = "confirmation_ordinary"
        else:
            role = "train"
        assignments[subject] = role
    return assignments, {subject: tuple(flags) for subject, flags in group_flags.items()}


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        index = study / "training_scope_index_v1"
        index_status = json.loads((index / "status.json").read_text())
        index_summary_path = index / "summary.json"
        if (index_status.get("status") != "complete"
                or index_status.get("summary_sha256") != sha256(index_summary_path)):
            raise ValueError("Structural index completion receipt differs")
        index_summary = json.loads(index_summary_path.read_text())
        bitmap_path = index / "focus_scope_pair_bits.npy"
        if index_summary["bitmaps"][bitmap_path.name]["sha256"] != sha256(bitmap_path):
            raise ValueError("Focus structural bitmap checksum differs")
        bitmap = np.load(bitmap_path, mmap_mode="r", allow_pickle=False)
        if bitmap.dtype != np.uint64 or bitmap.shape != (index_summary["rows"],):
            raise ValueError("Focus bitmap dimensions differ")
        bit = np.uint64(1 << index_summary["pair_order"].index(PAIR))
        event = (bitmap & bit) != 0
        parquet = repository / "data/interim" / DATASET_VARIANT / "df_train.parquet"
        if sha256(parquet) != index_summary["train_parquet_sha256"]:
            raise ValueError("Training Parquet differs from structural index")
        old_encoder = repository / "data/interim" / DATASET_VARIANT / "globalintencoder.txt"
        if not old_encoder.is_file():
            raise FileNotFoundError(old_encoder)
        table = pq.read_table(parquet, columns=[
            "source_key", "parent_row", "subject", "constraint_type",
        ])
        if table.num_rows != index_summary["rows"]:
            raise ValueError("Training Parquet row count differs")
        columns = table.to_pydict()
        source_keys = columns["source_key"]
        parents = columns["parent_row"]
        subjects = columns["subject"]
        families = np.asarray(columns["constraint_type"], dtype=object)
        if (len(set(source_keys)) != len(source_keys)
                or len(set(parents)) != len(parents)
                or any(value is None for value in subjects)):
            raise ValueError("Source, parent or subject identity is invalid")
        if PRIMARY not in set(families):
            raise ValueError("Target primary family is absent")
        rng = np.random.default_rng(91427)
        development = set()
        for family in sorted(set(families)):
            eligible = np.flatnonzero(families == family)
            development.update(int(value) for value in rng.choice(
                eligible, min(1000, len(eligible)), replace=False
            ))
        development_digest = hashlib.sha256(
            "\n".join(sorted(source_keys[row] for row in development)).encode()
        ).hexdigest()
        if len(development) != 10000 or development_digest != DEVELOPMENT_SOURCE_KEYS_SHA256:
            raise ValueError("Inspected development source identity differs")
        inspected = np.zeros(index_summary["rows"], dtype=bool)
        inspected[list(development)] = True
        assignments, group_flags = assign_subjects(subjects, event, inspected)
        primary_event = event & (families == PRIMARY)
        roles = np.empty(index_summary["rows"], dtype=np.uint8)
        for row, subject in enumerate(subjects):
            assignment = assignments[int(subject)]
            roles[row] = ROLE_NAMES.index(assignment) if (
                assignment in ("train", "selection_ordinary", "confirmation_ordinary")
                or primary_event[row]
            ) else 0
        if np.any((roles == ROLE_NAMES.index("train")) & event):
            raise ValueError("Interaction leaked into model training")
        confirmation = np.isin(roles, [ROLE_NAMES.index("confirmation_event"),
                                      ROLE_NAMES.index("confirmation_ordinary")])
        selection = np.isin(roles, [ROLE_NAMES.index("selection_event"),
                                   ROLE_NAMES.index("selection_ordinary")])
        if np.any(confirmation & inspected) or np.any(selection & inspected):
            raise ValueError("Previously inspected row entered evaluation")
        if np.any((roles == ROLE_NAMES.index("selection_event")) & ~primary_event):
            raise ValueError("Selection event contains another primary task")
        if np.any((roles == ROLE_NAMES.index("confirmation_event")) & ~primary_event):
            raise ValueError("Confirmation event contains another primary task")
        if np.any((roles == ROLE_NAMES.index("selection_ordinary")) & event) or np.any(
                (roles == ROLE_NAMES.index("confirmation_ordinary")) & event):
            raise ValueError("Ordinary evaluation contains the interaction")
        if not (np.count_nonzero(roles == 1) >= 250000
                and np.count_nonzero(roles == 2) >= 3000
                and np.count_nonzero(roles == 3) >= 12000):
            raise ValueError("Predeclared training/event evaluation resource floor failed")
        # Role files bind exact row identity to the original checksum-verified
        # corrected training Parquet; no held-out outcome column was loaded.
        files = {}
        for role, name in enumerate(ROLE_NAMES):
            path = output / f"{name}_row_indices.npy"
            np.save(path, np.flatnonzero(roles == role).astype(np.int64), allow_pickle=False)
            files[path.name] = {
                "rows": int(np.count_nonzero(roles == role)),
                "sha256": sha256(path), "bytes": path.stat().st_size,
            }
        role_path = output / "row_roles.npy"
        np.save(role_path, roles, allow_pickle=False)
        files[role_path.name] = {"rows": len(roles), "sha256": sha256(role_path),
                                 "bytes": role_path.stat().st_size}
        family_counts = {
            name: dict(Counter(map(str, families[roles == role])))
            for role, name in enumerate(ROLE_NAMES) if name != "quarantine"
        }
        group_counts = Counter(assignments.values())
        summary = {
            "stage": "frozen_training_origin_subject_group_partition",
            "interpretation_limit": (
                "Partition construction read only original-training identity columns and the "
                "verified structural bitmap, not candidate, validator, historical-target, "
                "validation or test outcomes. Existing full-data-fit checkpoints and output "
                "classes are forbidden for the confirmation experiment."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "structural_index_summary_sha256": sha256(index_summary_path),
            "train_parquet_sha256": sha256(parquet),
            "legacy_interner_decoder_only_sha256": sha256(old_encoder),
            "development_source_keys_sha256": development_digest,
            "pair": PAIR, "scope": "shared_focus_predicate",
            "primary_direction_for_event_evaluation": PRIMARY,
            "subject_group_identity": "lossless canonical semantic ID in the corrected original-training Parquet",
            "salt": HASH_SALT, "hash_denominator": HASH_DENOMINATOR,
            "event_selection_cutoff": EVENT_SELECTION_CUTOFF,
            "event_confirmation_cutoff": EVENT_CONFIRMATION_CUTOFF,
            "ordinary_selection_cutoff": ORDINARY_SELECTION_CUTOFF,
            "ordinary_confirmation_cutoff": ORDINARY_CONFIRMATION_CUTOFF,
            "role_names": ROLE_NAMES, "role_files": files,
            "row_counts_by_role": {name: files[f"{name}_row_indices.npy"]["rows"]
                                   for name in ROLE_NAMES},
            "subject_group_counts_by_role": dict(group_counts),
            "family_counts_by_role": family_counts,
            "all_subject_groups": len(group_flags),
            "event_subject_groups": sum(flags[0] for flags in group_flags.values()),
            "inspected_subject_groups": sum(flags[1] for flags in group_flags.values()),
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({"status": "complete", "row_counts_by_role": summary["row_counts_by_role"]},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--study-root", required=True)
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
