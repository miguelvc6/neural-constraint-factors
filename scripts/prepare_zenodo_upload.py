"""Build or verify the single-file Zenodo deposit using the tagged inventory."""

import argparse
import gzip
import hashlib
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path
from subprocess import check_output

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "supplementary" / "zenodo"


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_members(archive, records):
    expected = {r["path"]: r for r in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate inventory path")
    for member in archive:
        record = expected.pop(member.name, None)
        if not record or not member.isfile() or member.size != record["size_bytes"]:
            raise ValueError(f"Unexpected archive entry: {member.name}")
        with archive.extractfile(member) as content:
            if digest(content) != record["sha256"]:
                raise ValueError(f"Checksum mismatch: {member.name}")
    if expected:
        raise ValueError(f"Missing archive entries: {sorted(expected)}")


def verify_github(inventory):
    for record in inventory["git_files"]:
        ref = f"{record['commit']}:{record['git_path']}"
        content = check_output(["git", "-C", ROOT, "cat-file", "blob", ref])
        if len(content) != record["size_bytes"] or hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError(f"Git object differs from the release inventory: {ref}")
    metadata = inventory["github_archive"]
    path = SUPPORT / metadata["filename"]
    with path.open("rb") as stream:
        if digest(stream) != metadata["sha256"]:
            raise ValueError("GitHub metadata archive checksum mismatch")
    with tarfile.open(path, "r|gz") as archive:
        verify_members(archive, metadata["files"])


def verify_zip(path, inventory):
    with zipfile.ZipFile(path) as upload:
        if sorted(upload.namelist()) != sorted(inventory["zenodo_archives"]):
            raise ValueError("ZIP file list differs from the release inventory")
        for name, records in inventory["zenodo_archives"].items():
            with upload.open(name) as stream:
                with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                    verify_members(archive, records)
                while stream.read(1024 * 1024):
                    pass  # Reach EOF to check the outer ZIP member's CRC.


def write_zip(path, inventory, evidence):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as upload:
        url = f"{inventory['repository']}/tree/{inventory['version']}"
        upload.comment = f"Source, licenses, metadata, checksums and extraction instructions: {url}".encode()
        for name, records in inventory["zenodo_archives"].items():
            print(f"Writing {name} ({len(records)} files)", flush=True)
            with upload.open(zipfile.ZipInfo(name), "w", force_zip64=True) as entry:
                with gzip.GzipFile(filename="", fileobj=entry, mode="wb", compresslevel=1, mtime=0) as compressed:
                    with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                        for record in records:
                            source = (evidence / record["path"]).resolve(strict=True)
                            if not source.is_relative_to(evidence) or not source.is_file():
                                raise ValueError(f"Invalid evidence path: {source}")
                            member = tarfile.TarInfo(record["path"])
                            member.size = source.stat().st_size
                            if member.size != record["size_bytes"]:
                                raise ValueError(f"Evidence size mismatch: {source}")
                            with source.open("rb") as content:
                                archive.addfile(member, content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=ROOT, help="A30 repository with the preserved research files")
    parser.add_argument("--verify-only", action="store_true", help="check the downloaded ZIP and its GitHub companions")
    parser.add_argument("--zip", type=Path, help="verify a downloaded ZIP at this location")
    args = parser.parse_args()
    if args.zip and not args.verify_only:
        parser.error("--zip requires --verify-only")
    inventory = json.loads((SUPPORT / "inventory.json").read_bytes())
    directory = ROOT / "release" / "zenodo" / inventory["version"]
    destination = args.zip or (directory / inventory["zip_filename"])
    verify_github(inventory)
    if args.verify_only:
        expected, filename = (SUPPORT / "SHA256SUMS").read_text().strip().split("  ")
        with destination.open("rb") as stream:
            if filename != inventory["zip_filename"] or digest(stream) != expected:
                raise ValueError("ZIP checksum differs from the distributed release")
        verify_zip(destination, inventory)
    else:
        directory.parent.mkdir(parents=True, exist_ok=True)
        if directory.exists():
            raise FileExistsError(directory)
        with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            staged = bundle / destination.name
            write_zip(staged, inventory, args.evidence_root.resolve(strict=True))
            verify_zip(staged, inventory)
            bundle.rename(directory)
    print(f"Verified {destination}")


if __name__ == "__main__":
    main()
