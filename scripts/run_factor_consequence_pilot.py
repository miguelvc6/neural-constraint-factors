#!/usr/bin/env python3
"""Execute an explicit per-host consequence-pilot plan with resumable receipts.

Only standard-library dependencies are needed. Commands are argv arrays, never
shell strings. Bundle paths are relative to the bundle directory; plan paths are
relative to --root. A completed job is skipped only after verifying its hashes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_path(directory, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a contained relative path: {relative}")
    target = (Path(directory) / relative).resolve()
    if not target.is_relative_to(Path(directory).resolve()):
        raise ValueError(f"Path escapes its directory: {relative}")
    return target


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + f".pending.{os.getpid()}")
    with pending.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


def file_receipts(root, paths):
    result = {}
    for relative in paths:
        path = safe_path(root, relative)
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact is not a file: {path}")
        result[str(relative)] = {"sha256": sha256(path), "size": path.stat().st_size}
    return result


def verify_receipts(root, receipts):
    if not isinstance(receipts, dict):
        raise ValueError("Artifact receipts must be a mapping")
    for relative, expected in receipts.items():
        path = safe_path(root, relative)
        if not path.is_file() or sha256(path) != expected["sha256"]:
            raise ValueError(f"Artifact hash mismatch: {path}")
        if path.stat().st_size != expected["size"]:
            raise ValueError(f"Artifact size mismatch: {path}")


def bundle_entries(bundle):
    files = bundle.get("files")
    if isinstance(files, dict):
        entries = [dict(path=path, **({"sha256": entry} if isinstance(entry, str)
                                    else entry)) for path, entry in files.items()]
    elif isinstance(files, list):
        entries = files
    else:
        raise ValueError("Bundle requires a files mapping or list")
    if not entries:
        raise ValueError("Refusing an empty bundle")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or "path" not in entry:
            raise ValueError("Bundle entries require path and sha256")
        if entry["path"] in seen:
            raise ValueError(f"Duplicate bundle entry: {entry['path']}")
        seen.add(entry["path"])
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
            raise ValueError(f"Invalid SHA256 for bundle entry: {entry['path']}")
    return entries


def regular_bundle_files(directory, bundlefile):
    directory = Path(directory).resolve()
    found = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Bundle cannot contain symlinks: {path}")
        relative = path.relative_to(directory)
        temporary = any(part == ".rsync-partial" or part.endswith(".tmp") or ".pending." in part
                        for part in relative.parts)
        if str(relative) == str(bundlefile) or temporary:
            continue
        if path.is_file():
            found.append(str(relative))
        elif not path.is_dir():
            raise ValueError(f"Bundle contains a nonregular entry: {path}")
    return found


def verify_bundle(directory, bundlefile, *, expected_source_files=None, campaign_id=None):
    path = safe_path(directory, bundlefile)
    bundle = json.loads(path.read_text())
    entries = bundle_entries(bundle)
    if expected_source_files is not None and bundle.get("provenance", {}).get("source_files") != expected_source_files:
        raise ValueError("Bundle source bindings differ from the receiving plan")
    if campaign_id is not None and bundle.get("provenance", {}).get("campaign_id") != campaign_id:
        raise ValueError("Bundle belongs to a different campaign")
    if bundle.get("complete_directory") and set(regular_bundle_files(directory, bundlefile)) != {e["path"] for e in entries}:
        raise ValueError("Bundle directory contains missing or unlisted files")
    for entry in entries:
        target = safe_path(directory, entry["path"])
        if not target.is_file() or sha256(target) != entry["sha256"]:
            raise ValueError(f"Bundle artifact mismatch: {target}")
        if "size" in entry and target.stat().st_size != entry["size"]:
            raise ValueError(f"Bundle artifact size mismatch: {target}")
    return bundle


def make_bundle(directory, bundlefile, files, provenance):
    target = safe_path(directory, bundlefile)
    complete_directory = files is None or files == "all_regular"
    if complete_directory:
        files = regular_bundle_files(directory, bundlefile)
    if bundlefile in files:
        raise ValueError("Bundle must not contain itself")
    candidate = {"schema_version": 1, "created_at": now(), "complete_directory": complete_directory,
                 "provenance": provenance, "files": file_receipts(directory, files)}
    if target.exists():
        previous = verify_bundle(directory, bundlefile)
        if previous.get("files") != candidate["files"] or previous.get("provenance") != provenance:
            raise ValueError(f"Refusing to overwrite a different bundle: {target}")
        return previous
    write_json(target, candidate)
    return verify_bundle(directory, bundlefile)


def process_start_ticks(pid):
    try:
        # comm may contain spaces or ')'; the remaining fields begin at state.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19]
    except (OSError, IndexError):
        return None


def process_may_be_alive(record):
    pid = record.get("child_pid")
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    prior_ticks = record.get("child_start_ticks")
    current_ticks = process_start_ticks(pid)
    return not (prior_ticks is not None and current_ticks is not None and prior_ticks != current_ticks)


class Runner:
    def __init__(self, root, plan_path):
        self.root = Path(root).resolve()
        self.plan_path = Path(plan_path).resolve()
        self.plan = json.loads(self.plan_path.read_text())
        self.plan_hash = sha256(self.plan_path)
        self.host = self.plan["host"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.host):
            raise ValueError("host must be a safe filename component")
        self.runtime = safe_path(self.root, self.plan["runtime_dir"])
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.status_path = self.runtime / f"{self.host}.json"
        self.lock = (self.runtime / f"{self.host}.lock").open("a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.last_heartbeat = 0.0
        self.active = None
        self.child = None
        self.validate_plan()
        if self.status_path.exists():
            self.state = json.loads(self.status_path.read_text())
            if self.state.get("plan_sha256") != self.plan_hash:
                raise ValueError("Existing ledger belongs to a different plan; inspect it before proceeding")
            if self.state.get("machine") != socket.gethostname():
                raise ValueError("Existing ledger belongs to a different machine")
            for record in self.state.get("jobs", {}).values():
                if record.get("status") == "running" and process_may_be_alive(record):
                    raise RuntimeError(f"Previous child may still run: PID {record['child_pid']}; refusing duplicate")
        else:
            self.state = {"schema_version": 1, "campaign_id": self.plan["campaign_id"],
                          "host": self.host, "machine": socket.gethostname(),
                          "plan_sha256": self.plan_hash,
                          "source_commit": self.plan.get("source_commit"),
                          "base_source_commit": self.plan.get("base_source_commit"),
                          "source_files": self.plan["source_files"],
                          "created_at": now(), "jobs": {}}
        self.state.update(status="starting", pid=os.getpid(), resumed_at=now())

    def validate_plan(self):
        if not isinstance(self.plan.get("source_files"), dict) or not self.plan["source_files"]:
            raise ValueError("A nonempty source_files hash binding is required")
        ids = set()
        for job in self.plan["jobs"]:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", job["id"]) or job["id"] in ids:
                raise ValueError(f"Invalid or duplicate job id: {job['id']}")
            ids.add(job["id"])
            if job["kind"] not in {"command", "wait_file", "wait_bundle", "verify_bundle", "make_bundle"}:
                raise ValueError(f"Unknown job kind: {job['kind']}")
            for key in ("argv", "poll_argv"):
                if key in job and (not isinstance(job[key], list) or not job[key]
                                   or not all(isinstance(x, str) for x in job[key])):
                    raise ValueError(f"{key} must be a nonempty array of strings")
            if job["kind"] == "command" and "argv" not in job:
                raise ValueError("Command job needs argv")
            if job["kind"].startswith("wait_") and not 0 < job.get("timeout_seconds", 43200) <= 43200:
                raise ValueError("Wait timeout must be positive and at most 12 hours")

    def verify_source(self):
        if sha256(self.plan_path) != self.plan_hash:
            raise ValueError("Plan changed during execution")
        if self.plan.get("source_commit"):
            actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
            if actual != self.plan["source_commit"]:
                raise ValueError(f"Source commit changed: {actual}")
        for relative, expected in self.plan["source_files"].items():
            if sha256(safe_path(self.root, relative)) != expected:
                raise ValueError(f"Source hash changed: {relative}")

    def heartbeat(self, force=False):
        if force or time.monotonic() - self.last_heartbeat >= 10:
            self.verify_source()
            free = shutil.disk_usage(self.root).free
            minimum = max(20.0, float(self.plan.get("min_free_gib", 20))) * 1024 ** 3
            if free < minimum:
                raise RuntimeError(f"Insufficient disk: {free / 1024 ** 3:.2f} GiB available; need {minimum / 1024 ** 3:.2f}")
            self.state.update(updated_at=now(), free_disk_bytes=free)
            write_json(self.status_path, self.state)
            self.last_heartbeat = time.monotonic()

    def stop_child(self):
        if self.child is not None and self.child.poll() is None:
            try:
                os.killpg(self.child.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait(timeout=15)

    def execute(self, argv, log, timeout_seconds=None):
        env = {**os.environ, "PYTHONPATH": str(self.root / "src"),
               "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
               **self.plan.get("env", {})}
        self.child = subprocess.Popen(argv, cwd=self.root, env=env, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        self.active.update(child_pid=self.child.pid, child_start_ticks=process_start_ticks(self.child.pid))
        self.heartbeat(force=True)
        started = time.monotonic()
        while self.child.poll() is None:
            self.heartbeat()
            if timeout_seconds is not None and time.monotonic() - started > timeout_seconds:
                raise TimeoutError(f"Command timed out after {timeout_seconds}s")
            time.sleep(1)
        result = self.child.returncode
        self.active.update(child_pid=None, child_start_ticks=None, last_return_code=result)
        self.child = None
        return result

    def wait_for(self, job, log):
        started = time.monotonic()
        timeout = job.get("timeout_seconds", 43200)
        poll_seconds = max(1, min(60, job.get("poll_seconds", 20)))
        next_poll = 0.0
        while time.monotonic() - started <= timeout:
            self.heartbeat()
            if time.monotonic() >= next_poll:
                poll_succeeded = True
                if job.get("poll_argv"):
                    remaining = max(1, timeout - (time.monotonic() - started))
                    rc = self.execute(job["poll_argv"], log, min(120, remaining))
                    self.active["last_poll_return_code"] = rc
                    if rc != 0:
                        self.active["last_poll_failure_at"] = now()
                        poll_succeeded = False
                if job.get("failure_state_file"):
                    state_path = safe_path(self.root, job["failure_state_file"])
                    if state_path.is_file():
                        other = json.loads(state_path.read_text())
                        if other.get("status") in {"failed", "error", "blocked"}:
                            raise RuntimeError(f"Dependency reports {other['status']}: {state_path}")
                if not poll_succeeded:
                    next_poll = time.monotonic() + poll_seconds
                    continue
                if job["kind"] == "wait_file":
                    path = safe_path(self.root, job["path"])
                    if path.is_file():
                        if job.get("sha256") and sha256(path) != job["sha256"]:
                            raise ValueError(f"Waited file hash mismatch: {path}")
                        return [job["path"]]
                else:
                    directory = safe_path(self.root, job["directory"])
                    if safe_path(directory, job["bundlefile"]).is_file():
                        bundle = verify_bundle(directory, job["bundlefile"],
                                               expected_source_files=self.plan["source_files"],
                                               campaign_id=self.plan["campaign_id"])
                        return self.bundle_artifact_paths(job, bundle)
                next_poll = time.monotonic() + poll_seconds
            time.sleep(1)
        raise TimeoutError(f"Timed out waiting for job {job['id']} after {timeout}s")

    @staticmethod
    def bundle_artifact_paths(job, bundle):
        return [str(Path(job["directory"]) / item["path"]) for item in bundle_entries(bundle)] + [
            str(Path(job["directory"]) / job["bundlefile"])]

    def run_job(self, job, log):
        kind = job["kind"]
        if kind == "command":
            code = self.execute(job["argv"], log, job.get("timeout_seconds"))
            if code != 0:
                raise RuntimeError(f"Command returned {code}: {job['id']}")
            return job.get("expected_artifacts", [])
        if kind.startswith("wait_"):
            return self.wait_for(job, log)
        directory = safe_path(self.root, job["directory"])
        if kind == "make_bundle":
            bundle = make_bundle(directory, job["bundlefile"], job.get("files"), {
                **job.get("provenance", {}),
                "campaign_id": self.plan["campaign_id"], "host": self.host,
                "job_id": job["id"], "plan_sha256": self.plan_hash,
                "source_commit": self.plan.get("source_commit"),
                "base_source_commit": self.plan.get("base_source_commit"),
                "source_files": self.plan["source_files"]})
        else:
            bundle = verify_bundle(directory, job["bundlefile"],
                                   expected_source_files=self.plan["source_files"],
                                   campaign_id=self.plan["campaign_id"])
        return self.bundle_artifact_paths(job, bundle)

    def run(self):
        log = None
        try:
            self.state["status"] = "running"
            self.heartbeat(force=True)
            for job in self.plan["jobs"]:
                self.verify_source()
                previous = self.state["jobs"].get(job["id"], {})
                if previous.get("status") == "complete":
                    verify_receipts(self.root, previous["artifacts"])
                    continue
                attempt = previous.get("attempt", 0) + 1
                history = previous.get("previous_attempts", [])
                if previous:
                    history = history + [{key: value for key, value in previous.items()
                                          if key != "previous_attempts"}]
                log_path = self.runtime / "logs" / self.host / f"{job['id']}.{attempt}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log = log_path.open("xb")
                self.active = {"id": job["id"], "kind": job["kind"], "status": "running",
                               "attempt": attempt, "started_at": now(), "specification": job,
                               "log": str(log_path.relative_to(self.root)),
                               "previous_attempts": history}
                self.state["jobs"][job["id"]] = self.active
                self.state["active_job"] = job["id"]
                self.heartbeat(force=True)
                started = time.monotonic()
                artifacts = self.run_job(job, log)
                self.verify_source()
                self.active.update(status="complete", completed_at=now(),
                                   duration_seconds=time.monotonic() - started,
                                   artifacts=file_receipts(self.root, artifacts))
                self.heartbeat(force=True)
                log.close()
                log = None
                self.active = None
            self.state.update(status="complete", completed_at=now(), active_job=None)
            self.heartbeat(force=True)
            return 0
        except BaseException as error:
            self.stop_child()
            if log is not None:
                log.write(traceback.format_exc().encode())
                log.close()
            if self.active is not None:
                self.active.update(status="failed", failed_at=now(), error=f"{type(error).__name__}: {error}")
            self.state.update(status="failed", updated_at=now(), error=f"{type(error).__name__}: {error}")
            try:
                # Failure reporting must still work after a source/disk gate fails.
                write_json(self.status_path, self.state)
            except OSError as status_error:
                print(f"Unable to persist failure status: {status_error}", file=sys.stderr)
            traceback.print_exc()
            return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()

    def interrupted(signum, _frame):
        raise InterruptedError(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    return Runner(args.root, args.plan).run()


if __name__ == "__main__":
    raise SystemExit(main())
