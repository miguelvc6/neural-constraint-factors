#!/usr/bin/env python3
"""Durable, single-GPU host queues and verified H100-to-A30 result collection.

prepare only freezes a ledger; run explicitly starts experiments. All paths in
the ledger are relative to this checkout. H100 owns A1/G0, A30 owns B0/M1D/M1C
and shared baselines. The local worker lock remains held while children run.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / 'campaigns/corrected-v2.json'
ENV = {'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'PYTHONUNBUFFERED': '1',
       'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': 'src'}
LOCK_FDS = []


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def safe_path(relative, root=ROOT):
    path = root / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts or path.is_symlink():
        raise ValueError(f'Unsafe bundle path: {relative}')
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes root: {relative}')
    return path


def inventory(paths, root=ROOT):
    result = {}
    for relative in paths:
        path = safe_path(relative, root)
        files = sorted(path.rglob('*')) if path.is_dir() else [path]
        if not path.exists():
            raise FileNotFoundError(path)
        for file in files:
            if file.is_symlink():
                raise ValueError(f'Bundle may not contain symlinks: {file}')
            if file.is_file():
                result[file.relative_to(root).as_posix()] = {'sha256': digest(file), 'bytes': file.stat().st_size}
    return result


def verify(files, root=ROOT):
    for relative, expected in files.items():
        path = safe_path(relative, root)
        if not path.is_file() or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError(f'Artifact verification failed: {path}')


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another worker owns {path}') from exc
        LOCK_FDS.append(handle.fileno())
        try:
            yield
        finally:
            LOCK_FDS.remove(handle.fileno())


def commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def prepare(plan, campaign):
    if campaign.exists():
        raise FileExistsError(f'Immutable campaign already exists: {campaign}')
    jobs = read(plan)
    remote_repository_subdir(jobs)
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    state = {'schema_version': 1, 'created_at': now(), 'source_commit': commit(),
             'plan_sha256': digest(plan), 'plan': jobs, 'environment': ENV,
             'source_files': inventory([p for p in tracked if p and p not in jobs['config_paths']]),
             'input_files': inventory(jobs['input_paths']),
             'initial_configs': inventory(jobs['config_paths'])}
    write(campaign / 'manifest.json', state)
    print(f'Prepared {len(jobs["jobs"])} jobs; no experiments started: {campaign}')


def telemetry(pid):
    result = {'timestamp': now(), 'pid': pid}
    try:
        import psutil
        processes = [psutil.Process(pid)]
        processes.extend(processes[0].children(recursive=True))
        result['rss_bytes'] = sum(p.memory_info().rss for p in processes if p.is_running())
        result['cpu_seconds'] = sum(sum(p.cpu_times()[:2]) for p in processes if p.is_running())
    except Exception as exc:
        result['process_sample_error'] = str(exc)
    for name in ('cpu.stat', 'memory.current', 'memory.peak'):
        p = Path('/sys/fs/cgroup') / name
        if p.exists():
            result[name] = p.read_text().strip()
    try:
        st = os.statvfs('/dev/shm')
        result['shared_memory_used_bytes'] = (st.f_blocks - st.f_bfree) * st.f_frsize
        result['gpu'] = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
            '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return result


def execute(argv, log, telemetry_path, heartbeat=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as stdout, telemetry_path.open('w') as metrics:
        process = subprocess.Popen(argv, cwd=ROOT, stdout=stdout, stderr=subprocess.STDOUT,
                                   env={**os.environ, **ENV}, pass_fds=tuple(LOCK_FDS))
        last_heartbeat = time.monotonic()
        while process.poll() is None:
            metrics.write(json.dumps(telemetry(process.pid)) + '\n')
            metrics.flush()
            if heartbeat and time.monotonic() - last_heartbeat >= 60:
                heartbeat()
                last_heartbeat = time.monotonic()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        return process.returncode


def validate_outputs(job):
    files = inventory(job['outputs'])
    if job['outputs'] and not files:
        raise ValueError('Expected outputs are empty')
    if job['action'] == 'train':
        directory = ROOT / job['run_directory']
        completion = read(directory / 'training_complete.json')
        if completion['status'] != 'complete' or completion['completed_epochs'] < 1:
            raise ValueError('Training did not complete')
        for name, item in completion['artifacts'].items():
            if digest(directory / name) != item['sha256']:
                raise ValueError(f'Training completion changed: {name}')
        sys.path.insert(0, str(ROOT / 'src'))
        from modules.paper_suite import validate_training_inputs
        history = read(directory / 'training_history.json')
        validate_training_inputs(ROOT, history['training_provenance'], read(directory / 'config.json')['model_config'])
    for path in job['outputs']:
        if path.endswith('predictions.manifest.json'):
            manifest = read(ROOT / path)
            prediction = (ROOT / path).with_name('predictions.parquet')
            if manifest['schema_version'] != 3 or digest(prediction) != manifest['predictions']['sha256'] or manifest['row_count'] < 1:
                raise ValueError(f'Invalid predictions: {prediction}')
    return files


def remote_repository_subdir(plan):
    """Optional destination beneath the existing restricted rsync repository."""
    value = plan.get('remote_repository_subdir', '')
    if not isinstance(value, str) or (value and (
        not re.fullmatch(r'[A-Za-z0-9_.][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.][A-Za-z0-9_.-]*)*', value)
        or any(part in ('.', '..') for part in value.split('/'))
    )):
        raise ValueError('remote_repository_subdir must be a safe relative path without . or .. components')
    return value


def synchronize(campaign, *, export=None):
    """H100 initiates all traffic using a repository-restricted rsync SSH key."""
    source = export if export else campaign / 'h100.json'
    destination = f'incoming/{campaign.name}/' + ('h100-bundle/' if export else 'h100-status/')
    prefix = remote_repository_subdir(read(campaign / 'manifest.json')['plan'])
    if prefix:
        destination = prefix + '/' + destination
    base = [str(ROOT / '.runtime/tools/rsync'), '-rlt', '--partial-dir=.rsync-partial',
            '-e', 'ssh -F .runtime/ssh/config', '--mkpath']
    args = base + (['--exclude=bundle.json'] if export else []) + [str(source) + ('/' if export else ''),
            'a30-experiments:' + destination]
    subprocess.run(args, cwd=ROOT, check=True)
    if export:
        # Publish the commit marker only after all immutable content arrives.
        subprocess.run(base + [str(export / 'bundle.json'), 'a30-experiments:' + destination], cwd=ROOT, check=True)


def export_bundle(campaign, state, host):
    plan = read(campaign / 'manifest.json')
    paths = list(plan['plan']['bundles'][host])
    # Logs and successful completion records are part of the stable result bundle.
    relative = campaign.relative_to(ROOT)
    paths += [str(relative / f'{host}.json'), str(relative / 'logs' / host)]
    files = inventory(paths)
    export = campaign / f'export-{host}'
    if export.exists():
        verify(read(export / 'bundle.json')['files'], export)
        return export
    temporary = campaign / f'export-{host}.partial'
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    for path in files:
        source, target = safe_path(path), safe_path(path, temporary)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, target)
    write(temporary / 'bundle.json', {'schema_version': 1, 'host': host,
          'source_commit': plan['source_commit'], 'manifest_sha256': digest(campaign / 'manifest.json'),
          'directories': plan['plan']['bundles'][host], 'files': files, 'completed_at': now()})
    os.replace(temporary, export)
    return export


def collect(campaign):
    incoming = ROOT / 'incoming' / campaign.name / 'h100-bundle'
    receipt = campaign / 'collection.json'
    if receipt.exists():
        verify(read(receipt)['files'])
        return True
    if not (incoming / 'bundle.json').exists():
        return False
    bundle = read(incoming / 'bundle.json')
    if bundle['manifest_sha256'] != digest(campaign / 'manifest.json') or bundle['source_commit'] != commit():
        raise ValueError('Incoming bundle belongs to another source or campaign')
    expected = read(campaign / 'manifest.json')['plan']['bundles']['h100']
    if bundle['directories'] != expected:
        raise ValueError('Unexpected ownership in bundle')
    journal = campaign / 'collection-progress.json'
    progress = read(journal) if journal.exists() else {'promoted': []}
    for relative in expected:
        if relative not in progress['promoted'] and not safe_path(relative, incoming).exists() and safe_path(relative).exists():
            verify({p: v for p, v in bundle['files'].items() if p.startswith(relative + '/')})
            progress['promoted'].append(relative)
            write(journal, progress)
    for relative, identity in bundle['files'].items():
        promoted = any(relative.startswith(directory + '/') for directory in progress['promoted'])
        verify({relative: identity}, ROOT if promoted else incoming)
    archive = campaign / 'initial-configs'
    archive.mkdir(exist_ok=True)
    for relative in expected:
        if relative in progress['promoted']:
            continue
        source, destination = safe_path(relative, incoming), safe_path(relative)
        # Recover a crash between directory rename and journal update.
        if not source.exists() and destination.exists():
            verify({p: v for p, v in bundle['files'].items() if p.startswith(relative + '/')})
            progress['promoted'].append(relative)
            write(journal, progress)
            continue
        if destination.exists():
            if set(p.name for p in destination.iterdir()) != {'config.json'}:
                raise FileExistsError(f'Refusing to replace existing results: {destination}')
            os.replace(destination, archive / destination.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)
        progress['promoted'].append(relative)
        write(journal, progress)
    # Keep transferred host logs/status alongside the authoritative ledger.
    for relative in bundle['files']:
        if any(relative.startswith(directory + '/') for directory in expected):
            continue
        source, target = safe_path(relative, incoming), safe_path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    verify(bundle['files'])
    write(receipt, bundle)
    return True


def run(campaign, host):
    frozen = read(campaign / 'manifest.json')
    if frozen['source_commit'] != commit():
        raise ValueError('Execution commit differs from frozen campaign')
    # Refuse code changes while allowing trainers to serialize resolved configs.
    dirty = subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'], cwd=ROOT, text=True).splitlines()
    if any(path not in frozen['plan']['config_paths'] for path in dirty):
        raise ValueError(f'Uncommitted execution source: {dirty}')
    state_path = campaign / f'{host}.json'
    state = read(state_path) if state_path.exists() else {'host': host, 'jobs': {}, 'status': 'prepared'}
    def verify_source():
        if frozen['source_commit'] != commit():
            raise ValueError('Execution commit changed during the campaign')
        verify(frozen['source_files'])
    with lock(ROOT / '.runtime/locks' / f'gpu-{host}.lock'):
        verify_source()
        verify(frozen['input_files'])
        for config, identity in frozen['initial_configs'].items():
            directory = (ROOT / config).parent
            if not (directory / 'checkpoint.recovery.pth').exists() and not (directory / 'training_complete.json').exists():
                verify({config: identity})
        jobs = [job for job in frozen['plan']['jobs'] if job['host'] == host]
        state['status'] = 'running'
        state['updated_at'] = now()
        write(state_path, state)
        for job in jobs:
            verify_source()
            if job['id'] in state['jobs'] and state['jobs'][job['id']]['status'] == 'complete':
                verify(state['jobs'][job['id']]['files'])
                continue
            if job['action'] == 'collect':
                while not collect(campaign):
                    peer = ROOT / 'incoming' / campaign.name / 'h100-status/h100.json'
                    if peer.exists() and read(peer)['status'] == 'failed':
                        raise RuntimeError('H100 failed; inspect its published status and resume that queue')
                    state['waiting_for'] = 'H100 verified bundle'
                    state['updated_at'] = now()
                    write(state_path, state)
                    time.sleep(30)
                state['jobs'].update(read(campaign / 'h100.json')['jobs'])
                state['jobs'][job['id']] = {'status': 'complete', 'files': {}}
                write(state_path, state)
                continue
            for dependency in job['depends_on']:
                if state['jobs'].get(dependency, {}).get('status') != 'complete':
                    raise ValueError(f'{job["id"]}: incomplete dependency {dependency}')
            attempt = int(state['jobs'].get(job['id'], {}).get('attempt', 0)) + 1
            stem = re.sub('[^a-zA-Z0-9_-]', '_', job['id']) + f'.{attempt}'
            logfile = campaign / 'logs' / host / (stem + '.log')
            argv = job['argv'][:]
            if job['action'] == 'train' and (ROOT / job['run_directory'] / 'checkpoint.recovery.pth').exists():
                argv.append('--resume')
            record = {'status': 'running', 'attempt': attempt, 'argv': argv,
                      'started_at': now(), 'log': str(logfile.relative_to(ROOT)),
                      'source_commit': frozen['source_commit']}
            state['jobs'][job['id']] = record
            write(state_path, state)
            if host == 'h100':
                synchronize(campaign)
            def heartbeat():
                state['updated_at'] = now()
                write(state_path, state)
                if host == 'h100':
                    try:
                        synchronize(campaign)
                    except subprocess.SubprocessError as exc:
                        # Preserve local training during a temporary transfer outage.
                        print(f'Status synchronization will retry: {exc}', flush=True)
            run_lock = job.get('run_directory', 'shared-' + host).replace('/', '_')
            with lock(ROOT / '.runtime/locks' / (run_lock + '.lock')):
                code = execute(argv, logfile, logfile.with_suffix('.telemetry.jsonl'), heartbeat)
            record.update(return_code=code, finished_at=now())
            try:
                if code:
                    raise RuntimeError(f'Process exit {code}: {job["id"]}; see {logfile}')
                verify_source()
                record['files'] = validate_outputs(job)
                record['status'] = 'complete'
            except Exception as exc:
                record.update(status='failed', error=str(exc))
                state['status'] = 'failed'
                write(state_path, state)
                if host == 'h100':
                    synchronize(campaign)
                raise
            write(state_path, state)
        verify(frozen['input_files'])
        state.update(status='complete', updated_at=now())
        state.pop('waiting_for', None)
        write(state_path, state)
        if host == 'h100':
            export = export_bundle(campaign, state, host)
            synchronize(campaign, export=export)
            synchronize(campaign)
        print(f'{host} queue complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'collect', 'status', 'dry-run'))
    parser.add_argument('--campaign', type=Path, default=Path('.runtime/campaigns/corrected-v2-20260917'))
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--host', choices=('a30', 'h100'))
    args = parser.parse_args()
    os.chdir(ROOT)
    campaign = safe_path(str(args.campaign))
    if args.action == 'prepare':
        prepare(args.plan, campaign)
    elif args.action == 'run':
        if not args.host:
            parser.error('--host is required')
        run(campaign, args.host)
    elif args.action == 'collect':
        if not collect(campaign):
            raise RuntimeError('No complete H100 bundle received')
    elif args.action == 'dry-run':
        for job in read(args.plan)['jobs']:
            if not args.host or job['host'] == args.host:
                print(job['host'], job['id'], job['argv'])
    else:
        for host in ('a30', 'h100'):
            path = campaign / f'{host}.json'
            print(host, json.dumps(read(path) if path.exists() else {'status': 'not_started'}))


if __name__ == '__main__':
    main()
