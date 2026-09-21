#!/usr/bin/env python3
"""Run a frozen per-host semantic pilot plan in a persistent remote session."""
from __future__ import annotations
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path.cwd().resolve()
DIR = ROOT / '.runtime/semantic-pilots-v1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.pending')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_source(plan):
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==plan['source_commit']
    for path,digest in plan['source_files'].items():
        assert sha(ROOT/path)==digest,path


def export_epoch(run, parent, epoch):
    # Preserve the current epoch before recovery advances; optimizer/RNG stay in recovery.
    import torch
    saved=torch.load(run/'checkpoint.recovery.pth',map_location='cpu',weights_only=False)
    assert saved['progress']['completed_epochs']==epoch
    target=run/'epochs'/f'epoch-{epoch:03d}'
    assert not target.exists()
    target.mkdir(parents=True)
    cfg=json.loads((run/'config.json').read_text())
    template=torch.load(parent/'checkpoint.pth',map_location='cpu',weights_only=False)
    template.update(model_state=saved['model_state'],model_cfg=cfg['model_config'],training_cfg=cfg['training_config'],
        best_epoch=None,checkpoint_epoch=epoch,checkpoint_role='epoch',
        training_provenance=saved['contract']['provenance'])
    assert all(torch.isfinite(v).all() for v in template['model_state'].values() if v.is_floating_point())
    torch.save(template,target/'checkpoint.pth')
    shutil.copyfile(run/'config.json',target/'config.json')
    write(target/'epoch.json',dict(epoch=epoch,recovery_sha256=sha(run/'checkpoint.recovery.pth'),
        checkpoint_sha256=sha(target/'checkpoint.pth'),parent_sha256=sha(parent/'checkpoint.pth')))
    return target


def main():
    host=sys.argv[1]
    plan_path=DIR/f'{host}-plan.json'
    plan=json.loads(plan_path.read_text())
    lock=(DIR/f'{host}.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=DIR/f'{host}.json'
    assert not path.exists(),'Inspect an existing queue before restarting'
    state=dict(host=host,status='starting',pid=os.getpid(),started_at=now(),jobs={},plan_sha256=sha(plan_path))
    env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
        'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1'}
    write(path,state)

    def execute(name,argv,expected=0):
        verify_source(plan)
        log=DIR/'logs'/host/(name+'.log')
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('x') as handle:
            child=subprocess.Popen(argv,env=env,stdout=handle,stderr=subprocess.STDOUT,cwd=ROOT)
            record=state['jobs'][name]=dict(status='running',pid=child.pid,argv=argv,log=str(log.relative_to(ROOT)),started_at=now())
            state.update(status='running',current_job=name)
            write(path,state)
            while child.poll() is None:
                state['updated_at']=now();write(path,state);time.sleep(10)
        record.update(return_code=child.returncode,finished_at=now())
        assert child.returncode==expected,f'{name} returned {child.returncode}, expected {expected}; see {log}'
        record['status']='complete';write(path,state)

    def sync():
        if host!='h100':
            return
        export=DIR/'export'
        export.mkdir(exist_ok=True)
        files={}
        for root in [ROOT/plan['parent'],*(ROOT/x['run'] for x in plan['pilots']),DIR/'diagnostics',DIR/'logs'/host]:
            if not root.exists():continue
            for p in root.rglob('*'):
                if p.is_file() and '.pending' not in p.name:
                    name=str(p.relative_to(ROOT));files[name]=dict(sha256=sha(p),size_bytes=p.stat().st_size)
                    dest=export/name;dest.parent.mkdir(parents=True,exist_ok=True)
                    # Copy the mutable state; do not let an export mutate during transfer.
                    shutil.copyfile(p,dest)
        for p in [path,plan_path]:
            name=str(p.relative_to(ROOT));files[name]=dict(sha256=sha(p),size_bytes=p.stat().st_size)
            dest=export/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        write(export/'bundle.json',dict(source_commit=plan['source_commit'],exported_at=now(),status=state['status'],files=files))
        command=[str(ROOT/'.runtime/tools/rsync'),'-rlt','--checksum','--partial-dir=.rsync-partial','--mkpath',
                 '-e','ssh -F .runtime/ssh/config']
        destination='a30-experiments:.runtime/semantic-pilots-20260921-worktree/incoming/semantic-pilots-v1/h100/'
        subprocess.run(command+['--exclude=bundle.json',str(export)+'/',destination],check=True,timeout=7200)
        subprocess.run(command+[str(export/'bundle.json'),destination],check=True,timeout=120)

    try:
        verify_source(plan)
        assert sha(ROOT/plan['parent']/'checkpoint.pth')==plan['parent_sha256']
        if plan.get('wait_for'):
            while True:
                previous=json.loads(Path(plan['wait_for']).read_text())
                if previous['status']=='complete':break
                if previous['status']=='failed':raise RuntimeError('Prior H2 queue failed; inspect before continuing')
                state.update(status='waiting_for_previous_campaign',updated_at=now());write(path,state);time.sleep(30)
        diagnostic=DIR/'diagnostics'/host/'parent'
        execute('parent-oracle',['.venv/bin/python','-u','scripts/evaluate_semantic_pilot.py',
            '--run-directory',plan['parent'],'--output-dir',str(diagnostic),'--oracle','--per-family',str(plan['per_family'])])
        baseline=json.loads((diagnostic/'summary.json').read_text())
        assert baseline['rows']==10*plan['per_family']
        counts=baseline['oracle_counts']
        if host == 'h100':
            assert counts['safe_preserving_available']>counts['selected_safe_preserving'], 'No safe-preserving selection headroom; inspect diagnostic before training'
        for epoch in range(1,4):
            for pilot in plan['pilots']:
                run=ROOT/pilot['run']
                execute(f'{pilot["id"]}-train-{epoch}', ['.venv/bin/python','-u','src/07_train.py',
                    '--experiment-config',str(run/'config.json'),'--stop-after-epoch',str(epoch)]+(['--resume'] if epoch>1 else []),expected=75)
                selected=export_epoch(run,ROOT/plan['parent'],epoch)
                execute(f'{pilot["id"]}-val-{epoch}',['.venv/bin/python','-u','scripts/evaluate_semantic_pilot.py',
                    '--run-directory',str(selected),'--output-dir',str(selected/'semantic_validation'),
                    '--per-family',str(plan['per_family'])])
                sync()
        for pilot in plan['pilots']:
            run=ROOT/pilot['run']
            execute(f'{pilot["id"]}-finalize',['.venv/bin/python','-u','src/07_train.py','--experiment-config',str(run/'config.json'),'--resume'])
        state.update(status='pilots_complete',finished_at=now());write(path,state)
        sync()
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',updated_at=now());write(path,state)
        raise


if __name__=='__main__':
    main()
