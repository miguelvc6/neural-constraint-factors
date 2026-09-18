#!/usr/bin/env python3
"""Run real 07/08 CLIs uninterrupted and resumed on a tiny, separate CPU sample."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from modules.paper_suite import DEFAULT_VARIANT, run_names
from smoke_paper_suite import prepare, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', default='cuda_smoke_recovery_20260917_minocc100')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--shuffle-buffer-size', type=int, default=0,
                        help='Exercise opt-in proposal stream shuffling in the B0 recovery comparison.')
    args = parser.parse_args()
    if not args.variant.startswith('cuda_smoke_recovery_'):
        raise ValueError('Recovery checks require a separate smoke variant')
    os.chdir(ROOT)
    output = ROOT / '.runtime' / args.variant
    output.mkdir(exist_ok=True, parents=True)
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    steps = []
    def run(name, command, expected=0):
        marker = output / (name + '.json')
        if args.resume and marker.exists() and json.loads(marker.read_text())['returncode'] == expected:
            return
        with (output / (name + '.log')).open('w') as log:
            result = subprocess.run([sys.executable, *command], env=environment, stdout=log, stderr=subprocess.STDOUT)
        record = {'name': name, 'command': command, 'returncode': result.returncode, 'expected': expected}
        write_json(marker, record)
        if result.returncode != expected:
            raise RuntimeError(f'{name}: unexpected exit {result.returncode}; see {output}')
        steps.append(record)
    if not args.resume:
        prepare(DEFAULT_VARIANT, args.variant, train_rows=32, val_rows=16)
    run('graphs', ['scripts/build_identity_dataset.py', '--stage', 'graphs',
                  '--output', f'data/interim/{args.variant}', '--workers', '1'])
    names = run_names(args.variant)
    run('proposal', ['src/07_train.py', '--experiment-config', f'models/{names["A1"]}/config.json'])
    results = {}
    for system, script in (('B0', 'src/07_train.py'), ('G0', 'src/08_train_reranker.py')):
        source = json.loads((ROOT / 'models' / names[system] / 'config.json').read_text())
        source['training_config'].update(num_epochs=3, early_stopping_rounds=10)
        if system == 'B0':
            source['training_config']['stream_shuffle_buffer_size'] = args.shuffle_buffer_size
        directories = {}
        for mode in ('whole', 'resumed'):
            directory = ROOT / 'models' / f'recovery_{system}_{mode}__{args.variant}'
            directories[mode] = directory
            if not args.resume:
                write_json(directory / 'config.json', source)
            command = [script, '--experiment-config', str(directory / 'config.json')]
            if mode == 'resumed':
                run(system + '_interruption', command + ['--stop-after-epoch', '1'], expected=75)
                if not args.resume and (directory / 'training_complete.json').exists():
                    raise AssertionError('Interrupted run was marked complete')
                command += ['--resume']
            run(system + '_' + mode, command)
        payloads = {mode: torch.load(directory / 'checkpoint.recovery.pth', map_location='cpu', weights_only=False)
                    for mode, directory in directories.items()}
        for field in ('model_state',):
            for key, value in payloads['whole'][field].items():
                if not torch.equal(value, payloads['resumed'][field][key]):
                    raise AssertionError(f'{system} resumed weights differ: {key}')
        for field in ('train_loss', 'val_loss'):
            assert payloads['whole']['progress']['history'][field] == payloads['resumed']['progress']['history'][field], system
        selected = {mode: torch.load(directory / 'checkpoint.pth', map_location='cpu', weights_only=False)
                    for mode, directory in directories.items()}
        assert all(torch.equal(value, selected['resumed']['model_state'][key]) for key, value in selected['whole']['model_state'].items()), system
        results[system] = {'status': 'passed', 'epochs': 3, 'selected_weights_equal': True, 'last_weights_equal': True}
    write_json(output / 'result.json', {'status': 'passed', 'device': 'cpu', 'paper_result': False,
               'variant': args.variant, 'stream_shuffle_buffer_size': args.shuffle_buffer_size, 'systems': results})
    print(json.dumps(results))


if __name__ == '__main__':
    main()
