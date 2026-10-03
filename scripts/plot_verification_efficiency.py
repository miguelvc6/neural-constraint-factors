#!/usr/bin/env python3
"""Plot all frozen event-budget results from a completed verification analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    directory = Path(args.analysis_directory).resolve()
    summary_file = directory / 'summary.json'
    summary = json.loads(summary_file.read_text())
    status = json.loads((directory / 'status.json').read_text())
    if (status['status'] != 'complete' or summary['status'] != 'complete' or
            sha256(summary_file) != status['summary_sha256']):
        raise ValueError('Expected a completed, hash-verified summary')
    output = directory / 'figures'
    output.mkdir(exist_ok=False)
    styles = [
        ('a1', 'A1 + action head', '#1864ab', 'o', '-'),
        ('b0', 'B0 + action head', '#d9480f', 's', '-'),
        ('a1_off', 'A1 pressure off + action head', '#2b8a3e', '^', '-'),
        ('b0_historical', 'B0 historical scores', '#7950a2', 'D', '--'),
        ('random', 'Uniform random expectation', '#6b7280', 'x', ':'),
        ('pool_order', 'Original pool order', '#a16207', '+', '--'),
    ]
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True, sharey=True)
    for ax, seed in zip(axes, summary['per_seed']):
        scope = seed['scopes']['selection_event']
        for method, label, color, marker, line in styles:
            metrics = scope['methods'][method]
            ax.plot([m['budget'] for m in metrics],
                    [m['accepted_repairs_per_all_rows'] for m in metrics],
                    label=label, color=color, marker=marker, linestyle=line,
                    linewidth=1.7, markersize=4)
        ceiling = scope['exhaustive_reference']['yield']
        ax.axhline(ceiling, color='#adb5bd', linewidth=1, linestyle='--')
        ax.annotate(f'Pool ceiling {ceiling:.1%}', (8, ceiling),
                    xytext=(-3, 6), textcoords='offset points', ha='right',
                    fontsize=8, color='#495057')
        ax.axvline(2, color='#dee2e6', zorder=0)
        ax.set_title(f"Training seed {seed['seed']}")
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8], ['1', '2', '4', '8'])
        ax.set_ylim(0, .255)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel('Candidate validation budget')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Acceptable repairs / all event rows')
    fig.suptitle('Existing models: verified repair yield under limited budgets', y=.97)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .09),
               ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .02,
             '7,510 development event rows per seed; shared precheck and acceptance criterion. '
             'Lines show exact tie/random expectations.\n'
             'Budgets stop at the first acceptable repair; candidate counts exclude inference costs. '
             'No independent confirmation.',
             ha='center', fontsize=8, color='#495057')
    fig.subplots_adjust(left=.07, right=.98, top=.86, bottom=.29, wspace=.11)
    paths = []
    for extension in ['png', 'pdf']:
        path = output / f'verification_budget_yield.{extension}'
        fig.savefig(path, dpi=180, facecolor='white')
        paths.append(path)
    plt.close(fig)
    receipt = {'summary_sha256': sha256(summary_file),
               'plot_source_sha256': sha256(Path(__file__)),
               'artifacts': {p.name: sha256(p) for p in paths},
               'role': 'selection_event', 'seeds': [r['seed'] for r in summary['per_seed']],
               'methods': [r[0] for r in styles], 'budgets': summary['protocol']['budgets']}
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-directory', required=True)
    run(parser.parse_args())
