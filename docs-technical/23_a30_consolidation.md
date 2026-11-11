# Research consolidation on A30

The canonical repository is `/home/mvazquez/fidelity-safety-gap-validator-work`
on `gpu-wu-a30`. Its control directory is `.runtime/consolidation-20261009` under that repository.
The `CONSOLIDATED_RESEARCH.md` file there indexes the preserved research.
For the current manuscript bundle, see the [supplementary release guide](11_zenodo_release.md).
Consolidation preserves scientific evidence and provenance; it does not change
research conclusions, cohort definitions, acceptance gates or frozen experiment
source commits. See the [research comparison](../docs-conceptual/17_research_state_and_manuscript_comparison.md)
for the interpretation of the experiments.

## Preserved material

| Source | Audited inventory | A30 location |
| --- | --- | --- |
| Original A30 | 59,603 files and 186 symlinks | Existing research paths; superseded tracked source in original Git history and bundles; pending edits in `a30-working-changes/` and retained stashes |
| Complete H100 | 47,676 files and 30 symlinks | `h100/repository/`; seven Git bundles and original working patch in `h100/metadata/` |
| Original laptop workspace | 1,554 files; 334,697,285 bytes | `laptop/workspace/`; original inventory and source bundle in `laptop/` |
| Newer laptop manuscript files | Eight supplemental files; 144,122 bytes | `laptop/updates-20261011/workspace/`; its complete view inventory resolves to 1,557 files and 334,728,677 bytes |
| Portable Markdown | 157 derivative documents | `portable/`; original paths and SHA256 identities recorded in `portable-reports.json` |

Counts describe separate inventories, including overlapping content. They are
not an assertion of that many distinct physical files or unique scientific
examples. Scientific datasets, caches, checkpoints, failed experiments, logs,
source, configurations and reports are included. Virtual environments, Git
internals, Python/test caches, agent settings, runtime SSH credentials and locks
are excluded from file inventories. Git history is preserved separately.

H100 supplied 2,225 unique contents absent from A30, totaling 59,942,600,797 bytes.
The transfer used a scoped NUL-separated file list, checksums and partial-file
recovery through the existing rsync-only key. It completed with exit code zero.
No deletion option was used. Identical binary artifacts share inodes; source and
configuration text is independently copied. Existing modes were not changed
through shared inodes, and no second physical copy of the 60 GB was created.

All 3,591 missing H100 paths are present in its snapshot; 3,588 missing paths
were also added to ordinary A30 research paths. The 38 differing paths are
recorded in `h100-consolidation-audit.json`, retaining H100 versions in the
snapshot and A30 originals in their existing paths or captured Git provenance.
H100 scientific files remain intact.

## Source and experiment locations

The primary A30 branch is `codex/consolidated-research-20261009`, based on laptop
commit `db2383a5b3244036c7d97f98ba61a5995052c382`. Configuration integration commit
`5b2459c9591801811795e8d65a4678c67068e826` preserves A30's B0/M1D edits and
H100's A1/G0 edits together. The documentation commit is then merged into this
branch. `final-receipt.json` records the consolidation merge commit and disk
measurement at that time. The pre-cleanup source and retired files are also
preserved at commit [`bcd54288`](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/commit/bcd54288d3bca77ca18457985b17925b82733d84)
and in the verified bundle under `pre-final-git-cleanup-bcd54288/` in the
control directory. Original primary branch refs remain available.

Imported histories use `refs/consolidation/h100/<worktree>/`,
`refs/consolidation/laptop/`, and `refs/consolidation/laptop-docs/`. Original A30
pending configurations and the untracked grouped helper have byte-identical
copies under `a30-working-changes/` and retained stashes. Newer uncommitted laptop
manuscript files are archived separately; unrelated laptop changes are not
included in the consolidation documentation commit.

| Frozen A30 worktree | Unchanged HEAD | Material |
| --- | --- | --- |
| `.runtime/stability-full-worktree` | `dda58ccc6aee150f8b7aa2a0f04df33afef8e675` | Completed matched-backbone full-data B0/A1 checkpoints in `models/stability_full_*` |
| `.runtime/stability-precision-worktree` | `0d3d09339fe0a6d1f897677ea0ae157275bb7ef1` | Ordinary production evaluator, BF16 final audit and full non-neural baseline results |
| `.runtime/grouped-training-worktree` | `85d47d9cba30f148f25554fa17773f61305b456a` | Grouped parent and pressure-off models, seeds 42/43/44 |
| `.runtime/semantic-pilots-20260921-worktree` | `e1f78bea3a95fb39bbfe52b0e7820db949f600c4` | Semantic pilot artifacts |
| `.runtime/stability-runtime-check` | `a1d2f003b48cbc3f540180162362e099ed62044e` | Runtime and normalization diagnostics |
| `.runtime/stability-worktree` | `384363241f0638f22ac924e010a98f88b2d66be8` | Original stability diagnostics |

The consolidation audit verified all seven A30 worktrees as clean at integration.
Frozen experiment HEADs remain unchanged. The original grouped
checkability gate remains failed and confirmation remains unopened.

## Verification and receipts

`materialization-status.json` and `h100-consolidation-audit.json` record exhaustive
snapshot hash and symlink verification. `finalization-status.json` binds the
original laptop hash verification, bundle imports, preserved stashes, config
integration and clean worktrees. The independent `a30-final-byte-audit.json`
rehashes original A30 material, the complete H100 snapshot, original laptop
files and the supplemental laptop view. Superseded tracked A30 source is checked
against original Git objects and mapped per file. It also checks original bundle
SHA256 identities and the exact integrated configuration bytes.

`h100-final-byte-audit.json` rehashes H100 source, checks for new scientific paths
since the inventory, and verifies that its original worktree HEADs and pending
changes remain unchanged. `final-receipt.json` binds both independent audits,
final source identities, counts, clean states and remaining disk space.
`SHA256SUMS` binds the final index, reports, inventories, bundles and receipts.
Receipts are collected locally under
`outputs/consolidation-20261009/receipts/` in the laptop workspace.

Portable reports only rewrite link destinations. Original laptop-local source
paths remain in their provenance headers and manifest; archived original reports
retain their verified bytes. The final index links current source, completed
stability and grouped models, the full H100 snapshot, laptop reports and preserved
differences. About 10.3 GB remained after materialization; consult the final
receipt for capacity after documentation integration.
