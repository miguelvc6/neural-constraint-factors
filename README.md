# Neural Constraint Factors for Wikidata Repair

This repository accompanies *Learning Repair Consequences by Combining Neural Constraint
Factors and Symbolic Verification*. The models learn from historical Wikidata
edits and predict how candidate edits affect individual constraints. Executable
validators use bounded local evidence and a fixed 2018 class hierarchy to score
outcomes and accept or reject proposed repairs.

## Manuscript and artifacts

- [Manuscript source](paper_latex/main.tex), [appendix](paper_latex/appendix.tex),
  and [citation metadata](CITATION.cff).
- [Supplementary bundle and verification instructions](docs-technical/11_zenodo_release.md)
  for the compiled paper, source, benchmark inputs, model checkpoints, and
  results.
- [Documentation index](docs/README.md) for the research protocols, implementation
  guides, and archived execution records.

The verified supplementary candidate is *v2.0.0-rc.3*. It is stored on
`gpu-wu-a30` and records the exact source commit. The release guide lists its
location and checksum manifest.

## Reported studies

| Study | Evaluation |
| --- | --- |
| RQ1 · Historical fidelity and repair outcomes | Passive and Factor GNNs plus four deterministic baselines on the corrected ordinary benchmark. The core test contains 183,214 rows and the broader verified test contains 198,757. |
| RQ2 · Consequence learning and candidate selection | Three model seeds on a subject-grouped development split with a withheld interaction between conflicts-with and subject-type constraints on the same focus predicate. The independently trained no-message control retains factor inputs and reads. |
| RQ3 · Budgeted symbolic verification | Candidate orderings at budgets of 1, 2, 4, and 8 checks, using the same acceptance criterion. The 7,510 interaction rows and 612 ordinary development rows are reported separately. |

The grouped analyses are exploratory. The sealed confirmation partition remains
unopened. See the [manuscript](paper_latex/main.tex) for the complete results,
metrics, and scope of the claims.

## Local checks

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). These focused tests run
without the full benchmark, checkpoints, or CUDA.

```bash
uv sync --locked --group dev --python 3.12
uv run --locked pytest -q \
  tests/test_validator_semantics_v4.py tests/test_verification_efficiency.py
```

To compile the manuscript with Tectonic, run `tectonic main.tex` from
`paper_latex/`. The appendix, bibliography, and figure sources are included in
that directory.

## Repository layout

| Location | Contents |
| --- | --- |
| [paper_latex](paper_latex/) | Manuscript, appendix, bibliography, and figures |
| [src](src/) and [scripts](scripts/) | Data preparation, models, validators, evaluation, and artifact packaging |
| [tests](tests/) | Regression and reproducibility checks |
| [models](models/) | Tracked configuration templates. The release bundle contains the exact reported-run configurations. |
| [docs-conceptual](docs-conceptual/) and [docs-technical](docs-technical/) | Research rationale and technical documentation |
| [reports](reports/) | Dataset, validator, and historical readiness audits |

[Licence scope](LICENSES/README.md) covers MIT software, CC BY 4.0
author-created research artifacts, and the separate terms for upstream data and
third-party files.
