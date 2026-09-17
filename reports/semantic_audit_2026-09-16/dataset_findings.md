# Dataset-construction semantic audit

**Historical pre-fix evidence.** The record-wide blank-node identity correction is implemented in identity representation v2. Its authorized regeneration reparses blank-bearing raw records and refits V1 on corrected verified training rows. See [the semantic changes](../symbolic_validator_semantics_changes.md) and [current generation results](../identity_generation_summary.md). The isolated v1 counterfactual counts below are not the final regenerated counts.

Date: 2026-09-16. This is a read-only review and in-memory counterfactual. No production records, labels, vocabularies, graphs, or code were modified.

## D1 — Description-specific blank-node scopes split one supplied value into different semantic identities

**Confirmed, high priority: this affects the existing generated dataset.** Focus/witness roles use `blank_scope=source_key` in `src/modules/semantic_identity.py:256`, and historical operations use the same scope at `:274`–`:276`. The description parser instead adds `:description:<index>` at `:300`. When an exported row repeats the same blank-node label in its focus/edit and corresponding entity description, those occurrences become different semantic IDs. The mandatory focus/witness insertion then adds the separate role identity to the description's fact set (`src/modules/evidence_state.py:195`–`:196`).

This contradicts the parser's declared record-scoped identity contract. It can manufacture two distinct values where the supplied projection has one, and deleting the role-bound value leaves its description-bound duplicate behind. Graph construction also receives the two different identities, so this is not confined to an evaluation helper.

### Direct raw-source confirmation

In `data/raw/full/constraint-corrections-single.tsv.gz.full.train.tsv.gz:15837`, the focus is `(Q13147126, P570, _:genid399b006d1f8a40a5b31351c34ad98ecfe9a672aa02)`. Its historical edit deletes that exact triple. The subject JSON has the same owner, the same property, and exactly that one blank-node label as its only P570 value. There is no second witness triple. The current state contains two values, distinguished solely by the parser's extra `description:0` scope. Under one identity for the repeated label, the bounded pre-state has one value and is already satisfied.

The [BASS source schema](https://github.com/Tpt/bass-materials#dataset) identifies the first JSON field as the description of the focus subject and the remaining descriptions as views of the other represented terms. The actual raw row therefore establishes a cross-field recurrence of the supplied label for the same subject/property value. This finding does **not** assign `somevalue` or `novalue` semantics from the label's spelling.

A second direct raw check, `constraint-corrections-oneOf.tsv.gz.full.train.tsv.gz:101`, confirms the same repeated-label split across focus, deletion, and subject description. The structured reproduction records its original fields and parsed values.

### Complete exposure scan and bounded counterfactual

The full scan examined all **1,910,794 parent rows** in the 27 authenticated semantic source shards. It found:

| Observation | Rows |
|---|---:|
| Any blank term in roles, edits, or represented fact columns | 17,800 |
| Same record-local label split across different scope decorations | 820 |
| Role/edit to description aliases among these | 797 |
| Description-only aliases among these | 23 |

The 820 exposures comprise 566 `single`, 230 `oneOf`, 23 `conflictWith`, and one `inverse` row. All 820 original primary transitions were re-evaluated and matched the existing production outcome ledger exactly. Re-evaluating with consistent record-local labels, while keeping the same validators, registry, hierarchy, completeness assumptions, and opaque treatment of blank values, changes **280 primary transitions**:

| Family | Current transition | Consistent-label transition | Rows |
|---|---|---|---:|
| oneOf | violated → violated | violated → satisfied | 13 |
| single | violated → violated | violated → satisfied | 223 |
| single | violated → violated | satisfied → satisfied | 40 |
| single | violated → satisfied | satisfied → satisfied | 4 |

All 280 changed rows have a role/edit to description alias. The 23 description-only exposures have unchanged primary outcomes in this check; equivalence of blank labels across independent description documents should be verified against the source producer before making broader claims about those cases.

### Existing false eligibility and frozen-V1 membership impact

The four currently verified/core rows that become satisfied → satisfied were confirmed directly in the materialized row files:

| Final audited split | Raw source key suffix, all from `constraint-corrections-single.tsv.gz.full.train.tsv.gz` |
|---|---|
| train | `:15837` |
| validation | `:65938`, `:170550` |
| test | `:178419` |

The `train` substring in the raw filename is not the final audited split assignment.

For the counterfactual alone, verified membership adds 236 rows and removes four: **net +232**. Holding **the existing V1 fixed**, core membership adds 234 rows and removes four: **net +230**.

| Final split | Core additions | Core removals | Net core change |
|---|---:|---:|---:|
| train | 165 | 1 | +164 |
| validation | 36 | 2 | +34 |
| test | 33 | 1 | +32 |
| total | 234 | 4 | +230 |

These are diagnostic counts under the current validators. They are **not** a new approved dataset generation and cannot be added blindly to effects of other validator corrections. V1 was not refitted; description-only renaming does not change the raw role/edit bindings used for the existing expressibility flags. Secondary labels were not re-evaluated, so their affected population or outcome-change count is not established here.

The original raw-to-sidecar checks and the zero-difference reconciliation against the prior audit did not detect this: the imported semantic sidecars and regenerated rows share the same parser assumption. Agreement between those paths therefore did not independently establish source identity preservation.

## Other requested checks

- **P2304 is not P4155.** The [P2304 property definition](https://www.wikidata.org/wiki/Property%3AP2304) identifies grouping of violation reports. The [September 2018 constraint-properties table](https://www.wikidata.org/w/index.php?title=Template:Properties_for_constraints&oldid=743752691) describes the same report-grouping purpose. Treating P2304 as a separator would introduce a semantic change; no such conflation was found. The parser conservatively marks P4155-qualified single/distinct definitions unsupported. The current registry contains 124 single and three distinct definitions with P4155.
- Literal datatype/language spellings are preserved, and known Wikidata entity/direct-property aliases are explicitly canonicalized. No additional concrete corpus-backed literal-identity counterexample was established in this bounded review.
- The fixed hierarchy remains declared symbolic background; local P279 facts and successful-deletion tombstones are applied to it. No additional identity-construction defect in that overlay was confirmed here. This statement does not certify the validator's reachability semantics, which are reviewed separately.
- Explicit witnesses and supplied outgoing maps remain the declared bounded evidence. Their closed-world treatment is an adopted research assumption, not a newly discovered construction error.

## Reproduction artifacts

```bash
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python reports/semantic_audit_2026-09-16/training_dataset_blank_audit.py
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python reports/semantic_audit_2026-09-16/training_dataset_blank_full_scan.py
```

- `training_dataset_blank_audit.json`: initial six-shard, 571-focus-blank review; includes raw-source evidence, concrete pre-state values, 571 production-ledger parity assertions, and materialized membership checks for the four false-core rows. Its narrower 185-transition figure is superseded by the full scan.
- `training_dataset_blank_full_scan.json`: all-parent exposure counts, all 820 affected source keys, all 280 changed primary transitions, and frozen-V1 core deltas. Successful full scan: **43.66 seconds**.

The first diagnostic attempt used the wrong name for an evidence accessor and was corrected in the diagnostic script. The first full-scan attempt encountered an Arrow `list<null>` column after 526,168 rows; the diagnostic was updated to skip all-null term arrays and rerun from the beginning. Neither failed attempt changed production data. The final successful run processed all 1,910,794 rows and verified every exposed original outcome against the current ledger.
