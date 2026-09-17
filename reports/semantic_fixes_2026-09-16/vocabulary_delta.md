# Output-vocabulary delta after semantic correction

The corrected vocabulary adds exactly one entity constant, `wd:Q8837`, increasing entity constants from **3,039 to 3,040**. Its fixed input-feature ID and output class ID are both **44810**. Existing entity IDs, predicate classes, and role classes are unchanged. The threshold-100 input-feature vocabulary is unchanged; this threshold is not a minimum frequency for targets in the new training cohort.

The addition has one eligible origin in the **assigned training split**: source index **1825424**, source key `constraint-corrections-oneOf.tsv.gz.full.test.tsv.gz:11`. Here `Q8837` is the historical `add_object`, differs from all six pre-edit roles, and has an eligible existing feature ID. The stored split is authoritative: historical archive filenames retain older split names and do not define the current parent splits. Neither held-out target was used to fit the vocabulary.

This training row previously had primary outcomes **violated → violated**; the corrected outcomes are **violated → satisfied**. Its blank-node object in the description previously had an extra `:description:0` scope and differed from the same node in the historical deletion. The corrected record uses one blank-node scope, so the deletion removes the intended fact and the row enters the verified training population.

Comparing the old and new vocabulary payloads with the **same current v2 encoder and corrected records** gives exactly three complete historical-edit coverage gains:

| Assigned split | Source index | Source key | Archived v3 primary | Corrected v4 primary | Old → new complete edit coverage |
|---|---:|---|---|---|---|
| Train | 1825424 | `constraint-corrections-oneOf.tsv.gz.full.test.tsv.gz:11` | Violated → violated | Violated → satisfied | Unexpressible → expressible |
| Validation | 848009 | `constraint-corrections-oneOf.tsv.gz.full.train.tsv.gz:2038` | Violated → satisfied | Violated → satisfied | Unexpressible → expressible |
| Test | 850686 | `constraint-corrections-oneOf.tsv.gz.full.train.tsv.gz:4715` | Violated → satisfied | Violated → satisfied | Unexpressible → expressible |

Each row previously lacked only the `add_object` class for `Q8837`; all six slots are now representable. The validation and test rows were already verified under the archived primary outcomes. There are **no coverage losses**. These are results of the isolated vocabulary delta study, not final core-generation or acceptance counts. They do not equate all changes in the final core cohort with vocabulary changes.

The check scanned all **1,910,794** parent records, including **1,323,361** currently verified records, using only identifiers, six roles, and six historical slots. Seven parent records mention `Q8837` in those fields; exactly three are verified, one per assigned split. Because no other class set changed, verified edits without this constant cannot change representability in this comparison. No model training or candidate recall measurement was performed.

[Machine-readable evidence](vocabulary_delta.json) records every matching verified row, six-slot encodings, split totals, archived primary outcomes, blank-node identity evidence, and source/manifest/vocabulary hashes.
