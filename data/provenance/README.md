# Provenance files

These four files are **not** used to train any model. They are the inputs to the
dataset-composition numbers in the paper's Methods, so they ship with the
repository to keep those numbers reproducible. They total ~130 kB.

| File | Rows | Produces in `paper/tables/stats.tex` |
|---|---|---|
| `mutant_data.csv` | 502 | `\nRaw` — raw database entries before cleaning (semicolon-separated) |
| `cleaned_mutations.csv` | 362 | `\nCleaned`, `\nUniqPos`, `\nNaSelf`, `\nElectrophys` |
| `conflicting_annotations.csv` | 76 | `\nConflicting` — records sharing a mutation identity with a contradictory label |
| `mutant_data_annotated.csv` | 502 (322 flagged `Used in paper`) | clinical annotation counts (`\nClinical`, `\nLiddle`, `\nCF`, …) |

The relationship between them:

```
mutant_data.csv            502 raw entries
  └ cleaned_mutations.csv   362 after single-substitution / valid-residue filtering
      └ 76 conflicting records collapse to 10 identities
          └ 2026-07-14_VEP_Revised_Data_KL.csv   296 variants used in the paper
```

`cleaned_mutations.csv` and `conflicting_annotations.csv` are regenerable from
`mutant_data.csv` with `python scripts/data/analyze_duplicates.py`.
`mutant_data_annotated.csv` is a hand-annotated derivative and is not regenerable;
it carries the clinical labels of the earlier review round.

Note: the assay counts (`\nNaSelf`, `\nElectrophys`) and the unique-position count
(`\nUniqPos`) are counted on the 362-entry cleaned set, not on the final 296.
`scripts/paper/generate_v3_stats_tables.py` re-derives the assay counts on the
final set — see the note in that function.
