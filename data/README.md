# Data

Everything needed to reproduce the experiments and the paper's dataset section.
Nothing else is shipped: superseded dataset revisions, structure-file copies and
scratch exports were removed on the `publication` branch (they remain in the git
history).

## The analysis dataset

`2026-07-14_VEP_Revised_Data_KL.csv` — 306 curated rows, comma-separated.

This is the only file the models are trained on. One row per literature report of a
single amino-acid substitution, manually curated and cross-checked (`KL` = Karen
Lizet Luján López). Columns include species, subunit, position, wild-type and variant
residue, effect class, assay, pathology, PMID and two review flags:

| Column | Meaning |
|---|---|
| `Used in paper` | earlier review flag (superseded by the revision flag below) |
| `Use (based on revision 14.07.2026)` | `Y`/`N`; the analysis set is the 296 rows marked `Y` |

`vep.data.loader.load_mutation_data(source="curated")` drops the 10 `N` rows by
default (`use_flag_filter=True`) and returns the 296-variant set:

| | human | mouse | total |
|---|---|---|---|
| loss-of-function | 15 | 30 | 45 |
| no-net-effect | 26 | 112 | 138 |
| gain-of-function | 30 | 83 | 113 |
| **total** | **71** | **225** | **296** |

These are exactly the numbers in `paper/tables/class_distribution.tex` and the
dataset macros in `paper/tables/stats.tex`. `python scripts/verify_data.py`
re-checks them against the CSV and against the feature matrices.

## Files

| Path | Used by |
|---|---|
| `2026-07-14_VEP_Revised_Data_KL.csv` | all training/evaluation runs |
| `wildtype_sequences.json` | wildtype sequences for the sequence encodings and for the position→structure alignment (human, mouse and rat; rat is unused) |
| `used_features.csv` | inventory of the 50 engineered features and their ablation group (physicochemical 33 / structural 8 / sequential-evolutionary 9) |
| `processed/wildtype_msa.fasta` | MSA column map used for position alignment |
| `raw/wildtype_fastas/*.fasta` | UniProt sequences for the six human/mouse subunits (`load_uniprot_sequences`) |
| `raw/structure_files/{6BQN,6WTH,6WTH_6BQN}.cif` | structural features (parsed with BioPython `MMCIFParser`) |
| `raw/structure_files/{6BQN,6WTH,6WTH_6BQN}.dssp` | secondary structure (DSSP) |
| `raw/structure_files/{6BQN,6WTH,6WTH_6BQN}.pdb` | structure rendering/QC scripts and the canonical depositions |
| `provenance/*` | the paper's dataset-composition numbers only — see `provenance/README.md` |

The three structure templates are the PDB depositions 6BQN (3.90 Å) and 6WTH
(3.06 Å), plus a hybrid that keeps the 6BQN backbone and fills 6WTH loops.
The `.cif`/`.pdb` files in this repository are the atom-record subsets that were
used for the July 2026 runs; the untouched depositions are in the git history
under `data/raw/structure_files/archive*/`.

## Regenerating derived files

The duplicate audit and the conflict-free variant set are *not* shipped; they are
derived from `provenance/mutant_data.csv`:

```bash
python scripts/data/analyze_duplicates.py   # writes processed/duplicate_audit.csv,
                                            # provenance/conflicting_annotations.csv,
                                            # processed/cleaned_mutations_noconflict.csv
```
