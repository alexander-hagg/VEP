# Open comments removed from the manuscript on the `publication` branch

While preparing the repository for publication, five `\todo{}`/`\todo[inline]{}` notes were
removed from `paper/paper.tex` because `todonotes` renders them into the compiled PDF.
Their content is recorded here so nothing is lost. Decide per item whether to fold the
text into the manuscript, and delete the corresponding entry.

The KL items were applied as requested, so they only need a sanity check; the two MA
items are proposals that were **not** applied.

## Applied (KL)

1. **Clinical-annotation sentence — deleted as requested.**
   Removed: *"Of the 296 variants, 49 carry a curated clinical annotation: Liddle Syndrome
   (n = 13), cystic fibrosis-like phenotype (n = 10), hypertensive disorder (n = 7),
   type 1 pseudohypoaldosteronism (n = 4) and related conditions."*
   Reason given: the classification is not consistent and the sentence does not add.
   Note: those counts came from `data/provenance/mutant_data_annotated.csv` (322-variant
   set). On the final 296-variant set the same labels give Liddle 15, CF-like 11,
   hypertension 8, PHA1 1 — a further reason not to quote them.

2. **Curation sentence — rewritten as proposed.**
   *"…at an unambiguously specified sequence position and with a valid standard amino acid
   code for both wild-type and variant residues, yielding 362 entries."*
   → *"…at an unambiguously specified sequence position, yielding 362 entries."*

3. **Assay sentence — kept, note removed.** KL called it "a bit tricky" but supplied no
   replacement, so the sentence stays. Its counts are now derived from the 296-variant
   set (see the note in `scripts/paper/generate_v3_stats_tables.py`), so the shares sum
   to 100%.

## Not applied (MA) — needs a decision

4. **Structural coverage discussion (Fig. `structure_variant_coverage`).**
   MA: *"Add here: However, it is worth noting that in the case of Liddle syndrome (GoF),
   the prominent mutations are frameshifts or deletions in the intracellular C-termini,
   which are not resolved in any of the available structures. Since our dataset only
   included missense variants, the GoF class benefits from this 6BQN template."*

5. **Template comparison (same section).**
   MA: *"expected since structure is only extracell domain"* — an aside attached to the
   sentence reporting the +0.122 (hybrid) vs +0.059 (6BQN) vs −0.060 (6WTH) ΔF₁ for the
   NnE class.

## Also to resolve

- `paper.tex` Data and Code Availability cites `https://doi.org/10.5281/zenodo.BLABLABLA`
  while Methods cites `https://doi.org/10.5281/zenodo.14834916`. One of the two must go;
  the deposit for the 296-variant set needs its own DOI.
- **Dataset numbers were counted on the pre-curation set.** `nUniqPos`, `nNaSelf`,
  `nElectrophys` and `pctElectrophys` were read from `cleaned_mutations.csv` (362 rows)
  and the paper quoted them as properties of the 296-variant analysis set. Corrected in
  `generate_v3_stats_tables.py` and in the regenerated `tables/stats.tex`:

  | macro | was | now |
  |---|---|---|
  | `nUniqPos` | 251 | 230 |
  | `nNaSelf` | 185 | 184 |
  | `nElectrophys` | 167 | 112 |
  | `pctElectrophys` | 56.4 % | 37.8 % |
  | `nClinical` | 49 | 35 (macro unused in the text) |

  The gap in the last row is large enough to change a claim: the assay paragraph used to
  account for 62.5 % + 56.4 % = 119 % of the dataset. It now reads 62.2 % + 37.8 %.
  Please check the wording around it once more.
- **`per_class_delta_bar_6BQN_combined_no_physchem` has a different axis range than the
  script now produces.** The committed PDF starts the y-axis at 0; the current script
  hardcodes `ylim(-0.15, 0.3)`, so the regenerated figure is taller and its lowest error
  bar sits against the zero line instead of being clipped by it. The plotted values are
  unchanged.
- **`tables/wilcoxon.tex`** defines the label `tab:wilcoxon_sig` that the text references
  (four times). Consistent — the file name is just the only one that does not match its
  label.
- **Tables and figures do not regenerate byte-identically.** Values reproduce; captions,
  significance marks and some axis limits were tuned by hand after generation. See the
  caveat in `README.md`, step 2.
- The compiled paper still links `paper/figures/*.pdf` that were produced with the
  earlier script revision, so `make assets` followed by a rebuild will visibly change the
  manuscript. Decide once whether to adopt the regenerated styling.
