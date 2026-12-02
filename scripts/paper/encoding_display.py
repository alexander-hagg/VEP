"""Canonical human-readable display names for the five VEP encodings.

Internal encoding keys (used in filenames, result directories, LaTeX labels,
and data frames) must never be renamed.  Only the display strings emitted into
tables, figures, captions, and prose should use this mapping.
"""

ENCODING_DISPLAY = {
    "ordinal": "Ordinal",
    "onehot": "Onehot",
    "fullseq": "FullSeq",
    "combined": "Features",
    "combined_no_physchem": "NoPhysChem",
}

# Convenience alias used by some generators.
ENCODING_LABELS = ENCODING_DISPLAY
