"""Replace manually-written acronym expansions and bare acronyms with \\gls{} calls.

Run once after adding the glossaries package to paper.tex:
    python scripts/apply_glossaries.py

Safe to re-run (idempotent for already-converted occurrences).
"""

import re
import sys

INPUT = "paper/paper.tex"
OUTPUT = "paper/paper.tex"

# Lines whose content we skip entirely (definition/config lines)
SKIP_RE = re.compile(
    r"\\newacronym|\\abbreviations|\\newcommand|\\title\[|\\title{|"
    r"\\gls[pl]*\{|%"  # already converted, or commented-out lines
)

# ---------------------------------------------------------------------------
# Phase 1 — "long form (ACRONYM)" patterns → \gls{key}
# Ordered most-specific first; capital-initial variants use \Gls / \Glspl
# ---------------------------------------------------------------------------
LONGFORM_SUBS = [
    # ENaC
    (r"Epithelial sodium channels \(ENaCs\)", r"\\Glspl{enac}"),
    (r"epithelial sodium channels \(ENaCs\)", r"\\glspl{enac}"),
    (r"Epithelial sodium channel \(ENaC\)", r"\\Gls{enac}"),
    (r"epithelial sodium channel \(ENaC\)", r"\\gls{enac}"),
    # VEP
    (r"[Vv]ariant effect predictors \(VEPs\)", r"\\glspl{vep}"),
    (r"[Vv]ariant effect prediction \(VEP\)", r"\\gls{vep}"),
    # RSA
    (r"[Rr]elative solvent accessibility \(RSA\)", r"\\gls{rsa}"),
    # MSA
    (r"[Mm]ultiple sequence alignment \(MSA\)", r"\\gls{msa}"),
    # SHAP
    (r"SHapley Additive exPlanations \(SHAP\)", r"\\gls{shap}"),
    # CV
    (r"[Cc]ross-validation \(CV\)", r"\\gls{cv}"),
    # ML
    (r"[Mm]achine learning \(ML\)", r"\\gls{ml}"),
    # DMS
    (r"[Dd]eep mutational scanning \(DMS\)", r"\\gls{dms}"),
    # SIFT
    (r"sorting intolerant from tolerant \(SIFT\)", r"\\gls{sift}"),
    # SEM
    (r"[Ss]tandard error of the mean \(SEM\)", r"\\gls{sem}"),
]

# ---------------------------------------------------------------------------
# Phase 2 — bare acronym → \gls{key}  (applied only to non-skipped lines
#            that were not already handled in phase 1)
# Plural forms first so they don't become Gls{...}s
# ---------------------------------------------------------------------------
BARE_SUBS = [
    # ENaC — plural then singular
    (r"\bENaCs\b", r"\\glspl{enac}"),
    (r"\bENaC\b",  r"\\gls{enac}"),
    # VEP — plural then singular
    (r"\bVEPs\b",  r"\\glspl{vep}"),
    (r"\bVEP\b",   r"\\gls{vep}"),
    # others
    (r"\bRSA\b",   r"\\gls{rsa}"),
    (r"\bMSA\b",   r"\\gls{msa}"),
    (r"\bSHAP\b",  r"\\gls{shap}"),
    (r"\bCV\b",    r"\\gls{cv}"),
    (r"\bML\b",    r"\\gls{ml}"),
    (r"\bDMS\b",   r"\\gls{dms}"),
    (r"\bSIFT\b",  r"\\gls{sift}"),
    (r"\bSEM\b",   r"\\gls{sem}"),
]

# ---------------------------------------------------------------------------
# Additional manual tweaks: Sentence-initial bare acronyms that should be
# \Gls (capital first letter) — these are already rare; glossaries handles
# them correctly through \gls since the short form is all-caps anyway.
# \Gls{enac} == \gls{enac} when the short form is upper-case, so no
# special treatment needed beyond the longform phase above.
# ---------------------------------------------------------------------------


def process(text: str) -> str:
    lines = text.split("\n")
    out = []
    for line in lines:
        if SKIP_RE.search(line):
            out.append(line)
            continue

        # Phase 1: long-form patterns
        for pattern, replacement in LONGFORM_SUBS:
            line = re.sub(pattern, replacement, line)

        # Phase 2: bare acronyms (only on lines not already fully converted)
        for pattern, replacement in BARE_SUBS:
            line = re.sub(pattern, replacement, line)

        out.append(line)
    return "\n".join(out)


if __name__ == "__main__":
    with open(INPUT, "r", encoding="utf-8") as fh:
        original = fh.read()

    transformed = process(original)

    # Sanity check: count remaining bare acronyms (should be zero or near-zero)
    checks = {"ENaC": 0, "VEP": 0, "RSA": 0, "MSA": 0, "SHAP": 0}
    for line in transformed.split("\n"):
        if SKIP_RE.search(line):
            continue
        for acr in checks:
            if re.search(rf"\b{acr}\b", line):
                checks[acr] += 1

    print("Remaining bare acronyms in non-skip lines:")
    for acr, n in checks.items():
        status = "✓" if n == 0 else f"⚠ {n} remaining"
        print(f"  {acr}: {status}")

    with open(OUTPUT, "w", encoding="utf-8") as fh:
        fh.write(transformed)
    print(f"\nWrote {OUTPUT}")
