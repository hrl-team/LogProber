"""colours.py - colour table of the LogProber paper. Every figure script imports this file;
no figure script contains a hex code of its own.

Validated 2026-12-15 with dataviz/scripts/validate_palette.js, light surface #FFFFFF:
  TRAINING (STD, -A, Q-, QA), --pairs all: lightness PASS, chroma PASS, CVD PASS (worst Q-/STD
    protan dE 8.3; tritan 20.4), normal-vision PASS (dE 20.3), contrast PASS (all >= 3:1).
    Secondary cues: position on the x-axis and direct labels.
  METHOD (LogProber, CDD) - the authors' existing colours, kept: all checks PASS (CVD dE 24.2).

Semantics
  Training conditions (Figs 2-3) form a 2 x 2 design: was the QUESTION trained (hue: blue = no,
  magenta = yes) x was the ANSWER trained (lightness: light = no, dark = yes).
    STD = neither, -A = answer only, Q- = question only, QA = both.
  The base model (no fine-tuning) is neutral grey. The oldCRT items, presumed present (question and
  answer) in the pre-training corpus, take the QA colour; the newCRT items scored by the base model
  are the 'base' data of Fig. 3 and take its grey.
  Detection methods (Supplementary Figure): LogProber purple, CDD orange (as in the authors' figures).
  Red/green, used in the original Fig. 2, is retired (editorial requirement 4).
"""
# 1. Training conditions (2 x 2: question trained x answer trained) and the base model
STD = "#3D9BD0"     # question no,  answer no   (light blue)
A_ONLY = "#1F5A8C"  # question no,  answer yes  (dark blue)   "-A"
Q_ONLY = "#E86A9E"  # question yes, answer no   (light magenta) "Q-"
QA = "#A0245A"      # question yes, answer yes  (dark magenta)
BASE = "#8C8C8C"    # no fine-tuning (neutral)

TRAINING = {"base": BASE, "STD": STD, "QA": QA, "Q-": Q_ONLY, "-A": A_ONLY}

# 2. CRT item sets (Fig. 2, top row: base model)
OLDCRT = QA         # presumed seen in pre-training (question and answer)
NEWCRT = BASE       # never seen; identical to the 'base' condition of Fig. 3

# 3. Detection methods (Supplementary Figure)
METHOD = {"LogProber": "#6A4C93", "Revised": "#6A4C93", "CDD": "#E36414"}

# 4. Neutrals
PAIR_LINE = "#C8C8C8"   # lines joining the two scores of one item
