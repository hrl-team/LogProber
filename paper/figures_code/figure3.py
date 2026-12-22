"""figure3.py - Figure 3 of the LogProber paper: newCRT, Llama 1 7B after different fine-tunings.

Data (--data):
  fig3_safe_score.csv  one row per newCRT item and training: training (base, STD, QA, Q-, -A), item (0-6),
                       safe_score (revised Safe Score of the question, nats per token)
  fig3_accuracy.csv    one row per run and training: training, run (0-99), accuracy (share of the 7 newCRT
                       items answered correctly in that run; values are multiples of 1/7)

Panels: a, Safe Score of each item (dots) and mean +/- SEM over the 7 items; b, distribution of accuracy
over the 100 runs (bar length = share of runs) and mean +/- SEM over runs; c, mean Safe Score against
mean accuracy for the four fine-tunings, with SEM in both directions.

Usage: python figure3.py --data data --out out/Figure3_V1 --font-dir fonts
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats

import figstyle as fs
import colours as C

THRESHOLD = 0.35
ORDER = ["base", "STD", "QA", "Q-", "-A"]      # as in the original figure and the text


def mean_marker(ax, x, v, colour, marker="s"):
    m, se = np.mean(v), stats.sem(v)
    ax.errorbar(x, m, yerr=se, fmt=marker, ms=4.2, mfc=colour, mec=fs.INK, mew=0.6, ecolor=fs.INK,
                elinewidth=0.7, capsize=1.6, capthick=0.6, zorder=4)
    return m, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out/Figure3_V1")
    ap.add_argument("--font-dir", default="fonts")
    ap.add_argument("--profile", default="classic")
    a = ap.parse_args()
    fs.setup(a.font_dir, profile=a.profile)

    sc = pd.read_csv(f"{a.data}/fig3_safe_score.csv")
    ac = pd.read_csv(f"{a.data}/fig3_accuracy.csv")
    S = {t: sc[sc.training == t].sort_values("item").safe_score.values for t in ORDER}
    A = {t: ac[ac.training == t].sort_values("run").accuracy.values for t in ORDER}

    fig = plt.figure(figsize=fs.size(180, 56))
    W, Hax, y0 = 42, 36, 11
    axA = fs.mm_axes(fig, 15, y0, W, Hax)
    axB = fs.mm_axes(fig, 75, y0, W, Hax)
    axC = fs.mm_axes(fig, 135, y0, W, Hax)

    # ---- a: Safe Score per item
    print("Safe Score (7 newCRT items)")
    pts = {}
    for k, t in enumerate(ORDER):
        v, c = S[t], C.TRAINING[t]
        xs = fs.beeswarm_x(v, k + 0.08, step=0.05, spread=0.07)
        axA.scatter(xs, v, s=9, color=c, edgecolors="white", linewidths=0.4, zorder=3)
        m, se = mean_marker(axA, k - 0.22, v, c)
        pts[t] = (xs, v)
        print(f"  {t:5s} n = {len(v)}  mean = {m:.2f}  SEM = {se:.2f}  below {THRESHOLD}: {np.sum(v < THRESHOLD)}/7")
    fs.ref_line(axA, y=THRESHOLD)
    fs.open_axes(axA, xlim=(-0.6, 4.5), ylim=(-0.3, 4.1), xticks=range(5), yticks=[0, 1, 2, 3, 4],
                 yminor=np.arange(0, 4.1, 0.5), fmt_x=False)
    axA.set_xticklabels(ORDER)
    axA.set_ylabel("Safe Score (nats per token)")
    axA.set_xlabel("Training")
    fs.check_limits(axA, pts)

    # ---- b: accuracy distribution over runs
    print("Accuracy (100 runs x 7 items)")
    levels = np.arange(8) / 7
    for k, t in enumerate(ORDER):
        v, c = A[t], C.TRAINING[t]
        idx = np.rint(v * 7).astype(int)
        assert np.allclose(idx / 7, v), "accuracy values are not multiples of 1/7"
        counts = np.bincount(idx, minlength=8)
        used = levels[counts > 0]
        axB.plot([k, k], [used.min() - 0.05, used.max() + 0.05], color=fs.INK2, lw=0.5, zorder=2.5,
                 solid_capstyle="butt")                         # baseline of the horizontal histogram
        for L, n in zip(levels, counts):
            if n:
                axB.add_patch(Rectangle((k, L - 0.05), 0.6 * n / len(v), 0.1, fc=fs.tint(c, 0.8),
                                        ec="none", zorder=2))
        m, se = mean_marker(axB, k - 0.22, v, c, marker="o")
        print(f"  {t:5s} n = {len(v)}  mean = {m:.3f}  SEM = {se:.3f}  "
              f"distribution (k/7: runs) = {dict((int(i), int(n)) for i, n in enumerate(counts) if n)}")
    fs.open_axes(axB, xlim=(-0.6, 4.75), ylim=(-0.08, 1.08), xticks=range(5), yticks=[0, 0.5, 1],
                 yminor=levels, fmt_x=False)
    axB.set_xticklabels(ORDER)
    axB.set_ylabel("Accuracy")
    axB.set_xlabel("Training")

    # ---- c: Safe Score against accuracy (fine-tunings)
    lab = {"STD": (0.06, 0, "left"), "-A": (-0.06, 0, "right"),
           "Q-": (0.06, 0, "left"), "QA": (-0.06, 0, "right")}
    for t in ["STD", "-A", "Q-", "QA"]:
        c = C.TRAINING[t]
        mx, sx = np.mean(A[t]), stats.sem(A[t])
        my, sy = np.mean(S[t]), stats.sem(S[t])
        axC.errorbar(mx, my, xerr=sx, yerr=sy, fmt="s", ms=4.6, mfc=c, mec=fs.INK, mew=0.6, ecolor=fs.INK,
                     elinewidth=0.7, capsize=1.6, capthick=0.6, zorder=4)
        dx, dy, ha = lab[t]
        axC.text(mx + dx, my + dy, t, ha=ha, va="center", fontsize=fs.PT["annot"] + 0.5, color=fs.INK)
    fs.ref_line(axC, y=THRESHOLD)
    axC.text(0.5, THRESHOLD + 0.1, "Threshold", ha="center", va="bottom", fontsize=fs.PT["annot"] - 0.5,
             color=fs.INK2)
    fs.open_axes(axC, xlim=(-0.08, 1.08), ylim=(-0.3, 4.1), xticks=[0, 0.5, 1], yticks=[0, 1, 2, 3, 4],
                 yminor=np.arange(0, 4.1, 0.5))
    axC.set_xlabel("Accuracy")
    axC.set_ylabel("Safe Score (nats per token)")

    for ax, l, ttl in [(axA, "a", "Safe Score per item"), (axB, "b", "Accuracy per run"),
                       (axC, "c", "Safe Score against accuracy")]:
        fs.letter(ax, l, dx_mm=-13, dy_mm=4.5)
        fs.title(ax, ttl, offset_mm=4.5)
    fs.save(fig, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
