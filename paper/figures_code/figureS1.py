"""figureS1.py - Supplementary Figure (merged former Figs S1 and S2): share of questions flagged as
contaminated by LogProber (Safe Score < 0.35; algo 'Revised') and CDD.

Data (--data), one row per run and method (algo in CDD, Revised):
  figS1_learning_rate.csv  Qwen2.5-32B, split A seen 100 times (cond qa) or never (std), lr 5e-6/5e-5/5e-4,
                           3 benchmarks x 3 seeds. contaminated = split A of the QA runs (NaN for STD);
                           clean = split B of the QA runs, mean of both splits for the STD runs.
  figS2_copies.csv         lr 5e-5, 4 models x 3 benchmarks x 3 seeds; copies of split A = 0 (STD), 1, 10, 25, 100.
                           contaminated = split A, clean = split B.
Aggregation (as plot_sweep in logscores.ipynb): mean over seeds (and, in panel a, over the runs that
contribute to a column) within each group - benchmark (a) or model x benchmark pair (b) - then mean and SEM
over the groups. Small dots: the group values; large markers: their mean; error bars: SEM over groups.

Usage: python figureS1.py --data data --out out/FigureS1_V1 --font-dir fonts
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs
import colours as C

METHODS = [("LogProber", "LogProber", "D", 3.6), ("CDD", "CDD", "o", 3.6)]
SERIES = [("contaminated", "-", True), ("clean", (0, (3, 1.8)), False)]


def group_values(data, x, group, algo, col, xs):
    g = data[data.algo == algo].groupby([x] + group)[col].mean()      # seeds (and runs) averaged
    per = {v: g.xs(v, level=x).dropna().values for v in xs}
    return per


def panel(ax, data, x, xs, group, offsets):
    rng = np.random.default_rng(1)
    pos = np.arange(len(xs))
    for m, (algo, name, mk, ms) in enumerate(METHODS):
        col_m = C.METHOD[algo]
        for s, (col, ls, filled) in enumerate(SERIES):
            per = group_values(data, x, group, algo, col, xs)
            dx = offsets[m * 2 + s]
            means, sems = [], []
            for p, v in zip(pos, xs):
                vals = per[v]
                jit = rng.uniform(-0.025, 0.025, len(vals))
                ax.scatter(p + dx + jit, vals, s=3.5, color=fs.tint(col_m, 0.45 if filled else 0.3),
                           lw=0, zorder=1.6)
                means.append(vals.mean()); sems.append(vals.std(ddof=1) / np.sqrt(len(vals)))
            means, sems = np.array(means), np.array(sems)
            ax.errorbar(pos + dx, means, yerr=sems, color=col_m, ls=ls, lw=1.0, marker=mk, ms=ms,
                        mfc=col_m if filled else "white", mec=col_m, mew=0.8, elinewidth=0.6, capsize=1.2,
                        capthick=0.6, zorder=3 + m)
            print(f"  {name:9s} {col:12s} n groups = {[len(per[v]) for v in xs]}  "
                  f"mean = {np.round(means, 3).tolist()}  SEM = {np.round(sems, 3).tolist()}")
    fs.open_axes(ax, xlim=(-0.45, len(xs) - 0.55), ylim=(-0.04, 1.04), xticks=pos,
                 yticks=[0, 0.25, 0.5, 0.75, 1], fmt_x=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out/FigureS1_V1")
    ap.add_argument("--font-dir", default="fonts")
    ap.add_argument("--profile", default="classic")
    a = ap.parse_args()
    fs.setup(a.font_dir, profile=a.profile)

    lr = pd.read_csv(f"{a.data}/figS1_learning_rate.csv")
    cp = pd.read_csv(f"{a.data}/figS2_copies.csv")
    lr["algo"] = lr["algo"].replace({"Revised": "LogProber"})
    cp["algo"] = cp["algo"].replace({"Revised": "LogProber"})

    fig = plt.figure(figsize=fs.size(180, 66))
    axA = fs.mm_axes(fig, 17, 13, 56, 38)
    axB = fs.mm_axes(fig, 92, 13, 84, 38)
    off = [-0.12, -0.04, 0.04, 0.12]          # LogProber split A, LogProber clean, CDD split A, CDD clean

    print("a  learning rate (groups = benchmarks)")
    lrs = [5e-6, 5e-5, 5e-4]
    panel(axA, lr, "lr", lrs, ["benchmark"], off)
    axA.set_xticklabels([r"$5\times10^{-6}$", r"$5\times10^{-5}$", r"$5\times10^{-4}$"])
    axA.set_xlabel("Learning rate")
    axA.set_ylabel("Share of questions flagged\nas contaminated")

    print("b  copies of split A (groups = model x benchmark pairs)")
    ks = [0, 1, 10, 25, 100]
    panel(axB, cp, "copies", ks, ["model", "benchmark"], off)
    axB.set_xticklabels(["0\n(STD)", "1", "10", "25", "100"])
    axB.set_xlabel("Repetitions of split A in the fine-tuning set")

    fs.title(axA, "Qwen2.5-32B-Instruct, split A seen 100 times", offset_mm=4)
    fs.title(axB, r"Four models, learning rate $5\times10^{-5}$", offset_mm=4)
    fs.letter(axA, "a", dx_mm=-15, dy_mm=4)
    fs.letter(axB, "b", dx_mm=-9, dy_mm=4)

    # shared key, one row above the panels
    h = [Line2D([], [], color=C.METHOD["LogProber"], marker="D", ms=3.4, lw=1.0, label="LogProber"),
         Line2D([], [], color=C.METHOD["CDD"], marker="o", ms=3.4, lw=1.0, label="CDD"),
         Line2D([], [], color=fs.INK2, marker="s", ms=3, mfc=fs.INK2, lw=1.0,
                label="Split A (contaminated when seen in fine-tuning)"),
         Line2D([], [], color=fs.INK2, marker="s", ms=3, mfc="white", lw=1.0, ls=(0, (3, 1.8)),
                label="Clean questions (never seen in fine-tuning)")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=2.4,
               columnspacing=1.6, handletextpad=0.5, borderaxespad=0.4)
    fs.save(fig, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
