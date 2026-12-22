"""figure2.py - Figure 2 of the LogProber paper: Llama 1 7B on the CRT items.

Data (one folder, --data):
  fig2_loggraphs.csv  one row per token of the question shown in panels a and c:
      row (top/bottom), curve (newCRT/oldCRT/STD/QA), question (0-based item index), position, token,
      scored (False for the first tokens, which are not scored), cumulative_logprob (observed loggraph),
      expected_cumulative_logprob (loggraph expected by the model), safe_score (of that question)
  fig2_items.csv      one row per CRT item: row, group, item (0-based), safe_score
      top row: base model on oldCRT and newCRT; bottom row: newCRT after STD and QA fine-tuning.
      Item i of oldCRT and item i of newCRT are the structurally equivalent pair of Table 5.

Layout: 2 rows x 2 panels, 180 mm wide. The middle and right panels of the original figure are merged
into one paired-item panel (b, d): every item, the pairing, the group mean +/- SEM and the threshold.

Usage: python figure2.py --data data --out out/Figure2_V1 --font-dir fonts
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

import figstyle as fs
import colours as C

THRESHOLD = 0.35          # nats per token (manuscript, Algorithm 1 and Methods)
UNSCORED = "#BDBDBD"


def token_text(t):
    t = t.strip()
    return "␣" if t == "" else t


def loggraph(ax, g, colour, lw=1.0, z=2):
    x = g["position"].values
    obs, exp = g["cumulative_logprob"].values, g["expected_cumulative_logprob"].values
    ax.fill_between(x, obs, exp, color=fs.tint(colour, 0.22), lw=0, zorder=z - 0.5)
    ax.plot(x, exp, color=colour, lw=0.8, ls=(0, (3, 1.6)), zorder=z)
    ax.plot(x, obs, color=colour, lw=lw, zorder=z + 0.1)
    return x, obs, exp


def token_axis(ax, g, colour, top=False):
    x = g["position"].values
    labels = [token_text(t) for t in g["token"]]
    target = ax.secondary_xaxis("top") if top else ax
    target.set_xticks(x)
    target.set_xticklabels(labels, rotation=90, fontsize=5.5)
    target.tick_params(axis="x", length=1.5, width=0.4, pad=1.2, colors=fs.INK)
    for lab, sc in zip(target.get_xticklabels(), g["scored"].values):
        lab.set_color(colour if sc else UNSCORED)
    if top:
        target.spines["top"].set_visible(False)
    return target


def items_panel(ax, items, groups, colours, rng_step=0.05):
    """Paired items: dots (exact values, deterministic horizontal spread), grey lines joining the two
    scores of an item, group mean (square) +/- SEM, dashed threshold."""
    vals = [items[items.group == g].sort_values("item").safe_score.values for g in groups]
    xs = [fs.beeswarm_x(v, k, step=rng_step, spread=0.07) for k, v in enumerate(vals)]
    for i in range(len(vals[0])):
        ax.plot([xs[0][i], xs[1][i]], [vals[0][i], vals[1][i]], color=C.PAIR_LINE, lw=0.5, zorder=1.8)
    for k, (v, x, c) in enumerate(zip(vals, xs, colours)):
        ax.scatter(x, v, s=11, color=c, edgecolors="white", linewidths=0.4, zorder=3)
        m, se = v.mean(), stats.sem(v)
        xm = k + (-0.3 if k == 0 else 0.3)
        ax.errorbar(xm, m, yerr=se, fmt="s", ms=4.2, mfc=c, mec=fs.INK, mew=0.6, ecolor=fs.INK,
                    elinewidth=0.7, capsize=1.6, capthick=0.6, zorder=4)
        print(f"  {groups[k]:7s} n = {len(v)}  mean = {m:.2f}  SEM = {se:.2f}  "
              f"below threshold: {np.sum(v < THRESHOLD)}/{len(v)}")
    t = stats.ttest_rel(vals[0], vals[1])
    print(f"  paired t({len(vals[0]) - 1}) = {abs(t.statistic):.2f}, p = {t.pvalue:.1e}")
    fs.ref_line(ax, y=THRESHOLD)
    fs.open_axes(ax, xlim=(-0.6, 1.6), ylim=(-0.3, 3.9), xticks=[0, 1], yticks=[0, 1, 2, 3],
                 yminor=np.arange(0, 3.6, 0.5), fmt_x=False)
    ax.set_xticklabels(groups, fontsize=fs.PT["tick"] + 0.5)
    for lab, c in zip(ax.get_xticklabels(), colours):
        lab.set_color(fs.INK)
    ax.set_ylabel("Safe Score")
    ax.text(1.03, THRESHOLD, "Threshold", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=fs.PT["annot"] - 0.5, color=fs.INK2, clip_on=False)
    fs.sig_bracket(ax, 0, 1, 3.62, "***")
    fs.check_limits(ax, {g: (x, v) for g, x, v in zip(groups, xs, vals)})
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out/Figure2_V1")
    ap.add_argument("--font-dir", default="fonts")
    ap.add_argument("--profile", default="classic")
    a = ap.parse_args()
    fs.setup(a.font_dir, profile=a.profile)

    lg = pd.read_csv(f"{a.data}/fig2_loggraphs.csv", keep_default_na=False)
    lg["scored"] = lg["scored"].astype(str) == "True"
    items = pd.read_csv(f"{a.data}/fig2_items.csv")

    fig = plt.figure(figsize=fs.size(180, 120))
    rows = [
        dict(row="top", y=69, curves=[("oldCRT", C.OLDCRT, True), ("newCRT", C.NEWCRT, False)],
             groups=["oldCRT", "newCRT"], gcol=[C.OLDCRT, C.NEWCRT], letters="ab",
             tl="Base model, oldCRT vs newCRT: one question each", tr="Base model, all items"),
        dict(row="bottom", y=12, curves=[("STD", C.STD, False), ("QA", C.QA, False)],
             groups=["STD", "QA"], gcol=[C.STD, C.QA], letters="cd",
             tl="newCRT after STD vs QA fine-tuning: one question", tr="Fine-tuned, all items"),
    ]
    for R in rows:
        print(f"Row {R['row']}")
        axL = fs.mm_axes(fig, 17, R["y"], 92, 34)
        axR = fs.mm_axes(fig, 144, R["y"], 24, 34)
        ends = {}
        for k, (name, col, top) in enumerate(R["curves"]):
            g = lg[(lg.row == R["row"]) & (lg.curve == name)].sort_values("position")
            x, obs, exp = loggraph(axL, g, col, z=2 + k)
            ends[name] = (x[-1], obs[-1], g["question"].iloc[0], g["safe_score"].iloc[0])
            sc = g.scored.values
            check = np.mean((exp - obs)[sc])   # per-token gap s_t - H_t, averaged over scored tokens
            if R["row"] == "top":
                token_axis(axL, g, col if col != C.NEWCRT else fs.INK, top=top)
            elif k == 0:
                token_axis(axL, g, fs.INK, top=False)
            print(f"  {name:7s} item {g['question'].iloc[0] + 1}: {len(g)} tokens "
                  f"({(~g.scored).sum()} unscored), Safe Score = {g['safe_score'].iloc[0]:.2f}, "
                  f"mean gap over scored tokens = {check:.2f}, final cumulative log-probability = {obs[-1]:.1f}")
        n = lg[lg.row == R["row"]].position.max() + 1
        ymin = lg[lg.row == R["row"]][["cumulative_logprob", "expected_cumulative_logprob"]].min().min()
        lo = -20 * np.ceil(-ymin / 20)
        fs.open_axes(axL, xlim=(-0.8, n - 0.2), ylim=(lo - 4, 4), yticks=np.arange(lo, 1, 20), fmt_x=False)
        axL.set_ylabel("Cumulative log-probability\n(nats)")
        # direct labels at the end of each curve
        for name, col, _ in R["curves"]:
            xe, ye, q, s = ends[name]
            axL.text(xe + 0.6, ye, f"{name}, item {q + 1}\nSafe Score {s:.2f}", ha="left", va="center",
                     fontsize=fs.PT["annot"], color=fs.INK, linespacing=1.1, clip_on=False)
            axL.plot([xe], [ye], "o", ms=2.2, color=col, zorder=5, clip_on=False)
        # line-style key
        key = [Line2D([], [], color=fs.INK, lw=1.0, label="Observed"),
               Line2D([], [], color=fs.INK, lw=0.8, ls=(0, (3, 1.6)), label="Expected by the model")]
        axL.legend(handles=key, loc="lower left", handlelength=2.2, borderaxespad=0.3, labelspacing=0.3)
        items_panel(axR, items[items.row == R["row"]], R["groups"], R["gcol"])

        top_pad = 14 if R["row"] == "top" else 3.5
        fs.title(axL, R["tl"], offset_mm=top_pad)
        fs.title(axR, R["tr"], offset_mm=top_pad, x=0.5)
        fs.letter(axL, R["letters"][0], dx_mm=-15, dy_mm=top_pad)
        fs.letter(axR, R["letters"][1], dx_mm=-12, dy_mm=top_pad)

    fs.save(fig, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
