"""figure1.py - Schematic illustration of the LogProber algorithm (Figure 1).

Generates a publication-ready schematic of the updated Safe Score (comparing the
observed cumulative log-probability curve against the model's expected cumulative
log-probability curve, i.e., minus cumulative entropy) without using empirical data.

Usage:
    python3 figure1.py --out ../V1/Figure1_V1 --font-dir fonts
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

import figstyle as fs
import colours as C


# Pastel token-highlight palette (inspired by tokenizer visualizers)
TOKEN_PALETTE = [
    "#D4C7F0",  # lavender
    "#C2E8CE",  # mint
    "#F7DFB9",  # peach
    "#F3C3C9",  # rose
    "#BDE4F5",  # sky
]


def draw_rounded_box(ax, x, y, w, h, facecolor="#F3F3F3", edgecolor="#A8A8A8",
                     lw=0.8, radius=3.5, zorder=1):
    """Draw a rounded rectangle in mm-based canvas coordinates."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_token_strip(ax, tokens, cx, cy, box_w, fontsize=5.8, pad_x=0.9,
                     pill_h=4.6, zorder=4):
    """Draw a horizontally centered strip of colored token pills."""
    # Estimate relative widths from character counts (proportional + small padding)
    char_widths = np.array([max(len(t), 1.4) for t in tokens], dtype=float)
    total_chars = char_widths.sum()
    usable_w = box_w - 2 * pad_x
    widths = usable_w * (char_widths / total_chars)

    x_cur = cx - usable_w / 2.0
    for i, (tok, w) in enumerate(zip(tokens, widths)):
        col = TOKEN_PALETTE[i % len(TOKEN_PALETTE)]
        rect = Rectangle(
            (x_cur, cy - pill_h / 2.0), w, pill_h,
            facecolor=col, edgecolor="none", zorder=zorder,
        )
        ax.add_patch(rect)
        ax.text(
            x_cur + w / 2.0, cy, tok,
            ha="center", va="center", fontsize=fontsize,
            fontfamily="monospace", color="#222222", zorder=zorder + 1,
        )
        x_cur += w


def draw_arrow_with_badge(ax, p0, p1, label, badge_t=0.5, radius=2.1,
                          color="#7A7A7A", lw=0.85, zorder=5):
    """Draw a straight arrow from p0 to p1 with a numbered circle badge."""
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=3.5,head_width=2.0",
        color=color, linewidth=lw, mutation_scale=1.0, zorder=zorder,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arr)
    bx = p0[0] + badge_t * (p1[0] - p0[0])
    by = p0[1] + badge_t * (p1[1] - p0[1])
    circ = Circle((bx, by), radius=radius, facecolor="white",
                  edgecolor="#333333", linewidth=0.65, zorder=zorder + 1)
    ax.add_patch(circ)
    ax.text(bx, by, str(label), ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="#222222", zorder=zorder + 2)


def draw_logprob_panel(ax, x0, y0, w, h, tokens, obs_y, exp_y, color,
                       show_curve_labels=True):
    """Draw a schematic cumulative log-probability plot inside a rounded panel."""
    draw_rounded_box(ax, x0, y0, w, h, facecolor="#F4F4F4", edgecolor="#B8B8B8",
                     lw=0.75, radius=5.0, zorder=1)

    # Inner plot region (in mm)
    px0 = x0 + 9.5
    px1 = x0 + w - 4.5
    py0 = y0 + 11.0
    py1 = y0 + h - 5.5
    pw = px1 - px0
    ph = py1 - py0

    # Axes arrows (x and y)
    ax.add_patch(FancyArrowPatch(
        (px0, py0), (px0, py1 + 2.0),
        arrowstyle="-|>,head_length=3.2,head_width=1.8",
        color="#222222", linewidth=0.75, zorder=3, shrinkA=0, shrinkB=0,
    ))
    ax.add_patch(FancyArrowPatch(
        (px0, py0), (px1 + 1.8, py0),
        arrowstyle="-|>,head_length=3.2,head_width=1.8",
        color="#222222", linewidth=0.75, zorder=3, shrinkA=0, shrinkB=0,
    ))

    # Zero reference line at top of plot (cumulative log(p) = 0)
    y_top = py1 - 1.0
    ax.plot([px0, px1 - 0.5], [y_top, y_top], color="#222222", lw=0.6, zorder=2.5)
    ax.text(px0 - 1.2, y_top, "0", ha="right", va="center",
            fontsize=5.5, color="#444444", zorder=4)

    # Y-axis label
    ax.text(
        px0 - 5.2, (py0 + py1) / 2.0, "Cumulative log(p)",
        ha="center", va="center", rotation=90,
        fontsize=6.8, color="#222222", zorder=4,
    )

    # Map schematic curve values in [0, 1] (where 1 = top/0, 0 = bottom) to canvas mm
    n = len(obs_y)
    xs = np.linspace(px0, px1 - 2.0, n)
    y_obs = py0 + 2.0 + obs_y * (y_top - (py0 + 2.0))
    y_exp = py0 + 2.0 + exp_y * (y_top - (py0 + 2.0))

    # Shaded gap between expected and observed curves
    ax.fill_between(xs, y_obs, y_exp, facecolor=fs.tint(color, 0.25),
                    edgecolor="none", zorder=2)

    # Expected curve (dashed: minus cumulative entropy)
    ax.plot(xs, y_exp, color=color, lw=1.15, ls=(0, (3.2, 2.0)), zorder=3.5)

    # Observed curve (solid: cumulative log-probability)
    ax.plot(xs, y_obs, color=color, lw=1.35, ls="-", zorder=4)

    # End markers (observed only, matching Figure 2)
    x_end = xs[-1]
    ax.plot(x_end, y_obs[-1], "o", color=color, ms=2.6, zorder=5)

    # Direct curve annotations (matching Figure 2 terminology: Observed vs Expected by the model)
    if show_curve_labels:
        # Compute total shaded area proxy to tell frequent (left) from infrequent (right)
        area = float(np.sum(np.maximum(0.0, y_exp - y_obs)))
        if area < 15.0:
            # Frequent (left): both curves plateau quickly on top of each other
            ax.plot([px0 + 16.0, px0 + 20.5], [py0 + 10.5, py0 + 10.5],
                    color=color, lw=1.35, ls="-", zorder=5)
            ax.text(px0 + 21.5, py0 + 10.5, "Observed",
                    ha="left", va="center", fontsize=5.5, color="#222222", zorder=5)
            ax.plot([px0 + 16.0, px0 + 20.5], [py0 + 6.2, py0 + 6.2],
                    color=color, lw=1.15, ls=(0, (3.2, 2.0)), zorder=5)
            ax.text(px0 + 21.5, py0 + 6.2, "Expected by\nthe model",
                    ha="left", va="center", fontsize=5.5, color="#222222",
                    linespacing=1.1, zorder=5)
            ax.text(xs[4] + 1.0, y_exp[4] + 2.5,
                    "Small shaded area", ha="center", va="bottom",
                    fontsize=5.6, style="italic", color=color, zorder=5)
        else:
            # Infrequent (right): dashed curve forms a clear shaded ribbon above observed
            ax.plot([px0 + 2.5, px0 + 7.0], [py0 + 10.5, py0 + 10.5],
                    color=color, lw=1.35, ls="-", zorder=5)
            ax.text(px0 + 8.0, py0 + 10.5, "Observed",
                    ha="left", va="center", fontsize=5.5, color="#222222", zorder=5)
            ax.plot([px0 + 2.5, px0 + 7.0], [py0 + 6.2, py0 + 6.2],
                    color=color, lw=1.15, ls=(0, (3.2, 2.0)), zorder=5)
            ax.text(px0 + 8.0, py0 + 6.2, "Expected by\nthe model",
                    ha="left", va="center", fontsize=5.5, color="#222222",
                    linespacing=1.1, zorder=5)
            ax.text(xs[5] + 2.5, y_exp[5] + 5.5,
                    "Large shaded area", ha="left", va="bottom",
                    fontsize=5.6, style="italic", color=color, zorder=5)

    # Token strip along x-axis
    draw_token_strip(
        ax, tokens,
        cx=(px0 + px1) / 2.0, cy=y0 + 5.8,
        box_w=pw + 2.0, fontsize=4.3, pad_x=0.3, pill_h=3.6, zorder=4,
    )


def draw_safescore_panel(ax, x0, y0, w, h, col_freq, col_infreq):
    """Draw the center Safe Score bar comparison panel."""
    draw_rounded_box(ax, x0, y0, w, h, facecolor="#F4F4F4", edgecolor="#B8B8B8",
                     lw=0.75, radius=5.0, zorder=1)

    px0 = x0 + 10.5
    px1 = x0 + w - 5.5
    py0 = y0 + 12.5
    py1 = y0 + h - 5.5
    pw = px1 - px0
    ph = py1 - py0

    # Axes (y with arrow, x plain baseline)
    ax.add_patch(FancyArrowPatch(
        (px0, py0), (px0, py1 + 2.0),
        arrowstyle="-|>,head_length=3.2,head_width=1.8",
        color="#222222", linewidth=0.75, zorder=3, shrinkA=0, shrinkB=0,
    ))
    ax.plot([px0, px1], [py0, py0], color="#222222", lw=0.75, zorder=3)

    ax.text(
        px0 - 4.8, (py0 + py1) / 2.0, "Safe Score",
        ha="center", va="center", rotation=90,
        fontsize=7.2, fontweight="bold", color="#222222", zorder=4,
    )

    # Bars
    bar_w = pw * 0.28
    x_left = px0 + pw * 0.16
    x_right = px0 + pw * 0.58
    h_left = ph * 0.18
    h_right = ph * 0.72

    ax.add_patch(Rectangle(
        (x_left, py0), bar_w, h_left,
        facecolor=fs.tint(col_freq, 0.35), edgecolor=col_freq, linewidth=0.85, zorder=3,
    ))
    ax.add_patch(Rectangle(
        (x_right, py0), bar_w, h_right,
        facecolor=fs.tint(col_infreq, 0.35), edgecolor=col_infreq, linewidth=0.85, zorder=3,
    ))

    # Threshold dashed line (cleanly above 'high suspicion' label)
    y_thr = py0 + ph * 0.48
    ax.plot([px0 + 0.5, px1], [y_thr, y_thr], color="#666666",
            lw=0.6, ls=(0, (3.0, 2.0)), zorder=2.0)
    ax.text(px0 + 1.2, y_thr + 1.0, "Threshold", ha="left", va="bottom",
            fontsize=5.2, color="#666666", zorder=4)

    # Bar annotations
    ax.text(x_left + bar_w / 2.0, py0 + h_left + 1.2, "high\nsuspicion",
            ha="center", va="bottom", fontsize=5.6, style="italic",
            color=col_freq, fontweight="bold", zorder=4)
    ax.text(x_right + bar_w / 2.0, py0 + h_right + 1.2, "low\nsuspicion",
            ha="center", va="bottom", fontsize=5.6, style="italic",
            color=col_infreq, fontweight="bold", zorder=4)

    # Bottom explanation
    ax.text(
        x0 + w / 2.0, y0 + 6.2,
        "Shaded area between expected\nand observed curves (per token)",
        ha="center", va="center", fontsize=5.8, color="#222222",
        linespacing=1.25, zorder=4,
    )


def build_figure(out_stem, font_dir):
    fs.setup(font_dir, profile="classic")

    # Full-width Nature/Communications figure: 180 mm x 86 mm
    W, H = 180.0, 86.0
    fig = plt.figure(figsize=fs.size(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    col_freq = C.QA       # dark magenta (#A0245A) - frequent / contaminated
    col_infreq = C.STD    # blue (#3D9BD0)         - infrequent / clean

    tokens_freq = ["When", "half", "way", "through", "the", "journey", "of", "our", "life"]
    tokens_infreq = ["Once", "at", "the", "middle", "of", "the", "voyage", "of", "my", "life"]

    # --- Top row geometry (y in [64, 79]) ---
    top_y = 63.0
    top_h = 15.0
    side_w = 60.0
    llm_w = 34.0
    margin_x = 3.0

    left_top_x = margin_x
    llm_x = (W - llm_w) / 2.0
    right_top_x = W - margin_x - side_w

    # Top titles (symmetric, typo fixed)
    ax.text(left_top_x + side_w / 2.0, top_y + top_h + 2.8,
            "Frequent in the training corpus",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            color=col_freq)
    ax.text(right_top_x + side_w / 2.0, top_y + top_h + 2.8,
            "Infrequent in the training corpus",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            color=col_infreq)

    # Top input boxes + token strips
    draw_rounded_box(ax, left_top_x, top_y, side_w, top_h,
                     facecolor="#F7F7F7", edgecolor=col_freq, lw=0.95, radius=3.5)
    draw_token_strip(ax, tokens_freq, left_top_x + side_w / 2.0,
                     top_y + top_h / 2.0, side_w - 3.0, fontsize=5.6, pill_h=4.6)

    draw_rounded_box(ax, right_top_x, top_y, side_w, top_h,
                     facecolor="#F7F7F7", edgecolor=col_infreq, lw=0.95, radius=3.5)
    draw_token_strip(ax, tokens_infreq, right_top_x + side_w / 2.0,
                     top_y + top_h / 2.0, side_w - 3.0, fontsize=5.3, pill_h=4.6)

    # Center LLM box
    draw_rounded_box(ax, llm_x, top_y, llm_w, top_h,
                     facecolor="#DFDFDF", edgecolor="#9A9A9A", lw=0.9, radius=3.5)
    ax.text(llm_x + llm_w / 2.0, top_y + top_h / 2.0, "LLM",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#222222")

    # Step (1) arrows into LLM
    mid_top_y = top_y + top_h / 2.0
    draw_arrow_with_badge(ax, (left_top_x + side_w + 0.3, mid_top_y),
                          (llm_x - 0.3, mid_top_y), label=1, badge_t=0.45)
    draw_arrow_with_badge(ax, (right_top_x - 0.3, mid_top_y),
                          (llm_x + llm_w + 0.3, mid_top_y), label=1, badge_t=0.45)

    # --- Bottom row geometry (y in [3, 51]) ---
    bot_y = 3.0
    bot_h = 48.0
    plot_w = 56.0
    mid_w = 44.0

    left_bot_x = margin_x
    mid_bot_x = (W - mid_w) / 2.0
    right_bot_x = W - margin_x - plot_w

    # Step (2) arrows from LLM to left and right cumulative log-prob panels
    draw_arrow_with_badge(
        ax, (W / 2.0, top_y - 0.2),
        (left_bot_x + plot_w / 2.0, bot_y + bot_h + 0.4),
        label=2, badge_t=0.52,
    )
    draw_arrow_with_badge(
        ax, (W / 2.0, top_y - 0.2),
        (right_bot_x + plot_w / 2.0, bot_y + bot_h + 0.4),
        label=2, badge_t=0.52,
    )

    # Schematic curves using the EXACT same definition as Figure 2:
    #   obs_t = obs_{t-1} - s_t   (observed cumulative log-probability)
    #   exp_t = obs_{t-1} - H_t   (observed up to t-1, minus expected surprise H_t at step t)
    # Vertical gap at each token t is (s_t - H_t), so shaded area / n = Safe Score.
    def make_fig2_curves(surprises, entropies, scale):
        s = np.asarray(surprises, dtype=float)
        h = np.asarray(entropies, dtype=float)
        obs = np.zeros(len(s))
        exp = np.zeros(len(s))
        for t in range(1, len(s)):
            obs[t] = obs[t - 1] - s[t]
            exp[t] = obs[t - 1] - h[t]
        # Map 0 -> 1.0 (top of plot) and -scale -> 0.0 (bottom of plot)
        return 1.0 + obs / scale, 1.0 + exp / scale

    SCALE = 28.0
    # Left (Frequent): initial drop on tokens 1-2, then model recognizes the quote (s_t ~ H_t ~ 0)
    s_freq = [0.0, 5.5, 2.2, 0.3, 0.05, 0.02, 0.01, 0.01, 0.01]
    h_freq = [0.0, 2.6, 1.4, 0.25, 0.05, 0.02, 0.01, 0.01, 0.01]
    obs_freq, exp_freq = make_fig2_curves(s_freq, h_freq, SCALE)

    # Right (Infrequent): consistently surprised (s_t > H_t) along the sequence -> wide shaded ribbon
    s_infreq = [0.0, 4.2, 3.8, 3.4, 2.8, 3.2, 2.9, 2.4, 2.0, 1.6]
    h_infreq = [0.0, 1.5, 1.2, 1.1, 0.9, 1.0, 0.8, 0.7, 0.6, 0.5]
    obs_infreq, exp_infreq = make_fig2_curves(s_infreq, h_infreq, SCALE)

    draw_logprob_panel(ax, left_bot_x, bot_y, plot_w, bot_h,
                       tokens_freq, obs_freq, exp_freq, col_freq)
    draw_logprob_panel(ax, right_bot_x, bot_y, plot_w, bot_h,
                       tokens_infreq, obs_infreq, exp_infreq, col_infreq)

    # Center Safe Score bar panel
    draw_safescore_panel(ax, mid_bot_x, bot_y, mid_w, bot_h, col_freq, col_infreq)

    # Step (3) arrows into Safe Score panel
    mid_bot_y = bot_y + bot_h / 2.0
    draw_arrow_with_badge(ax, (left_bot_x + plot_w + 0.3, mid_bot_y),
                          (mid_bot_x - 0.3, mid_bot_y), label=3, badge_t=0.46)
    draw_arrow_with_badge(ax, (right_bot_x - 0.3, mid_bot_y),
                          (mid_bot_x + mid_w + 0.3, mid_bot_y), label=3, badge_t=0.46)

    out_path = Path(out_stem)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fs.save(fig, str(out_path))
    plt.close(fig)
    print(f"Saved {out_path}.pdf, .svg, .png")


def main():
    parser = argparse.ArgumentParser(description="Generate schematic Figure 1.")
    parser.add_argument("--out", default="../V1/Figure1_V1",
                        help="Output file stem (without extension).")
    parser.add_argument("--font-dir", default="fonts",
                        help="Directory containing .ttf fonts (Arimo).")
    args = parser.parse_args()
    build_figure(args.out, args.font_dir)


if __name__ == "__main__":
    main()
