"""figstyle.py - lab figure style (subset of figstyle v2 used by the LogProber figures).

Profile 'classic' (Helvetica/Arial; free stand-in Arimo), as Findling et al. 2019 / Nature family.
Sizes are printed sizes in points; figures are built at final size and never rescaled.

import figstyle as fs
fs.setup("fonts", profile="classic")
fig = plt.figure(figsize=fs.size(180, 120))
fs.save(fig, "Figure2_V1")      # -> .pdf / .svg / .png
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.colors import to_rgb
from matplotlib.transforms import ScaledTranslation

INK, INK2 = "#262626", "#555555"
PT = dict(tick=6, label=7, title=7, annot=6, legend=6, letter=12)
PROFILES = {
    "house": ["DM Sans"],
    "classic": ["Helvetica", "Arial", "Arimo"],
    "noto": ["Noto Sans"],
}


def size(w_mm, h_mm):
    return (w_mm / 25.4, h_mm / 25.4)


def mm_axes(fig, x, y, w, h):
    """Axes at a fixed position given in mm from the bottom-left corner of the figure."""
    W, H = fig.get_size_inches() * 25.4
    return fig.add_axes([x / W, y / H, w / W, h / H])


def tint(c, f):
    r = np.array(to_rgb(c))
    return tuple(1 - f * (1 - r))


def shade(c, f):
    return tuple(np.array(to_rgb(c)) * f)


def setup(font_dir=None, profile="classic", text_as_paths=True):
    if font_dir:
        for f in Path(font_dir).glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = [f for f in PROFILES[profile] if f in installed] or ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": family + ["DejaVu Sans"],
        "font.size": PT["tick"], "axes.labelsize": PT["label"], "axes.titlesize": PT["title"],
        "legend.fontsize": PT["legend"], "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": True, "lines.linewidth": 1.0, "lines.solid_capstyle": "round",
        "patch.linewidth": 0.5, "errorbar.capsize": 0,
        "axes.labelpad": 3, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "pdf.fonttype": 42, "svg.fonttype": "path" if text_as_paths else "none",
        "savefig.dpi": 600, "figure.dpi": 150,
        "mathtext.fontset": "custom", "mathtext.rm": family[0], "mathtext.it": f"{family[0]}:italic",
        "mathtext.bf": f"{family[0]}:bold", "mathtext.fallback": "stixsans",
    })
    return family[0]


def _num(v, _pos=None):
    return f"{v:.6g}".replace("-", "−")


def open_axes(ax, xlim=None, ylim=None, xticks=None, yticks=None, yminor=None, fmt_x=True, fmt_y=True):
    if xlim is not None: ax.set_xlim(*xlim)
    if ylim is not None: ax.set_ylim(*ylim)
    if xticks is not None: ax.set_xticks(xticks)
    if yticks is not None: ax.set_yticks(yticks)
    if yminor is not None: ax.set_yticks(yminor, minor=True)
    if fmt_x: ax.xaxis.set_major_formatter(ticker.FuncFormatter(_num))
    if fmt_y: ax.yaxis.set_major_formatter(ticker.FuncFormatter(_num))
    return ax


def ref_line(ax, y=None, x=None, style="dashed", **kw):
    ls = (0, (3.5, 2.5)) if style == "dashed" else (0, (1, 1.5))
    k = dict(color=INK2, lw=0.6, ls=ls, zorder=1.5); k.update(kw)
    if y is not None: ax.axhline(y, **k)
    if x is not None: ax.axvline(x, **k)


def _offset(ax, dx_mm, dy_mm):
    return ax.transAxes + ScaledTranslation(dx_mm / 25.4, dy_mm / 25.4, ax.figure.dpi_scale_trans)


def title(ax, text, offset_mm=3.5, size=None, x=0.5, ha="center"):
    """Plain panel title (classic profile), placed in mm above the axes."""
    ax.text(x, 1, text, transform=_offset(ax, 0, offset_mm), ha=ha, va="center",
            fontsize=(size or PT["title"]) + 0.5, color=INK, clip_on=False)


def letter(ax, s, dx_mm=-10, dy_mm=5):
    """Bold panel letter, in mm from the axes' top-left corner (lowercase: Nature family)."""
    ax.text(0, 1, s, transform=_offset(ax, dx_mm, dy_mm), fontsize=PT["letter"], fontweight="bold",
            ha="left", va="center", color=INK, clip_on=False)


def sig_bracket(ax, x0, x1, y, text, h_mm=1.0):
    """Bracket with stars between two x positions at height y (data units)."""
    to_in = ax.transData + ax.figure.dpi_scale_trans.inverted()
    yb = to_in.transform((0, y))[1]
    inv = ax.figure.dpi_scale_trans + ax.transData.inverted()
    y0 = inv.transform((0, yb - h_mm / 25.4))[1]
    ax.plot([x0, x0, x1, x1], [y0, y, y, y0], color=INK, lw=0.5, clip_on=False)
    ax.text((x0 + x1) / 2, y, text, ha="center", va="bottom", fontsize=PT["annot"] + 1, clip_on=False)


def beeswarm_x(values, x, step, spread):
    """Deterministic horizontal offsets for dots of nearly equal value (no vertical jitter: the
    values are plotted exactly). Points within `step` (data units) are spread symmetrically."""
    v = np.asarray(values, float)
    order = np.argsort(v)
    xs = np.full(len(v), float(x))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] - v[order[i]] < step:
            j += 1
        k = j - i + 1
        offs = (np.arange(k) - (k - 1) / 2) * spread
        xs[order[i:j + 1]] = x + offs
        i = j + 1
    return xs


def check_limits(ax, series):
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    n = 0
    for k, (x, y) in series.items():
        x, y = np.asarray(x, float), np.asarray(y, float); n += len(x)
        bad = (x < min(x0, x1)) | (x > max(x0, x1)) | (y < min(y0, y1)) | (y > max(y0, y1))
        if bad.any():
            raise ValueError(f"{k}: {bad.sum()} point(s) outside the axis limits")
    return n


def save(fig, stem, formats=("pdf", "svg", "png")):
    for ext in formats:
        fig.savefig(f"{stem}.{ext}", dpi=300 if ext == "png" else 600)
