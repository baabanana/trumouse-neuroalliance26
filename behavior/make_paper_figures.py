#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "pandas>=2.0", "matplotlib>=3.8", "scipy>=1.10"]
# ///
"""Paper figures for one Trumouse record: Figure 2 (test-retest: nights 1-2 vs nights 3-4, 2 x 2 panels),
Figure 3 (night-by-night change in four regions, four stacked panels) and Figure 4 (ethogram + hourly activity; 48 h by default).
Layout follows the Nature final-artwork rules: Arial, text 5-7 pt, panel letters 8 pt bold, line widths 0.25-1 pt,
TrueType fonts embedded in the PDF (fonttype 42), PNG at 600 dpi or more.

    uv run make_paper_figures.py --data-dir DATA --out-dir OUT --record-id RECORD
        # draws from the caches in OUT when they exist (seconds); computes them from DATA when they are missing (about 1 minute)
    uv run make_paper_figures.py --data-dir DATA --out-dir OUT --record-id RECORD --recompute
        # always recompute the caches from the result files in DATA

DATA holds the result files of the record (see make_figures.py). The data caches (fig2_data.csv, fig3_data.csv,
ethogram_data.npz, mouse_colors.json), the statistics tables and the figures are all written to OUT.
--formats picks the file types (png, pdf, svg); --min-width-px raises the PNG resolution. Neither changes the layout,
the fonts or anything that is drawn.

Figure 4 covers 2026-11-18 12:00 -> 2026-11-20 12:00 (48 h) at 183 mm by default. --fig4-start and --fig4-end move the window
(record-local time, whole hours, "YYYY-MM-DD HH:MM"); --fig4-width-mm sets the canvas width. The time axis, the dark-phase
bars and the peak annotation follow the window. A 96-h version with the same width per hour as the default:

    uv run make_paper_figures.py --data-dir DATA --out-dir OUT --record-id RECORD --only fig4 \
        --fig4-start "2026-11-17 12:00" --fig4-end "2026-11-21 12:00" --fig4-width-mm 347
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent      # only used to import make_figures.py, which sits next to this file
OUT = Path("figures_paper")                 # output and cache directory; set from --out-dir by configure()
PNG_DPI = 600                               # base PNG resolution; --min-width-px can only raise it
FORMATS = ("png", "pdf")                    # set from --formats
MIN_WIDTH_PX = 0                            # set from --min-width-px
ALLOWED_FORMATS = ("png", "pdf", "svg")

FIG2_METRICS = [  # (column, panel title, unit)
    ("Distance", "Distance travelled", "m per tracked hour"),
    ("Feeding", "Feeding", "% time in food zone"),
    ("Drinking", "Drinking", "% time in water zone"),
    ("Shelter", "Shelter use", "% time in shelters"),
]
FIG3_REGIONS = [  # (key, panel title, kind)
    ("Toys", "Novel objects", "test"),
    ("S-maze", "S-maze", "test"),
    ("Food", "Food zone", "reference"),
    ("__open", "Open field", "reference"),
]


def configure(out_dir, formats=("png", "pdf"), min_width_px=0, fig4_window=None, fig4_width_mm=None) -> None:
    """Set the output / cache directory, the output options used by save() and the Figure 4 window / width (None = default)."""
    global OUT, ETHO_NPZ, MOUSE_COLORS_JSON, FORMATS, MIN_WIDTH_PX, FIG4_WINDOW, FIG4_W
    if fig4_window is not None:
        FIG4_WINDOW = tuple(fig4_window)
    if fig4_width_mm is not None:
        FIG4_W = float(fig4_width_mm)
    OUT = Path(out_dir)
    ETHO_NPZ = OUT / "ethogram_data.npz"
    MOUSE_COLORS_JSON = OUT / "mouse_colors.json"
    FORMATS, MIN_WIDTH_PX = tuple(formats), int(min_width_px)


def parse_formats(text: str) -> tuple:
    """argparse type for --formats: comma-separated list drawn from ALLOWED_FORMATS."""
    fmts = tuple(dict.fromkeys(f.strip().lower() for f in text.split(",") if f.strip()))
    bad = [f for f in fmts if f not in ALLOWED_FORMATS]
    if bad or not fmts:
        raise argparse.ArgumentTypeError(f"formats must be a comma-separated list of {', '.join(ALLOWED_FORMATS)}")
    return fmts


def png_dpi_for(width_in: float, base_dpi: float, min_width_px: int) -> float:
    """PNG dpi for a figure `width_in` inches wide: `base_dpi`, raised just enough to reach `min_width_px` pixels."""
    if not min_width_px or width_in * base_dpi >= min_width_px:
        return base_dpi
    dpi = int(np.ceil(min_width_px / width_in))
    while int(width_in * dpi) < min_width_px:
        dpi += 1
    return dpi


# ================================================================ computation (reuses the data processing of make_figures)
def load_record(args):
    """Load the record in args.data_dir through make_figures (1-Hz tracks + platform timeline); returns (mf, namespace, data)."""
    sys.path.insert(0, str(HERE))
    import make_figures as mf

    a = mf.argparse.Namespace(device=getattr(args, "device", None), record_id=args.record_id, data_dir=str(args.data_dir), exclude=[], keep_absent=False,
                              min_stay=2, merge_gap=2, max_transition_gap=300)
    mf.setup_fonts()
    d = mf.load(a)
    mf.build_grid(d)
    tl = mf.check_timeline(d)
    mf.set_region_source(d, tl["complete"])
    return mf, a, d


def write_mouse_colors(loaded) -> None:
    """Cache the fixed per-mouse colours assigned by make_figures.load (alias -> hex) as mouse_colors.json."""
    import json
    _, _, d = loaded
    MOUSE_COLORS_JSON.write_text(json.dumps({"mouse_colors": {d.alias[m]: d.mcol[m] for m in d.mice}}, indent=1), encoding="utf-8")


def recompute(args, loaded=None) -> None:
    """Caches for Figure 2 (fig2_data.csv) and Figure 3 (fig3_data.csv), computed from the record."""
    mf, a, d = loaded or load_record(args)
    full = [n for n in mf.nights(d) if n["full"]]
    k = len(full) // 2
    nA, nB = full[:k], full[-k:]

    # Figure 2: hourly values of the complete nights → per-mouse mean of the first half and of the second half of the nights
    t = mf.hourly_table(d, a, "dark")
    inA = t["hour"].map(lambda h: any(n["h0"] <= h <= n["h1"] for n in nA))
    inB = t["hour"].map(lambda h: any(n["h0"] <= h <= n["h1"] for n in nB))
    cols = [m for m, _, _ in FIG2_METRICS]
    A = t[inA].groupby("mouse")[cols].mean().add_suffix("__first")
    B = t[inB].groupby("mouse")[cols].mean().add_suffix("__second")
    f2 = A.join(B)
    f2["first_nights"] = " + ".join(n["label"] for n in nA)
    f2["second_nights"] = " + ".join(n["label"] for n in nB)
    f2.to_csv(OUT / "fig2_data.csv", encoding="utf-8-sig")

    # Figure 3: share of time each mouse spent in each region on each night (% of tracked time)
    groups, _ = mf.stays(d, a)
    gidx = np.array([groups.index(r["group"]) for r in d.regions] + [-1], np.int16)
    G = np.where(d.a_valid, gidx[d.a_region_idx], -1)
    open_f = d.a_valid & (d.a_region_idx < 0)
    rows = []
    for j, n in enumerate(full):
        sel = (d.hb >= n["h0"]) & (d.hb <= n["h1"])
        for i in np.flatnonzero(d.a_has):
            vs = d.a_valid[i, sel].sum()
            if vs < 600:
                continue
            row = {"mouse": d.alias[d.mice[i]], "night": j + 1, "night_label": n["label"], "tracked_s": int(vs)}
            for key, _, _ in FIG3_REGIONS:
                hit = open_f[i, sel] if key == "__open" else (G[i, sel] == groups.index(key))
                row[key] = hit.sum() / vs * 100
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "fig3_data.csv", index=False, encoding="utf-8-sig")
    print("data written to", OUT)

# ---- Figure 4 (ethogram): one category code per mouse per second
ETHO_NPZ = OUT / "ethogram_data.npz"
ETHO_CATS = ["Food", "Water", "Shelter", "Nest", "S-maze", "Ramps & platform", "Novel objects", "Nesting material", "Open field", "Not tracked"]
ETHO_GROUP = {"Food": "Food", "Water": "Water", "Shelter": "Shelter", "Nest": "Nest", "S-maze": "S-maze",      # make_figures region group → category
              "Ramps & platform": "Ramps & platform", "Toys": "Novel objects", "Nesting material": "Nesting material"}
ETHO_OPEN, ETHO_UNTRK = ETHO_CATS.index("Open field"), ETHO_CATS.index("Not tracked")


def recompute_ethogram(args, loaded=None) -> None:
    """Cache for Figure 4: int8 category code per mouse per second (codes index ETHO_CATS)."""
    mf, _, d = loaded or load_record(args)
    unknown = sorted({r["group"] for r in d.regions} - set(ETHO_GROUP))
    if unknown:
        sys.exit(f"ethogram: region groups without a category: {unknown}")
    lut = np.array([ETHO_CATS.index(ETHO_GROUP[r["group"]]) for r in d.regions] + [ETHO_OPEN], np.int8)   # index -1 → open field
    codes = np.where(d.a_valid, lut[d.a_region_idx], ETHO_UNTRK).astype(np.int8)
    dist_m = mf.mouse_hour_feature(d, "distance_cm") / 100          # mice × hours (features.csv, hour windows), NaN = no window
    hour_unix = np.array([int(t.timestamp()) for t in d.hour_starts], np.int64)   # start of each hour, unix seconds
    np.savez_compressed(ETHO_NPZ, codes=codes, mice=np.array([d.alias[m] for m in d.mice]), grid=d.grid.astype(np.int64),
                        is_light=d.is_light.astype(bool), tz=np.array(str(d.tz)), categories=np.array(ETHO_CATS), source=np.array(d.a_source),
                        hour_unix=hour_unix, dist_m=dist_m)
    print("ethogram data written to", ETHO_NPZ)



# ================================================================ statistics
def ccc(x, y) -> float:
    """Lin's concordance correlation coefficient."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    return float(2 * ((x - mx) * (y - my)).mean() / (x.var() + y.var() + (mx - my) ** 2))


def ccc_ci(x, y, n_boot=5000, seed=0):
    """95 % percentile bootstrap CI of the CCC (resampling mice)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    bs = [ccc(x[idx], y[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def holm(ps):
    """Holm-adjusted P values."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def fmt_p(p):  # P in italics (mathtext); the numbers and the rounding rules are unchanged
    return r"$\mathit{P}$ < 0.001" if p < 0.001 else rf"$\mathit{{P}}$ = {p:.3f}" if p < 0.01 else rf"$\mathit{{P}}$ = {p:.2f}"


# ================================================================ style
MM = 1 / 25.4
PT = 25.4 / 72     # mm per point
INK = "#222222"    # text / axes
MUTED = "#6B6B6B"  # secondary text (dates, n.s. statistics)
PAL = {  # Okabe–Ito (colour-blind safe): the two test regions get strong hues, the two reference regions get greys
    "Toys": "#D55E00", "S-maze": "#0072B2", "Food": "#595959", "__open": "#999999",
    "dot": "#0072B2", "identity": "#7F7F7F",
}

# ---- recommended variants (copied to Figure2_test_retest / Figure3_habituation)
RECOMMENDED = {"fig2": dict(zero=False), "fig3": "C"}      # Figure2_vF (joint layout, padded range), Figure3_vC


def style():
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans") if f in have][:1] + ["DejaVu Sans"]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fam, "font.size": 6,
        "mathtext.fontset": "custom", "mathtext.default": "regular",          # italic P / W in Arial, no LaTeX needed
        "mathtext.rm": fam[0], "mathtext.it": f"{fam[0]}:italic", "mathtext.bf": f"{fam[0]}:bold",
        "mathtext.cal": fam[0], "mathtext.sf": fam[0], "mathtext.tt": fam[0],
        "axes.labelsize": 6.5, "axes.titlesize": 7, "axes.titleweight": "bold", "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.linewidth": 0.5, "axes.labelpad": 2, "axes.titlepad": 3,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "lines.linewidth": 1.0, "lines.markersize": 3.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "path",                                              # SVG text as outlines: no dependence on installed fonts
        "savefig.dpi": 600, "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
    })


class Canvas:
    """A figure of fixed size in mm; positions are in mm measured from the top-left corner."""

    def __init__(self, w, h):
        import matplotlib.pyplot as plt
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))

    def axes(self, left, top, w, h, **kw):
        return self.fig.add_axes([left / self.w, 1 - (top + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def rect(self, x0, y0, x1, y1, **kw):
        from matplotlib.patches import Rectangle
        self.fig.add_artist(Rectangle((x0 / self.w, 1 - y1 / self.h), (x1 - x0) / self.w, (y1 - y0) / self.h, transform=self.fig.transFigure, **kw))

    def marker(self, x, y, **kw):
        from matplotlib.lines import Line2D
        self.fig.add_artist(Line2D([x / self.w], [1 - y / self.h], transform=self.fig.transFigure, marker="o", ls="", **kw))

    def end_mm(self, text_obj):
        """Right edge (mm from the left) of an already-placed text."""
        bb = text_obj.get_window_extent(self.fig.canvas.get_renderer())
        return bb.x1 / self.fig.dpi * 25.4


def panel_letter(cv, x, baseline, letter):
    """Bold 8-pt panel letter at (x, baseline) mm."""
    cv.text(x, baseline, letter, fontsize=8, fontweight="bold", ha="left", va="baseline")


def save(fig, name, pdf_dpi=None):
    """Write the figure in every format of FORMATS. Only resolution and file type vary; the page size is exactly the designed size.
    pdf_dpi: resolution of rasterised artists in the vector formats (PDF, SVG)."""
    import matplotlib.pyplot as plt
    png_dpi = png_dpi_for(fig.get_figwidth(), PNG_DPI, MIN_WIDTH_PX)
    for ext in FORMATS:                             # no bbox_inches="tight"
        kw = {"dpi": png_dpi} if ext == "png" else {"dpi": pdf_dpi} if pdf_dpi else {}
        if ext == "svg":
            kw["metadata"] = {"Date": None}
        fig.savefig(OUT / f"{name}.{ext}", **kw)
    plt.close(fig)
    print("  →", ", ".join(str(OUT / f"{name}.{ext}") for ext in FORMATS))


# ================================================================ Figure 2
FIG2_W = 120.0                                 # mm (Nature 1.5 column; 89 mm is too small for the unit labels)
MOUSE_COLORS_JSON = OUT / "mouse_colors.json"  # per-mouse colours (key "mouse_colors"), cached from the record by write_mouse_colors()


def mouse_colors() -> dict:
    """alias -> hex colour, read from the cache in the output directory."""
    import json
    with open(MOUSE_COLORS_JSON, encoding="utf-8") as f:
        return json.load(f)["mouse_colors"]


def fig2_prepare():
    """Statistics for the four panels (unchanged from the draft) plus the per-mouse values."""
    from scipy import stats
    df = pd.read_csv(OUT / "fig2_data.csv", encoding="utf-8-sig", index_col=0)
    panels, rows = [], []
    for key, title, unit in FIG2_METRICS:
        x, y = df[f"{key}__first"].to_numpy(float), df[f"{key}__second"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        mice = np.array(df.index)[ok]
        x, y = x[ok], y[ok]
        c = ccc(x, y)
        lo, up = ccc_ci(x, y)
        rho, p = stats.spearmanr(x, y)
        panels.append(dict(title=title, unit=unit, x=x, y=y, mice=mice, ccc=c, lo=lo, up=up, rho=rho, p=p))
        rows.append({"metric": title, "n": int(ok.sum()), "ccc": c, "ccc_lo": lo, "ccc_hi": up, "spearman": rho, "p": p,
                     "mean_first": x.mean(), "mean_second": y.mean()})
    return panels, pd.DataFrame(rows)


def axis_limit(vmax):
    """(limit, ticks): the axis ends 3-6 % above the data and a 'round' number of the tick step / 10; ticks start at 0."""
    from matplotlib.ticker import MaxNLocator
    loc = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    target = vmax * 1.05
    step = np.diff(loc.tick_values(0, target))[0]
    unit = step / 10
    hi = float(np.ceil(target / unit - 1e-9) * unit)
    ticks = np.arange(0, hi + 1e-9, step)
    return hi, ticks[ticks <= hi + 1e-9]


DENS_FRAC = 0.16        # height of the marginal densities as a fraction of the axis length (each scaled to its own maximum)


def kde_curve(v, hi, n=200):
    """Gaussian KDE (Scott bandwidth) over the data range, extended by 1.5 bandwidths and clipped to [0, hi]; returns grid, density / max."""
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(v)
    bw = kde.factor * v.std(ddof=1)
    g = np.linspace(max(0.0, v.min() - 1.5 * bw), min(hi, v.max() + 1.5 * bw), n)
    d = kde(g)
    return g, d / d.max()


def draw_fig2(name, panels, legend="strip", density=False):
    """2x2 test-retest scatter; every mouse keeps its project colour in all four panels (no labels on the points).
    legend: "strip" = one-row M1..M19 strip below the grid, "symbol" = stack of coloured circles next to panel a, None = none.
    density: draw the nights 1-2 / nights 3-4 distributions inside the axes, hugging the x / y axis."""
    from matplotlib.lines import Line2D
    colors = mouse_colors()
    W = FIG2_W
    L, R, GAP, T, B, RG = 11.5, 2.5, 14.5, 6.0, 8.5, 14.0   # left (ylabel + ticks), right, between columns, top (title), bottom, between rows
    E = 6.0 if legend == "strip" else 0.0                    # extra strip under the grid for the legend
    S = (W - L - GAP - R) / 2                               # side of each square panel
    H = T + 2 * S + RG + B + E
    cv = Canvas(W, H)
    fig = cv.fig
    gs = fig.add_gridspec(2, 2, left=L / W, right=1 - R / W, top=1 - T / H, bottom=(B + E) / H, wspace=GAP / S, hspace=RG / S)
    axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)])
    ids = sorted({m for pn in panels for m in pn["mice"]}, key=lambda m: int(m[1:]))
    for k, (ax, pn, letter) in enumerate(zip(axs.ravel(), panels, "abcd")):
        x, y, mice = pn["x"], pn["y"], pn["mice"]
        hi, ticks = axis_limit(max(x.max(), y.max()))
        ax.plot([0, hi], [0, hi], color=PAL["identity"], lw=0.5, solid_capstyle="butt", zorder=1)
        if density:            # same light style for both; behind the identity line and the points; no extra axes or ticks
            gx, dx = kde_curve(x, hi)
            gy, dy = kde_curve(y, hi)
            fx, fy = dx * DENS_FRAC * hi, dy * DENS_FRAC * hi
            ax.fill_between(gx, 0, fx, facecolor="#D9D9D9", alpha=0.6, lw=0, zorder=0.6)
            ax.plot(gx, fx, color=PAL["identity"], lw=0.5, zorder=0.7)
            ax.fill_betweenx(gy, 0, fy, facecolor="#D9D9D9", alpha=0.6, lw=0, zorder=0.6)
            ax.plot(fy, gy, color=PAL["identity"], lw=0.5, zorder=0.7)
        ax.scatter(x, y, s=30, c=[colors[m] for m in mice], edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        ax.text(0.97, 0.215 if density else 0.04, f"CCC = {pn['ccc']:.2f} [{pn['lo']:.2f}, {pn['up']:.2f}]\nρ = {pn['rho']:.2f}, {fmt_p(pn['p'])}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6, linespacing=1.3 if density else 1.4)
        ax.set_title(pn["title"], loc="left")
        ax.set_xlabel(f"Nights 1–2 ({pn['unit']})")
        ax.set_ylabel(f"Nights 3–4 ({pn['unit']})")
        panel_letter(cv, (k % 2) * (S + GAP) + 0.3, T + (k // 2) * (S + RG) - 3 * PT, letter)
    fig.align_ylabels(axs[:, 0])
    fig.align_ylabels(axs[:, 1])
    if legend == "symbol":                                  # stack of overlapping coins + short label, in the title row right of panel a
        xr, yc = L + S - 0.3, 3.0                           # right end of the label (just inside panel a's right edge); vertical centre of the title row (mm)
        lab = cv.text(xr, yc, f"Each colour =\none mouse (n = {len(ids)})", fontsize=5.5, ha="right", va="center", linespacing=1.15)
        left = lab.get_window_extent(fig.canvas.get_renderer()).x0 / fig.dpi * 25.4 - 1.3      # left edge of the label (mm) minus a gap
        cols, dxm, dym, dia = [colors[m] for m in ("M1", "M2", "M3")], 1.0, 0.55, 1.9   # diagonal offsets (mm), coin diameter (mm)
        x0 = left - dia / 2 - dxm * (len(cols) - 1)
        for i, c in enumerate(cols):
            cv.marker(x0 + i * dxm, yc + 0.55 - i * dym, ms=np.sqrt(30), mfc=c, mec="white", mew=0.4)
    elif legend == "strip":                                 # one-row strip: M1 ... M19
        hs = [Line2D([], [], marker="o", ls="", ms=4.2, mfc=colors[m], mec="white", mew=0.4) for m in ids]
        fig.legend(hs, ids, loc="center", bbox_to_anchor=(0.5, E / 2 / H), ncol=len(ids), frameon=False, fontsize=5.5, handletextpad=0.05,
                   columnspacing=0.55, borderpad=0, handlelength=0.9)
    save(fig, name)


# ---------------------------------------------------------------- Figure 2, joint-plot layout (vE: axes from 0; vF: padded data range)
J_FILL, J_LINE = "#E3E3E3", "#A6A6A6"      # marginal densities: light fill, thin outline (lighter than the identity line)


def soften(hex_color, white=0.0, black=0.0):
    """Mix a colour with white and / or black; the hue is kept."""
    from matplotlib.colors import to_rgb
    c = np.array(to_rgb(hex_color))
    c = c + (1 - c) * white
    return tuple(c * (1 - black))


def kde_norm(v):
    """Gaussian KDE (Scott bandwidth, as before), returned as a function scaled to a maximum of 1, plus its bandwidth."""
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(v)
    bw = kde.factor * v.std(ddof=1)
    g = np.linspace(v.min() - 4 * bw, v.max() + 4 * bw, 2000)
    peak = kde(g).max()
    return (lambda t: kde(t) / peak), bw


def kde_extent(v, thresh=0.02):
    """Interval outside which the density is below `thresh` of its maximum (so that a strip ending there tapers to nothing)."""
    f, bw = kde_norm(v)
    g = np.linspace(v.min() - 4 * bw, v.max() + 4 * bw, 2000)
    keep = g[f(g) >= thresh]
    return float(keep.min()), float(keep.max())


def joint_range(x, y, zero):
    """Common (lo, hi, ticks) of both axes: wide enough for both marginal densities to taper to ~0 inside the panel.
    zero=True starts at 0; otherwise the range is the padded data range. Ticks are identical on x and y."""
    from matplotlib.ticker import MaxNLocator
    ex, ey = kde_extent(x), kde_extent(y)
    lo, hi = min(ex[0], ey[0]), max(ex[1], ey[1])
    lo = 0.0 if zero else max(lo, 0.0)
    ticks = MaxNLocator(nbins=5 if zero else 4, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ticks = ticks[(ticks >= lo - 1e-9) & (ticks <= hi + 1e-9)]
    return lo, hi, ticks


def draw_fig2_joint(name, panels, zero=False):
    """2x2 test-retest scatter with slim marginal densities (nights 1-2 on top, nights 3-4 on the right), each a separate
    small axes aligned to the data. Every mouse keeps its project hue (softened fill, darker edge of the same hue).
    zero=True: axes start at 0 (vE); zero=False: padded data range (vF)."""
    from matplotlib.text import Annotation
    colors = mouse_colors()
    W = FIG2_W
    L, R, GAP = 10.0, 1.0, 9.5         # left (y label + ticks), right, between the two panel blocks
    T, MH, MG = 5.2, 4.6, 0.9          # title row, marginal strip thickness, gap between strip and panel
    XB, XL = 5.6, 3.2                  # x tick labels (+ air) under every panel; extra row for the x label under the bottom row
    S = (W - L - R - GAP - 2 * (MG + MH)) / 2          # side of the square panels
    PITCH_X, PITCH_Y = S + MG + MH + GAP, T + MH + MG + S + XB
    H = 2 * PITCH_Y + XL - 1.2
    cv = Canvas(W, H)
    ids = sorted({m for pn in panels for m in pn["mice"]}, key=lambda m: int(m[1:]))
    MS, MEW = 3.9, 0.45                # marker diameter and edge width (pt)
    face = {m: soften(colors[m], white=0.28) for m in ids}
    edge = {m: soften(colors[m], black=0.30) for m in ids}
    for k, (pn, letter) in enumerate(zip(panels, "abcd")):
        r, c = divmod(k, 2)
        x0, ytop = L + c * PITCH_X, r * PITCH_Y + T + MH + MG          # top-left corner of the square panel (mm)
        x, y, mice = pn["x"], pn["y"], pn["mice"]
        lo, hi, ticks = joint_range(x, y, zero)
        ax = cv.axes(x0, ytop, S, S)
        ax.plot([lo, hi], [lo, hi], color=PAL["identity"], lw=0.5, solid_capstyle="butt", zorder=1)
        order = np.argsort(-(x + y))                                    # deterministic draw order
        for i in order:
            ax.plot(x[i], y[i], "o", ms=MS, mfc=face[mice[i]], mec=edge[mice[i]], mew=MEW, zorder=3, clip_on=False)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        if r == 1:
            ax.set_xlabel("Nights 1–2")
        if c == 0:
            ax.set_ylabel("Nights 3–4")
            ax.yaxis.set_label_coords(-6.9 / S, 0.5)                  # same distance from the axis in both rows
        ax.text(0.985, 0.03, f"CCC = {pn['ccc']:.2f} [{pn['lo']:.2f}, {pn['up']:.2f}]\nρ = {pn['rho']:.2f}, {fmt_p(pn['p'])}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, linespacing=1.35)
        # marginal densities: separate strips that share the data axis of the panel, no ticks or spines
        g = np.linspace(lo, hi, 400)
        fx, fy = kde_norm(x)[0](g), kde_norm(y)[0](g)
        fx, fy = np.where(fx >= 0.01, fx, np.nan), np.where(fy >= 0.01, fy, np.nan)   # nothing is drawn where the density is ~0 (no stray baseline)
        at = cv.axes(x0, ytop - MG - MH, S, MH)
        at.fill_between(g, 0, fx, facecolor=J_FILL, lw=0)
        at.plot(g, fx, color=J_LINE, lw=0.5)
        at.set_xlim(lo, hi)
        at.set_ylim(0, 1.04)
        ar = cv.axes(x0 + S + MG, ytop, MH, S)
        ar.fill_betweenx(g, 0, fy, facecolor=J_FILL, lw=0)
        ar.plot(fy, g, color=J_LINE, lw=0.5)
        ar.set_ylim(lo, hi)
        ar.set_xlim(0, 1.04)
        for a in (at, ar):
            a.axis("off")
        base = r * PITCH_Y + T - 1.9                                   # baseline of the title row (mm)
        panel_letter(cv, x0 - L + 0.3, base, letter)
        t = cv.text(x0, base, pn["title"], fontsize=7, fontweight="bold", ha="left", va="baseline")
        cv.fig.add_artist(Annotation(f"({pn['unit']})", xy=(1, 0), xycoords=t, xytext=(3.5, 0), textcoords="offset points",
                                     fontsize=6, color=MUTED, ha="left", va="bottom"))
        if k == 0:                                                      # identity key: three overlapping coins + short label, top-left corner of panel a
            lx, ly = x0 + 2.6, ytop + 2.8
            for i, m in enumerate(("M1", "M2", "M3")):
                cv.marker(lx + i * 0.85, ly + 0.45 - i * 0.45, ms=MS, mfc=face[m], mec=edge[m], mew=MEW)
            cv.text(lx + 2 * 0.85 + 1.5, ly, f"One colour per mouse (n = {len(ids)})", fontsize=5.5, ha="left", va="center")
    save(cv.fig, name)


# ================================================================ Figure 3
FIG3_W = 89.0                                  # mm (Nature single column)


def fig3_prepare():
    """Statistics for the four panels (unchanged from the draft)."""
    from scipy import stats
    df = pd.read_csv(OUT / "fig3_data.csv", encoding="utf-8-sig")
    nights = sorted(df["night"].unique())
    nl = df.drop_duplicates("night").set_index("night")["night_label"]
    res = []
    for key, title, kind in FIG3_REGIONS:
        W_ = df.pivot(index="mouse", columns="night", values=key).reindex(columns=nights).dropna()
        R = W_.to_numpy() / W_.to_numpy().mean(axis=1, keepdims=True) * 100      # each mouse divided by its own mean over the nights
        n, J = R.shape
        C = R - R.mean(axis=1, keepdims=True)
        ci = stats.t.ppf(0.975, n - 1) * C.std(axis=0, ddof=1) / np.sqrt(n) * np.sqrt(J / (J - 1))   # Morey 2008
        mu = R.mean(axis=0)
        fr = stats.friedmanchisquare(*R.T)
        # paired comparison of adjacent nights: Wilcoxon signed-rank test, Holm correction within the panel
        pairs = [(a, a + 1) for a in range(J - 1)]
        raw = [stats.wilcoxon(R[:, a], R[:, b]).pvalue for a, b in pairs]
        res.append(dict(key=key, title=title, kind=kind, R=R, n=n, J=J, ci=ci, mu=mu, fr=fr, pairs=pairs, adj=holm(raw)))
    xs = np.array(nights, float)
    rows = [{"region": r["title"], "n": r["n"], **{f"N{j + 1}": r["mu"][j] for j in range(r["J"])}, "friedman_chi2": r["fr"].statistic,
             "friedman_p": r["fr"].pvalue, **{f"N{a + 1}vsN{b + 1}_p_holm": pa for (a, b), pa in zip(r["pairs"], r["adj"])}} for r in res]
    return res, xs, [nl[j] for j in nights], pd.DataFrame(rows)


def draw_fig3(variant, name, res, xs, dates):
    """Figure 3, earlier variants (A: plain, B: editorial look): four stacked panels, one region each, with individual lines,
    mean ± within-subject CI and significance brackets above all lines."""
    ed = variant == "B"                            # editorial look
    W = FIG3_W
    L, RM = 11.5, 2.5                              # left (ylabel + ticks), right margin
    A = W - L - RM                                 # axes width
    h, g, T0, B0 = 23.0, 6.8, 5.0, 8.0             # panel height, gap between panels (title row included), top margin, bottom (tick labels)
    tops = [T0 + i * (h + g) for i in range(len(res))]
    H = tops[-1] + h + B0
    cv = Canvas(W, H)
    fig = cv.fig
    # one shared y-scale: all individual lines fit; head-room above the data holds the significance brackets
    clear_mm, star_mm = 1.7, 2.2                   # bracket clearance above the highest line; room for the stars above the bracket
    ymax = max(r["R"].max() for r in res)
    ytop = ymax / (1 - (clear_mm + star_mm) / h)
    unit = ytop / h                                # data units per mm
    if ed:                                         # light-grey band behind the reference panels
        cv.rect(6.0, tops[2] - 5.4, W - 0.4, tops[-1] + h + 1.2, facecolor="#F1F1F1", edgecolor="none", zorder=-1)
    axs = []
    for i, (r, top) in enumerate(zip(res, tops)):
        ax = cv.axes(L, top, A, h, **({} if i == 0 else {"sharex": axs[0], "sharey": axs[0]}))
        axs.append(ax)
        test = r["kind"] == "test"
        col = PAL[r["key"]]
        R, mu, ci = r["R"], r["mu"], r["ci"]
        last = i == len(res) - 1
        if ed:
            ax.patch.set_visible(False)
            for yy in (50, 150, 200):
                ax.axhline(yy, color="#DADADA" if not test else "#E4E4E4", lw=0.4, zorder=0)
            ax.axhline(100, color="#A8A8A8", lw=0.5, zorder=0)
        else:
            ax.axhline(100, color="#A6A6A6", lw=0.5, zorder=0)
        for line in R:
            ax.plot(xs, line, color=col, lw=0.4, alpha=0.13 if ed else 0.2, zorder=1, solid_capstyle="round")
        ax.fill_between(xs, mu - ci, mu + ci, color=col, alpha=0.22 if test else 0.25, lw=0, zorder=2)
        lw, ms = ((1.5 if test else 1.2), (4.0 if test else 3.4)) if ed else ((1.0 if test else 0.8), (3.5 if test else 3.0))
        ax.plot(xs, mu, color=col, lw=lw, marker="o", ms=ms, mec="white", mew=0.4, zorder=3)
        # significance brackets: adjacent nights, Holm-adjusted Wilcoxon P < 0.05, above all individual lines
        yb = R.max() + clear_mm * unit
        for (a, b), pa in zip(r["pairs"], r["adj"]):
            if pa >= 0.05:
                continue
            x0, x1, tk = xs[a] + 0.07, xs[b] - 0.07, 1.0 * unit
            ax.plot([x0, x0, x1, x1], [yb - tk, yb, yb, yb - tk], color=INK, lw=0.5, solid_capstyle="butt", solid_joinstyle="miter", clip_on=False)
            ax.annotate(stars(pa), ((x0 + x1) / 2, yb), xytext=(0, -1.6), textcoords="offset points", ha="center", va="baseline",
                        fontsize=7, color=INK, annotation_clip=False)
        ax.set_ylim(0, ytop)
        ax.set_xlim(xs[0] - 0.45, xs[-1] + 0.45)
        ax.set_xticks(xs, [f"Night {int(j)}" for j in xs])
        if ed:
            ax.set_yticks([50, 100, 150, 200])
            ax.tick_params(axis="y", length=0, labelsize=5.5, labelcolor=MUTED, pad=1.5)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_visible(last)
        else:
            ax.set_yticks([0, 100, 200])
            ax.spines["left"].set_bounds(0, 250)
        ax.tick_params(axis="x", bottom=(last or not ed), labelbottom=last)
        # title row: panel letter, region name (+ "(reference)"), Friedman test
        base = top - 3 * PT
        panel_letter(cv, 0.3, base, "abcd"[i])
        tcol = col if test else "#595959"
        tt = cv.text(L, base, r["title"], fontsize=7, fontweight="bold", color=tcol, ha="left", va="baseline")
        if not test:
            cv.text(cv.end_mm(tt) + 1.0, base, "(reference)", fontsize=6, color="#6B6B6B", ha="left", va="baseline")
        fr = r["fr"]
        if ed:
            s = f"χ² = {fr.statistic:.1f}, {fmt_p(fr.pvalue)}"
        else:
            s = f"Friedman χ²({r['J'] - 1}) = {fr.statistic:.1f}, {fmt_p(fr.pvalue)}, $\\mathit{{W}}$ = {fr.statistic / (r['n'] * (r['J'] - 1)):.2f}"
        cv.text(L + A, base, s, fontsize=6, ha="right", va="baseline", color=INK if fr.pvalue < 0.05 else MUTED)
    for x, d in zip(xs, dates):                    # dates under the night labels
        axs[-1].annotate(d, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points", ha="center",
                         va="top", fontsize=6, color=MUTED)
    cv.text(3.6, (tops[0] + tops[-1] + h) / 2, "Time in zone (% of each mouse’s own 4-night mean)", rotation=90, ha="center", va="center", fontsize=6.5)
    save(fig, name)

FIG3_YMAX = 200.0                              # shared y-range of Figure3_vC; individual lines above it are clipped at the panel edge


def fig3_clipped(res, dates, ymax=FIG3_YMAX):
    """Individual values above the y-range of vC (for the caption): region, mouse, night, value."""
    df = pd.read_csv(OUT / "fig3_data.csv", encoding="utf-8-sig")
    nights = sorted(df["night"].unique())
    out = []
    for r in res:
        mice = df.pivot(index="mouse", columns="night", values=r["key"]).reindex(columns=nights).dropna().index
        for i, j in zip(*np.where(r["R"] > ymax)):
            out.append((r["title"], mice[i], f"Night {nights[j]} ({dates[j]})", float(r["R"][i, j])))
    return out


def draw_fig3c(name, res, xs, dates):
    """Figure 3 in the visual language of Figure 2: one shared 0-200 % scale, brackets just above the mean ± CI band,
    softened markers with a darker edge of the same hue, grey band behind the two reference panels."""
    from matplotlib.text import Annotation
    W = FIG3_W
    L, RM = 12.8, 1.5                              # left (panel letter, y label, ticks), right margin
    A = W - L - RM
    h, g, T0, B0 = 17.5, 8.6, 6.0, 8.2             # panel height, gap between panels (title row included), top margin, bottom (night labels + dates)
    tops = [T0 + i * (h + g) for i in range(len(res))]
    H = tops[-1] + h + B0
    cv = Canvas(W, H)
    unit = FIG3_YMAX / h                           # data units per mm
    clear_mm, tick_mm = 1.3, 0.9                   # bracket clearance above the mean ± CI band; length of the bracket ends
    band_top = tops[2] - g + 2.0
    cv.rect(7.2, band_top, W - 0.3, tops[-1] + h + 0.9, facecolor="#F3F3F3", edgecolor="none", zorder=-1)
    axs = []
    for i, (r, top) in enumerate(zip(res, tops)):
        ax = cv.axes(L, top, A, h, **({} if i == 0 else {"sharex": axs[0], "sharey": axs[0]}))
        axs.append(ax)
        ax.patch.set_visible(False)
        test = r["kind"] == "test"
        col = PAL[r["key"]]
        R, mu, ci = r["R"], r["mu"], r["ci"]
        last = i == len(res) - 1
        ax.axhline(100, color="#A6A6A6", lw=0.5, zorder=0)
        for line in R:                             # clipped at the top of the panel (clip_on is the default)
            ax.plot(xs, line, color=col, lw=0.4, alpha=0.22 if test else 0.28, zorder=1, solid_capstyle="round")
        ax.fill_between(xs, mu - ci, mu + ci, color=col, alpha=0.24, lw=0, zorder=2)
        ax.plot(xs, mu, color=col, lw=1.0, zorder=3, solid_capstyle="round")
        ax.plot(xs, mu, "o", ms=3.9, mfc=soften(col, white=0.28), mec=soften(col, black=0.30), mew=0.45, zorder=4, clip_on=False)
        # brackets: adjacent nights with Holm-adjusted Wilcoxon P < 0.05, one level per panel just above the mean ± CI band
        yb = (mu + ci).max() + (clear_mm + tick_mm) * unit
        for (a, b), pa in zip(r["pairs"], r["adj"]):
            if pa >= 0.05:
                continue
            x0, x1, tk = xs[a] + 0.07, xs[b] - 0.07, tick_mm * unit
            ax.plot([x0, x0, x1, x1], [yb - tk, yb, yb, yb - tk], color=INK, lw=0.5, solid_capstyle="butt", solid_joinstyle="miter",
                    clip_on=False, zorder=5)
            ax.annotate(stars(pa), ((x0 + x1) / 2, yb), xytext=(0, -1.9), textcoords="offset points", ha="center", va="baseline",
                        fontsize=7, color=INK, annotation_clip=False)
        ax.set_ylim(0, FIG3_YMAX)
        ax.set_xlim(xs[0] - 0.4, xs[-1] + 0.4)
        ax.set_xticks(xs, [f"Night {int(j)}" for j in xs])
        ax.set_yticks([0, 100, 200])
        ax.tick_params(axis="x", bottom=last, labelbottom=last)
        ax.spines["bottom"].set_visible(last)
        # title row: panel letter, region name (+ grey "(reference)"), Friedman test with Kendall's W
        base = top - 2.9
        panel_letter(cv, 0.3, base, "abcd"[i])
        tt = cv.text(L, base, r["title"], fontsize=7, fontweight="bold", color=col if test else "#595959", ha="left", va="baseline")
        if not test:
            cv.fig.add_artist(Annotation("(reference)", xy=(1, 0), xycoords=tt, xytext=(3.5, 0), textcoords="offset points",
                                         fontsize=6, color=MUTED, ha="left", va="bottom"))
        fr = r["fr"]
        s = f"Friedman χ²({r['J'] - 1}) = {fr.statistic:.1f}, {fmt_p(fr.pvalue)}, $\\mathit{{W}}$ = {fr.statistic / (r['n'] * (r['J'] - 1)):.2f}"
        cv.text(L + A, base, s, fontsize=5.5, ha="right", va="baseline", color=INK if fr.pvalue < 0.05 else MUTED)
    for x, d in zip(xs, dates):                    # dates under the night labels
        axs[-1].annotate(d, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points", ha="center",
                         va="top", fontsize=6, color=MUTED)
    cv.text(5.3, (tops[0] + tops[-1] + h) / 2, "Time in zone (% of each mouse’s own 4-night mean)", rotation=90, ha="center", va="center", fontsize=6.5)
    save(cv.fig, name)


# ================================================================ Figure 4
FIG4_W = 183.0                                 # mm (Nature double column); set from --fig4-width-mm
FIG4_WINDOW = ("2026-11-18 12:00", "2026-11-20 12:00")     # local time: 48 h, two complete dark phases with daytime on either side;
                                               # set from --fig4-start / --fig4-end
FIG4_BIN = 60                                  # s per ribbon column (colour = the category with the most seconds in the bin)
FIG4_FAMILIES = [  # (heading, [(category, colour)]): one hue family per function, Okabe–Ito based
    ("Ingestive", [("Food", "#E69F00"), ("Water", "#56B4E9")]),
    ("Shelter / rest", [("Shelter", "#463D6B"), ("Nest", "#8E86A8")]),
    ("Structures explored", [("S-maze", PAL["S-maze"]), ("Ramps & platform", "#009E73"), ("Novel objects", PAL["Toys"]),
                             ("Nesting material", "#F0E442")]),
    ("Elsewhere", [("Open field", "#CFBFA2"), ("Not tracked", "#F4F4F4")]),
]
FIG4_COLORS = {c: col for _, items in FIG4_FAMILIES for c, col in items}
FIG4_DARK, FIG4_SHADE = "#3A3A3A", "#EFEFEF"   # dark-phase bar above each panel; dark-phase shading behind the bars of panel b


def fig4_prepare():
    """Cut the cached record to FIG4_WINDOW: ribbon codes per bin, hourly distance, dark intervals, shares for the caption."""
    z = np.load(ETHO_NPZ)
    if "dist_m" not in z.files:
        sys.exit(f"{ETHO_NPZ.name} has no hourly distance: run with --recompute-ethogram")
    tz, mice, cats = str(z["tz"]), [str(m) for m in z["mice"]], [str(c) for c in z["categories"]]
    t0, t1 = (int(pd.Timestamp(t, tz=tz).timestamp()) for t in FIG4_WINDOW)
    if t1 <= t0 or t0 % 3600 or t1 % 3600:
        sys.exit("Figure 4 window: the start and the end must be on whole hours, with the end after the start")
    grid = z["grid"]
    if grid[0] > t0 or grid[-1] < t1 - 1:
        sys.exit("Figure 4 window is not fully inside the record")
    lo = int(t0 - grid[0])
    sec = z["codes"][:, lo:lo + (t1 - t0)]                                   # mice × seconds
    light = z["is_light"][lo:lo + (t1 - t0)]
    nb = (t1 - t0) // FIG4_BIN
    blk = sec.reshape(len(mice), nb, FIG4_BIN)
    counts = np.stack([(blk == k).sum(axis=2) for k in range(len(cats))], axis=2)
    binned = counts.argmax(axis=2).astype(np.int8)                           # ties → the first category in ETHO_CATS order
    edges = np.flatnonzero(np.diff(np.r_[False, ~light, False].astype(np.int8)))
    dark = [((a) / 3600, (b) / 3600) for a, b in zip(edges[::2], edges[1::2])]   # hours from the start of the window
    hsel = (z["hour_unix"] >= t0) & (z["hour_unix"] < t1)
    dist = np.nan_to_num(z["dist_m"][:, hsel])                               # mice × hours of the window, m
    n = np.bincount(sec.ravel(), minlength=len(cats))
    shares = pd.DataFrame({"category": cats, "pct_of_mouse_time": n / n.sum() * 100,
                           "pct_of_tracked_time": np.where(np.arange(len(cats)) == ETHO_UNTRK, np.nan, n / (n.sum() - n[ETHO_UNTRK]) * 100)})
    return dict(tz=tz, mice=mice, cats=cats, t0=t0, hours=(t1 - t0) // 3600, binned=binned, dark=dark, dist=dist, shares=shares)


def draw_fig4(name):
    """a: where each mouse was (one ribbon per mouse, 1-min bins); b: distance per hour, stacked by mouse. Shared time axis over FIG4_WINDOW
    (48 h by default)."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle
    P = fig4_prepare()
    mice, M, nh = P["mice"], len(P["mice"]), P["hours"]
    mcol = mouse_colors()
    W, L, RM = FIG4_W, 13.5, 5.5
    A = W - L - RM
    row = 1.8                                       # mm per mouse
    y_leg = 3.2                                     # legend: family headings (baseline), swatches below
    a_base = 12.6                                   # title row of panel a (baseline)
    a_top = a_base + 3.0
    a_h = M * row
    b_base = a_top + a_h + 6.2
    b_top, b_h = b_base + 3.0, 21.0
    H = b_top + b_h + 8.0
    cv = Canvas(W, H)

    # ---- legend: swatches grouped by function, one row
    x = L
    for heading, items in FIG4_FAMILIES:
        cv.text(x, y_leg, heading, fontsize=5.5, color=MUTED, ha="left", va="baseline")
        x_head = cv.end_mm(cv.fig.texts[-1])
        for c, col in items:
            cv.rect(x, y_leg + 1.5, x + 3.0, y_leg + 3.3, facecolor=col, edgecolor="#BDBDBD" if c == "Not tracked" else "none", linewidth=0.3)
            x = cv.end_mm(cv.text(x + 3.8, y_leg + 2.4, c, fontsize=6, ha="left", va="center_baseline")) + 2.6
        x = max(x, x_head + 2.6) + 3.4

    def dark_bar(top):                              # thin dark bar just above a panel = dark phase
        for h0, h1 in P["dark"]:
            cv.rect(L + h0 / nh * A, top - 1.3, L + h1 / nh * A, top - 0.6, facecolor=FIG4_DARK, edgecolor="none")

    # ---- a: ribbons
    panel_letter(cv, 0.3, a_base, "a")
    ta = cv.text(L, a_base, "Where each mouse was", fontsize=7, fontweight="bold", ha="left", va="baseline")
    cv.text(cv.end_mm(ta) + 1.2, a_base, f"({FIG4_BIN // 60}-min bins; colour = arena component occupied for most of the bin)", fontsize=6, color=MUTED,
            ha="left", va="baseline")
    kx = L + A
    kt = cv.text(kx, a_base, "Dark phase (19:00–07:00)", fontsize=5.5, color=MUTED, ha="right", va="baseline")
    kx0 = kt.get_window_extent(cv.fig.canvas.get_renderer()).x0 / cv.fig.dpi * 25.4
    cv.rect(kx0 - 5.2, a_base - 1.25, kx0 - 1.2, a_base - 0.55, facecolor=FIG4_DARK, edgecolor="none")
    dark_bar(a_top)
    axa = cv.axes(L, a_top, A, a_h)
    lut = np.array([to_rgb(FIG4_COLORS[c]) for c in P["cats"]])
    axa.imshow(lut[P["binned"]], extent=(0, nh, M, 0), aspect="auto", interpolation="nearest", rasterized=True, zorder=1)
    for k in range(M + 1):                          # hairline gaps between the rows (vector, so they stay crisp)
        axa.axhline(k, color="white", lw=0.3 / PT, zorder=2)
    axa.set_xlim(0, nh)
    axa.set_ylim(M, 0)
    axa.set_axis_off()
    for i, m in enumerate(mice):
        yc = a_top + (i + 0.5) * row
        cv.marker(L - 6.2, yc, ms=3.0, mfc=mcol[m], mec="none")          # dot first, then the label (as in Figure 2)
        cv.text(L - 1.1, yc, m, fontsize=5, ha="right", va="center_baseline")

    # ---- b: distance per hour, stacked by mouse
    panel_letter(cv, 0.3, b_base, "b")
    tb = cv.text(L, b_base, "Activity per hour", fontsize=7, fontweight="bold", ha="left", va="baseline")
    cv.text(cv.end_mm(tb) + 1.2, b_base, "(distance travelled, stacked by mouse)", fontsize=6, color=MUTED, ha="left", va="baseline")
    lab = cv.text(L + A, b_base, "One colour per mouse, as in a", fontsize=5.5, color=MUTED, ha="right", va="baseline")
    cx = lab.get_window_extent(cv.fig.canvas.get_renderer()).x0 / cv.fig.dpi * 25.4 - 1.3 - 2 * 0.85
    for i, m in enumerate(("M1", "M2", "M3")):
        cv.marker(cx - 0.9 + i * 0.85, b_base - 0.45 - i * 0.45, ms=3.2, mfc=mcol[m], mec="white", mew=0.3)
    dark_bar(b_top)
    axb = cv.axes(L, b_top, A, b_h)
    for h0, h1 in P["dark"]:
        axb.add_patch(Rectangle((h0, 0), h1 - h0, 1, transform=axb.get_xaxis_transform(), facecolor=FIG4_SHADE, edgecolor="none", zorder=0))
    xs = np.arange(nh) + 0.5
    bottom = np.zeros(nh)
    for i, m in enumerate(mice):
        axb.bar(xs, P["dist"][i], bottom=bottom, width=0.86, color=mcol[m], edgecolor="white", linewidth=0.15, zorder=2)
        bottom += P["dist"][i]
    k = int(bottom.argmax())
    peak_t = pd.Timestamp(P["t0"] + k * 3600, unit="s", tz="UTC").tz_convert(P["tz"])
    peak_right = (nh - k - 1) / nh * A >= 32        # mm free to the right of the peak bar; otherwise the label goes to its left
    axb.annotate(f"Peak {bottom[k]:,.0f} m ({peak_t:%b} {peak_t.day}, {peak_t:%H:%M})", (k + 1.0 if peak_right else k, bottom[k]),
                 xytext=(2.5 if peak_right else -2.5, -1), textcoords="offset points", ha="left" if peak_right else "right", va="top",
                 fontsize=5.5, color=MUTED)
    axb.set_xlim(0, nh)
    axb.set_ylim(0, bottom.max() * 1.06)
    axb.set_yticks(np.arange(0, bottom.max() * 1.06, 500))
    axb.set_ylabel("Distance (m per hour)")
    start = pd.Timestamp(P["t0"], unit="s", tz="UTC").tz_convert(P["tz"])
    ticks, labels = [], []
    for h in range(0, nh + 1, 6):
        t = start + pd.Timedelta(hours=h)
        ticks.append(h)
        labels.append(f"{t:%H:%M}\n{t:%b} {t.day}" if t.hour == 0 or h in (0, nh) else f"{t:%H:%M}")
    axb.set_xticks(ticks, labels)
    axb.set_xticks(np.arange(0, nh + 1, 1), minor=True)
    axb.tick_params(axis="x", which="minor", length=1.2, width=0.3, color="#9A9A9A")
    for lb in axb.get_xticklabels():
        lb.set_linespacing(1.15)
    save(cv.fig, name, pdf_dpi=1200)
    tot = P["dist"].sum(axis=1)
    print(f"Figure 4 window {FIG4_WINDOW[0]} → {FIG4_WINDOW[1]} ({P['tz']}), {FIG4_BIN}-s bins")
    print(P["shares"].round(2).to_string(index=False))
    print(f"  distance per mouse over the window: {tot.min():,.0f}–{tot.max():,.0f} m (median {np.median(tot):,.0f} m; "
          f"min {mice[int(tot.argmin())]}, max {mice[int(tot.argmax())]}); all mice {tot.sum():,.0f} m; peak hour {bottom[k]:,.0f} m at {peak_t:%b %d %H:%M}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True, help="directory with the result files of the record (record.json, mice.csv, "
                    "regions.json, tracks_1hz.csv, timeline.csv, features.csv); read only when a cache has to be computed")
    ap.add_argument("--out-dir", type=Path, required=True, help="directory for the figures, the statistics tables and the data caches")
    ap.add_argument("--record-id", required=True, help="record id (checked against record.json)")
    ap.add_argument("--device", default=None, help="optional: name of the device that holds the record; when given, it is checked against record.json")
    ap.add_argument("--formats", type=parse_formats, default=("png", "pdf"), help="comma-separated output formats: png, pdf, svg (default: png,pdf)")
    ap.add_argument("--min-width-px", type=int, default=0,
                    help="raise the PNG dpi of each figure so that it is at least this many pixels wide (never below 600 dpi; default 0 = off)")
    ap.add_argument("--fig4-start", default=FIG4_WINDOW[0], metavar="\"YYYY-MM-DD HH:MM\"",
                    help="start of the Figure 4 window, record-local time, on a whole hour (default: %(default)s)")
    ap.add_argument("--fig4-end", default=FIG4_WINDOW[1], metavar="\"YYYY-MM-DD HH:MM\"",
                    help="end of the Figure 4 window, record-local time, on a whole hour (default: %(default)s, i.e. 48 h)")
    ap.add_argument("--fig4-width-mm", type=float, default=FIG4_W,
                    help="canvas width of Figure 4 in mm (default: %(default)s; about 347 keeps the same width per hour for a 96-h window)")
    ap.add_argument("--recompute", action="store_true", help="recompute every data cache from the result files in --data-dir")
    ap.add_argument("--recompute-ethogram", action="store_true", help="recompute only ethogram_data.npz (Figure 4)")
    ap.add_argument("--only", choices=["fig2", "fig3", "fig4"], help="draw only this figure (the other figures and their statistics tables are left untouched)")
    ap.add_argument("--variants", action="store_true", help="also draw the alternative layouts (Figure2_vC ... vF, Figure3_vA ... vC)")
    a = ap.parse_args()
    configure(a.out_dir, a.formats, a.min_width_px, (a.fig4_start, a.fig4_end), a.fig4_width_mm)
    OUT.mkdir(parents=True, exist_ok=True)
    want = {"fig2", "fig3", "fig4"} if a.only is None else {a.only}
    need23 = bool(want & {"fig2", "fig3"}) and (a.recompute or not (OUT / "fig2_data.csv").exists() or not (OUT / "fig3_data.csv").exists())
    need4 = "fig4" in want and (a.recompute or a.recompute_ethogram or not ETHO_NPZ.exists())
    need_colors = bool(want & {"fig2", "fig4"}) and (a.recompute or not MOUSE_COLORS_JSON.exists())
    if need23 or need4 or need_colors:
        loaded = load_record(a)                      # one load serves all caches
        write_mouse_colors(loaded)
        if need23:
            recompute(a, loaded)
        if need4:
            recompute_ethogram(a, loaded)
    style()
    if "fig4" in want:
        draw_fig4("Figure4_ethogram")
    style()
    if "fig2" in want:
        panels, s2 = fig2_prepare()
        if a.variants:
            draw_fig2("Figure2_vC", panels, legend="strip")
            draw_fig2("Figure2_vC_nolegend", panels, legend=None)
            draw_fig2("Figure2_vD", panels, legend="symbol", density=True)
            draw_fig2_joint("Figure2_vE", panels, zero=True)
            draw_fig2_joint("Figure2_vF", panels, zero=False)
        draw_fig2_joint("Figure2_test_retest", panels, **RECOMMENDED["fig2"])
        s2.to_csv(OUT / "fig2_stats.csv", index=False, encoding="utf-8-sig")
        print(s2.round(3).to_string(index=False))
    if "fig3" in want:
        res, xs, dates, s3 = fig3_prepare()
        if a.variants:
            for v in "AB":
                draw_fig3(v, f"Figure3_v{v}", res, xs, dates)
            draw_fig3c("Figure3_vC", res, xs, dates)
        if RECOMMENDED["fig3"] == "C":
            draw_fig3c("Figure3_habituation", res, xs, dates)
        else:
            draw_fig3(RECOMMENDED["fig3"], "Figure3_habituation", res, xs, dates)
        for region, mouse, night, v in fig3_clipped(res, dates):
            print(f"  clipped in Figure3_habituation (> {FIG3_YMAX:.0f} %): {region}, {mouse}, {night}: {v:.1f} %")
        s3.to_csv(OUT / "fig3_stats.csv", index=False, encoding="utf-8-sig")
        print(s3.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
