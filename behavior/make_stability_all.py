#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "pandas>=2.0", "matplotlib>=3.8", "scipy>=1.10"]
# ///
"""Test-retest stability of every per-mouse behavioural metric of one Trumouse record: the "full" version of Figure 2.

Each mouse's mean over the dark hours of the first half of the complete nights (nights 1-2) is compared with its mean over
the second half (nights 3-4), exactly as in Figure 2 of make_paper_figures.py, for locomotion, space-use and social metrics.
Loading, night definitions, hour thresholds, statistics (Lin's CCC + bootstrap CI, Spearman), colours and style are imported
from make_paper_figures.py / make_figures.py, so the four Figure 2 metrics give the same numbers here.

    uv run make_stability_all.py --data-dir DATA --out-dir OUT --record-id RECORD
        # draws from the cache in OUT when it exists (seconds); computes it from DATA when it is missing (about 1 minute)
    uv run make_stability_all.py --data-dir DATA --out-dir OUT --record-id RECORD --recompute --fig2-stats OUT2/fig2_stats.csv
        # recompute the cache, and check the four Figure 2 metrics against a fig2_stats.csv written by make_paper_figures.py

Written to OUT:
    stability-all-metrics.{png,...}           summary dot plot: CCC (95 % CI) and Spearman rho of every metric   draw_summary()
    stability-all-metrics-scatter.{png,...}   one nights 1-2 vs nights 3-4 scatter per metric                    draw_scatter()
    stability_all_stats.csv                   statistics and the exact definition of every metric, plus the excluded features
    stability_all_data.csv, mouse_colors.json caches (per-mouse values; per-mouse colours)

Hour inclusion (same rules as Figure 2): dark hours of the complete nights, hour recorded for >= 50 min; features taken from
features.csv need > 0.1 h of tracked time of the mouse in the hour; region shares need >= 5 min of tracked time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import make_paper_figures as mpf       # sits next to this file
from make_paper_figures import INK, MUTED, PAL, Canvas, ccc, ccc_ci, fmt_p, holm, panel_letter, soften

DATA_CSV = "stability_all_data.csv"
STATS_CSV = "stability_all_stats.csv"
MIN_MICE = 12            # fewer mice with data in both halves -> flagged, not drawn
MAX_ZERO_MICE = 0.5      # more than this share of mice at exactly 0 in a half -> flagged, not drawn
MIN_TRACKED_H = 0.1      # tracked time of the mouse in the hour for features.csv metrics (rule of make_figures.hourly_table)
MIN_TRACKED_S = 300      # tracked seconds of the mouse in the hour for region shares (rule of make_figures.hourly_table)

T_FEAT = f"dark hours recorded for >= 50 min; mouse tracked > {MIN_TRACKED_H} h in the hour (coverage x hour length)"
T_REG = f"dark hours recorded for >= 50 min; mouse tracked >= {MIN_TRACKED_S} s in the hour (region timeline sampled at 1 Hz)"
T_RFID = "dark hours recorded for >= 50 min; no tracking threshold (RFID reads do not depend on video tracking)"
A_MEAN = "per mouse: unweighted mean of the hourly values over the included hours of the two nights"
A_POOL = ("per mouse and hour: frame-weighted mean over partners = sum(value x n_frames) / sum(n_frames) over the pairs that contain the mouse "
          "(n_frames = both-valid frames of the pair in that hour); then " + A_MEAN[11:])

DOMAINS = ["Locomotion and activity", "Space use", "Social"]
# key, domain, label, unit, source feature(s), hourly definition, hour threshold, title of the same metric in Figure 2 (or None)
METRICS = [
    ("Distance", 0, "Distance travelled", "m per tracked hour", "mouse/hour distance_cm, coverage",
     "distance_cm / 100 / (coverage x hour length in h); column Distance of make_figures.hourly_table", T_FEAT, "Distance travelled"),
    ("active", 0, "Time active", "% of tracked time", "mouse/hour active_ratio", "active_ratio x 100", T_FEAT, None),
    ("speed_mean", 0, "Mean speed", "cm/s", "mouse/hour speed_mean", "speed_mean", T_FEAT, None),
    ("speed_median", 0, "Median speed", "cm/s", "mouse/hour speed_median", "speed_median", T_FEAT, None),
    ("speed_p95", 0, "Peak speed (95th pct)", "cm/s", "mouse/hour speed_p95", "speed_p95", T_FEAT, None),
    ("immobile_rate", 0, "Immobile bouts", "bouts per tracked hour", "mouse/hour immobile_bouts, coverage",
     "immobile_bouts / (coverage x hour length in h)", T_FEAT, None),
    ("immobile_dur", 0, "Immobile bout length", "s", "mouse/hour immobile_bout_mean_s", "immobile_bout_mean_s", T_FEAT, None),
    ("readers", 0, "RFID readers visited", "readers per hour", "mouse/hour readers_visited", "readers_visited (distinct readers)", T_RFID, None),
    ("Feeding", 1, "Food zone", "% of tracked time", "timeline.csv (regions.json groups)",
     "seconds in the region group / tracked seconds x 100; column Feeding of make_figures.hourly_table", T_REG, "Feeding"),
    ("Drinking", 1, "Water zone", "% of tracked time", "timeline.csv (regions.json groups)",
     "seconds in the region group / tracked seconds x 100; column Drinking of make_figures.hourly_table", T_REG, "Drinking"),
    ("Shelter", 1, "Shelters", "% of tracked time", "timeline.csv (regions.json groups)",
     "seconds in the region group / tracked seconds x 100; column Shelter of make_figures.hourly_table", T_REG, "Shelter use"),
    ("reg:Nest", 1, "Nests", "% of tracked time", "timeline.csv (regions.json groups)", "seconds in the region group / tracked seconds x 100", T_REG, None),
    ("reg:S-maze", 1, "S-maze", "% of tracked time", "timeline.csv (regions.json groups)", "seconds in the region group / tracked seconds x 100", T_REG, None),
    ("reg:Ramps & platform", 1, "Ramps & platform", "% of tracked time", "timeline.csv (regions.json groups)",
     "seconds in the region group / tracked seconds x 100", T_REG, None),
    ("reg:Novel objects", 1, "Novel objects", "% of tracked time", "timeline.csv (regions.json groups)",
     "seconds in the region group / tracked seconds x 100", T_REG, None),
    ("reg:Nesting material", 1, "Nesting material", "% of tracked time", "timeline.csv (regions.json groups)",
     "seconds in the region group / tracked seconds x 100", T_REG, None),
    ("reg:Open field", 1, "Open field", "% of tracked time", "timeline.csv (regions.json groups)",
     "tracked seconds outside every region / tracked seconds x 100", T_REG, None),
    ("soc:body_contact", 2, "Body contact", "% of pair-tracked time", "pair/hour body_contact_ratio, n_frames", "pooled over partners x 100", T_FEAT, None),
    ("soc:nose_nose", 2, "Nose-to-nose", "% of pair-tracked time", "pair/hour nose_nose_ratio, n_frames", "pooled over partners x 100", T_FEAT, None),
    ("soc:approach", 2, "Approach", "% of pair-tracked time", "pair/hour approach_ratio, n_frames",
     "pooled over partners x 100 (n_frames used as the weight)", T_FEAT, None),
    ("soc:sniff_given", 2, "Anogenital sniffing, given", "% of pair-tracked time", "pair/hour sniff_a_to_b (mouse = a), sniff_b_to_a (mouse = b), n_frames",
     "pooled over partners x 100; the mouse is the sniffer", T_FEAT, None),
    ("soc:sniff_received", 2, "Anogenital sniffing, received", "% of pair-tracked time",
     "pair/hour sniff_b_to_a (mouse = a), sniff_a_to_b (mouse = b), n_frames", "pooled over partners x 100; the mouse is sniffed", T_FEAT, None),
    ("chase_given", 2, "Chases given", "chases per tracked hour", "mouse/hour chase_count, coverage", "chase_count / (coverage x hour length in h)", T_FEAT, None),
    ("chase_received", 2, "Chased", "times per tracked hour", "mouse/hour chased_count, coverage", "chased_count / (coverage x hour length in h)", T_FEAT, None),
]
POOLED = {m[0] for m in METRICS if m[0].startswith("soc:")}
EXCLUDED = [  # (feature, reason): written to the statistics file
    ("coverage", "quality control: share of frames with a valid position; used only as the tracked-time denominator"),
    ("identified_ratio", "quality control: share of rows with an identity"),
    ("duplicate_rows", "quality control: duplicate identity rows"),
    ("jump_steps", "quality control: steps rejected as speed jumps"),
    ("reader_reads", "quality control: number of RFID reads; depends on antenna jitter while the mouse sits still"),
    ("reader_transitions", "quality control: dominated by antenna jitter between neighbouring readers"),
    ("elo", "run-level only: one value per record, cannot be split by night"),
    ("david_score, norm_david_score, david_steepness", "run-level only: one value per record, cannot be split by night"),
    ("landau_h, landau_h_prime, landau_p_value", "run-level only, group-level hierarchy index"),
    ("pair_relation, pair_relation_ratio", "run-level only, per pair"),
    ("contact_ratio, copresence_ratio, mean_distance_cm", "not requested: looser distance thresholds of the same proximity measure as body contact"),
    ("retreat_ratio, facing_a_to_b, facing_b_to_a, mutual_facing, direction_similarity, speed_correlation",
     "not requested: pair kinematics without a per-mouse behavioural reading in this figure"),
    ("region_entries, region_bout_mean_s, region_latency_s, region_hidden_*", "not requested: space use is summarised as share of tracked time per region group"),
    ("chase_events, captured_frames, observed_frames, not_inferred_frames, camera_gap_frames, unidentified_rows", "run-level counters, not per mouse"),
]


# ================================================================ computation (reuses the data processing of make_figures)
def recompute(args, loaded=None) -> None:
    """Cache stability_all_data.csv: per metric and mouse, the mean over the dark hours of nights 1-2 and of nights 3-4."""
    mf, a, d = loaded or mpf.load_record(args)
    full = [n for n in mf.nights(d) if n["full"]]                  # same night split as make_paper_figures.recompute
    k = len(full) // 2
    nA, nB = full[:k], full[-k:]
    t = mf.hourly_table(d, a, "dark")                              # the Figure 2 table: defines the hours and the Figure 2 columns
    idx = {m: i for i, m in enumerate(d.mice)}
    by_alias = {d.alias[m]: i for m, i in idx.items()}
    mi, hk = t["mouse"].map(by_alias).to_numpy(), t["hour"].to_numpy()

    cov = mf.mouse_hour_feature(d, "coverage")
    trk = cov * d.sec_per_hour[None, :] / 3600                     # tracked hours per mouse and hour, as in hourly_table
    ok = trk > MIN_TRACKED_H
    feat = lambda fid: np.where(ok, mf.mouse_hour_feature(d, fid), np.nan)      # noqa: E731
    rate = lambda fid: np.where(ok, mf.mouse_hour_feature(d, fid) / np.where(ok, trk, 1), np.nan)   # noqa: E731
    mats = {"active": feat("active_ratio") * 100, "speed_mean": feat("speed_mean"), "speed_median": feat("speed_median"),
            "speed_p95": feat("speed_p95"), "immobile_rate": rate("immobile_bouts"), "immobile_dur": feat("immobile_bout_mean_s"),
            "readers": mf.mouse_hour_feature(d, "readers_visited"), "chase_given": rate("chase_count"), "chase_received": rate("chased_count")}

    # space use: the ethogram categories of make_paper_figures (region groups of make_figures; index -1 = open field)
    cats = mpf.ETHO_CATS
    lut = np.array([cats.index(mpf.ETHO_GROUP[r["group"]]) for r in d.regions] + [mpf.ETHO_OPEN], np.int8)
    codes = np.where(d.a_valid, lut[d.a_region_idx], mpf.ETHO_UNTRK)
    nc = len(cats)
    cnt = np.stack([np.bincount(d.hb * nc + codes[i], minlength=d.nH * nc).reshape(d.nH, nc) for i in range(len(d.mice))])   # mice x hours x categories
    vs = cnt.sum(axis=2) - cnt[:, :, mpf.ETHO_UNTRK]
    for c in cats:
        if c != "Not tracked":
            mats[f"reg:{c}"] = np.where(vs >= MIN_TRACKED_S, cnt[:, :, cats.index(c)] / np.maximum(vs, 1) * 100, np.nan)

    # social: per mouse and hour, frame-weighted mean over partners of the pair features
    f = d.features
    ph = f[(f["subject_type"] == "pair") & (f["window_type"] == "hour")
           & f["feature_id"].isin(["body_contact_ratio", "nose_nose_ratio", "approach_ratio", "sniff_a_to_b", "sniff_b_to_a"])]
    sp = ph["subject_id"].str.split("|", n=1, expand=True)
    ph = ph.assign(a=sp[0], b=sp[1], h=mf.hour_index(d, ph["window_start"]))
    ph = ph[ph["a"].isin(d.mice) & ph["b"].isin(d.mice) & ph["value"].notna() & (ph["n_frames"] > 0) & (ph["h"] >= 0) & (ph["h"] < d.nH)]

    def pooled(parts):
        num, den = np.zeros((len(d.mice), d.nH)), np.zeros((len(d.mice), d.nH))
        for fid, side in parts:
            g = ph[ph["feature_id"] == fid]
            r = g[side].map(idx).to_numpy()
            np.add.at(num, (r, g["h"].to_numpy()), (g["value"] * g["n_frames"]).to_numpy())
            np.add.at(den, (r, g["h"].to_numpy()), g["n_frames"].to_numpy(float))
        return np.where(ok & (den > 0), num / np.maximum(den, 1) * 100, np.nan)

    for key, fid in (("body_contact", "body_contact_ratio"), ("nose_nose", "nose_nose_ratio"), ("approach", "approach_ratio")):
        mats[f"soc:{key}"] = pooled([(fid, "a"), (fid, "b")])
    mats["soc:sniff_given"] = pooled([("sniff_a_to_b", "a"), ("sniff_b_to_a", "b")])
    mats["soc:sniff_received"] = pooled([("sniff_b_to_a", "a"), ("sniff_a_to_b", "b")])

    for key, m in mats.items():
        t[key] = m[mi, hk]
    for col, key in (("Feeding", "reg:Food"), ("Drinking", "reg:Water"), ("Shelter", "reg:Shelter")):      # the two region codings must agree
        if not np.allclose(t[col], t[key], equal_nan=True):
            raise SystemExit(f"region group {key} differs from column {col} of make_figures.hourly_table")

    inA = t["hour"].map(lambda h: any(n["h0"] <= h <= n["h1"] for n in nA)).to_numpy()
    inB = t["hour"].map(lambda h: any(n["h0"] <= h <= n["h1"] for n in nB)).to_numpy()
    rows = []
    for key, *_ in METRICS:
        gA, gB = t[inA].groupby("mouse")[key], t[inB].groupby("mouse")[key]
        df = pd.DataFrame({"first": gA.mean(), "second": gB.mean(), "hours_first": gA.count(), "hours_second": gB.count(),
                           "zero_hours_first": gA.apply(lambda s: float((s == 0).sum())), "zero_hours_second": gB.apply(lambda s: float((s == 0).sum()))})
        df.insert(0, "metric", key)
        rows.append(df.reset_index())
    out = pd.concat(rows, ignore_index=True)
    out["first_nights"] = " + ".join(n["label"] for n in nA)
    out["second_nights"] = " + ".join(n["label"] for n in nB)
    out["lights"] = f"{d.lights_off}–{d.lights_on}"
    out.to_csv(mpf.OUT / DATA_CSV, index=False, encoding="utf-8-sig")
    print("data written to", mpf.OUT / DATA_CSV)


# ================================================================ statistics
def prepare():
    """Per-metric statistics (as fig2_prepare: Lin's CCC, 5,000-resample bootstrap CI with seed 0, Spearman) plus BH q and Holm P
    across the drawn metrics. Returns (panels, statistics table, info)."""
    from scipy import stats
    from make_figures import bh
    data = pd.read_csv(mpf.OUT / DATA_CSV, encoding="utf-8-sig")
    info = {c: data[c].iloc[0] for c in ("first_nights", "second_nights", "lights")}
    panels = []
    for key, dom, label, unit, source, hourly, thresh, fig2 in METRICS:
        g = data[data["metric"] == key].set_index("mouse")
        x, y = g["first"].to_numpy(float), g["second"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, mice, g = x[ok], y[ok], np.array(g.index)[ok], g[ok]
        pn = dict(key=key, domain=dom, label=label, unit=unit, source=source, hourly=hourly, thresh=thresh, fig2=fig2, x=x, y=y, mice=mice, n=int(ok.sum()),
                  ccc=np.nan, lo=np.nan, up=np.nan, rho=np.nan, p=np.nan, q=np.nan, p_holm=np.nan)
        pn["zero_mice"] = float(max((x == 0).mean(), (y == 0).mean())) if pn["n"] else np.nan
        hours = g["hours_first"].sum() + g["hours_second"].sum()
        pn["zero_hours"] = float((g["zero_hours_first"].sum() + g["zero_hours_second"].sum()) / hours) if hours else np.nan
        pn["hours"] = float(np.median(g["hours_first"] + g["hours_second"])) if pn["n"] else 0.0
        flags = []
        if pn["n"] < MIN_MICE:
            flags.append(f"fewer than {MIN_MICE} mice with data")
        if pn["n"] and pn["zero_mice"] > MAX_ZERO_MICE:
            flags.append(f"mostly zeros: {pn['zero_mice']:.0%} of the mice at 0 in one half")
        if pn["n"] >= 3 and (np.ptp(x) == 0 or np.ptp(y) == 0):
            flags.append("no variation between mice")
        pn["drawn"] = not flags
        if pn["n"] and pn["zero_hours"] > 0.5:                     # a note, not a reason to drop: the per-mouse means are not degenerate
            flags.append(f"zero-inflated hourly values ({pn['zero_hours']:.0%} of the mouse-hours are 0)")
        pn["flag"] = "; ".join(flags)
        if pn["n"] >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
            pn["ccc"] = ccc(x, y)
            pn["lo"], pn["up"] = ccc_ci(x, y)
            pn["rho"], pn["p"] = (float(v) for v in stats.spearmanr(x, y))
        panels.append(pn)
    drawn = [pn for pn in panels if pn["drawn"]]
    ps = [pn["p"] for pn in drawn]
    for pn, q, ph in zip(drawn, bh(ps), holm(ps)):
        pn["q"], pn["p_holm"] = float(q), float(ph)
    rows = []
    for pn in panels:
        mf_, ms_ = (pn["x"].mean(), pn["y"].mean()) if pn["n"] else (np.nan, np.nan)
        rows.append({"domain": DOMAINS[pn["domain"]], "metric": pn["label"], "key": pn["key"],
                     "status": "drawn" if pn["drawn"] and not pn["flag"] else "drawn, flagged" if pn["drawn"] else "flagged, not drawn",
                     "flag": pn["flag"], "figure2_metric": pn["fig2"] or "", "n": pn["n"], "mean_first": mf_, "mean_second": ms_,
                     "pct_change": (ms_ - mf_) / mf_ * 100 if pn["n"] and mf_ else np.nan,
                     "ccc": pn["ccc"], "ccc_lo": pn["lo"], "ccc_hi": pn["up"], "spearman": pn["rho"], "p": pn["p"], "q_bh": pn["q"], "p_holm": pn["p_holm"],
                     "median_hours_per_mouse": pn["hours"], "share_mice_at_zero": pn["zero_mice"], "share_mouse_hours_at_zero": pn["zero_hours"],
                     "unit": pn["unit"], "source_feature": pn["source"], "hourly_definition": pn["hourly"],
                     "aggregation": A_POOL if pn["key"] in POOLED else A_MEAN, "hour_threshold": pn["thresh"],
                     "first_nights": info["first_nights"], "second_nights": info["second_nights"]})
    for feat, why in EXCLUDED:
        rows.append({"domain": "excluded", "metric": feat, "key": feat, "status": "excluded", "flag": why})
    return panels, pd.DataFrame(rows), info


def check_fig2(st: pd.DataFrame, path: Path) -> None:
    """The four Figure 2 metrics must give the numbers of fig2_stats.csv (written by make_paper_figures.py)."""
    ref = pd.read_csv(path, encoding="utf-8-sig").set_index("metric")
    cols = {"n": "n", "ccc": "ccc", "ccc_lo": "ccc_lo", "ccc_hi": "ccc_hi", "spearman": "spearman", "p": "p", "mean_first": "mean_first", "mean_second": "mean_second"}
    mine = st[st["figure2_metric"].fillna("") != ""].set_index("figure2_metric")
    worst = 0.0
    for name in ref.index:
        if name not in mine.index:
            raise SystemExit(f"Figure 2 check: metric {name!r} is missing here")
        for a, b in cols.items():
            worst = max(worst, abs(float(mine.loc[name, a]) - float(ref.loc[name, b])))
    if worst > 1e-9:
        raise SystemExit(f"Figure 2 check FAILED: largest absolute difference {worst:.3g}")
    print(f"Figure 2 check passed: {len(ref)} metrics, 8 statistics each, largest absolute difference {worst:.1e}")


# ================================================================ figures
SIG = 0.05
C_DOT = PAL["dot"]


def fmt_q(q):
    return "q < 0.001" if q < 0.001 else f"q = {q:.3f}" if q < 0.01 else f"q = {q:.2f}"


def ordered(panels):
    """Drawn metrics by domain; within a domain sorted by Spearman rho (highest first)."""
    return [[pn for pn in sorted(panels, key=lambda p: -p["rho"]) if pn["domain"] == k and pn["drawn"]] for k in range(len(DOMAINS))]


def fig2_tag(cv, x, y, **kw):
    """Small outlined 'Fig. 2' tag at (x, y) mm."""
    return cv.text(x, y, "Fig. 2", fontsize=4.6, color=C_DOT, bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc="white", ec=C_DOT, lw=0.4), **kw)


def night_text(info):
    return f"nights 1–2 ({info['first_nights']}) vs nights 3–4 ({info['second_nights']}), dark hours {info['lights']}"


def draw_summary(name, panels, info):
    """Dot plot, one row per metric grouped by domain: Lin's CCC (filled dot, 95 % bootstrap CI) and Spearman rho (open diamond)
    on a shared axis; rho and the Benjamini-Hochberg q on the right; the four Figure 2 metrics in bold with a 'Fig. 2' tag."""
    groups = ordered(panels)
    n_drawn = sum(len(g) for g in groups)
    W = 150.0
    X0, AW, XT = 50.0, 60.0, 114.0          # axis left, axis width, start of the text column (mm)
    TOP, ROW, HEAD, GAPD = 9.0, 4.3, 5.2, 1.6
    LO, HI = -0.2, 1.0
    body = sum(HEAD + ROW * len(g) for g in groups) + GAPD * (len(groups) - 1)
    FOOT = 20.5
    H = TOP + body + FOOT
    cv = Canvas(W, H)
    ax = cv.axes(X0, TOP, AW, body)
    ax.set_xlim(LO, HI)
    ax.set_ylim(body, 0)                    # y in mm from the top of the axes
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["−0.2", "0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_xlabel("Agreement between nights 1–2 and nights 3–4")
    for v in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.axvline(v, color="#E9E9E9", lw=0.4, zorder=0)
    ax.axvline(0, color=PAL["identity"], lw=0.6, zorder=1)
    # key
    kx = X0 + 0.5
    cv.fig.add_artist(__import__("matplotlib").lines.Line2D([(kx) / W, (kx + 6) / W], [1 - 4.2 / H] * 2, color=C_DOT, lw=0.9, solid_capstyle="butt"))
    cv.marker(kx + 3, 4.2, ms=3.6, mfc=C_DOT, mec=C_DOT, mew=0.4)
    t = cv.text(kx + 7.4, 4.2, "Lin's CCC, 95% CI", fontsize=6, ha="left", va="center")
    kx2 = cv.end_mm(t) + 5.5
    cv.fig.add_artist(__import__("matplotlib").lines.Line2D([kx2 / W], [1 - 4.2 / H], marker="D", ls="", ms=3.0, mfc="white", mec=INK, mew=0.6))
    cv.text(kx2 + 1.9, 4.2, "Spearman ρ", fontsize=6, ha="left", va="center")
    cv.text(XT, 4.2, "Spearman ρ, FDR q", fontsize=6, color=MUTED, ha="left", va="center")

    y = 0.0
    for k, g in enumerate(groups):
        base = TOP + y + HEAD - 1.7
        panel_letter(cv, 1.0, base, "abc"[k])
        cv.text(5.0, base, DOMAINS[k], fontsize=7, fontweight="bold", ha="left", va="baseline")
        ax.plot([LO, HI], [y + HEAD - 0.6] * 2, color="#D0D0D0", lw=0.4, zorder=0)
        y += HEAD
        for pn in g:
            yc = y + ROW / 2
            sig = pn["q"] < SIG and pn["rho"] > 0
            lab = cv.text(X0 - 2.2, TOP + yc, pn["label"], fontsize=6.3, ha="right", va="center", fontweight="bold" if pn["fig2"] else "normal")
            if pn["fig2"]:
                bb = lab.get_window_extent(cv.fig.canvas.get_renderer())
                fig2_tag(cv, bb.x0 / cv.fig.dpi * 25.4 - 1.5, TOP + yc, ha="right", va="center")
            lo, up = max(pn["lo"], LO), min(pn["up"], HI)
            ax.plot([lo, up], [yc, yc], color=C_DOT, lw=0.9, solid_capstyle="butt", zorder=2)
            if pn["lo"] < LO:               # the interval continues beyond the axis
                ax.plot(LO, yc, marker="<", ms=2.6, mfc=C_DOT, mec=C_DOT, mew=0, zorder=2, clip_on=False)
            if pn["ccc"] >= LO:
                ax.plot(pn["ccc"], yc, "o", ms=3.6, mfc=C_DOT, mec="white", mew=0.35, zorder=4, clip_on=False)
            ax.plot(max(pn["rho"], LO), yc, "D" if pn["rho"] >= LO else "<", ms=3.0, mfc="white", mec=INK, mew=0.6, zorder=3, clip_on=False)
            cv.text(XT, TOP + yc, f"ρ = {pn['rho']:.2f}, {fmt_q(pn['q'])}".replace("-", "−"), fontsize=6, ha="left", va="center",
                    color=INK if sig else MUTED, fontweight="bold" if sig else "normal")
            y += ROW
        y += GAPD
    n_all = max(pn["n"] for pn in panels)
    n_txt = f"n = {n_all} mice" if all(pn["n"] == n_all for g in groups for pn in g) else f"n = {min(pn['n'] for g in groups for pn in g)}–{n_all} mice"
    n_sig = sum(pn["q"] < SIG and pn["rho"] > 0 for g in groups for pn in g)
    foot = (f"{n_txt}; {night_text(info)}. Each mouse: mean of its hourly values.\n"
            f"CCC: Lin's concordance correlation coefficient with a 95% percentile bootstrap CI (5,000 resamples of mice).\n"
            f"q: Benjamini–Hochberg false discovery rate of the two-sided Spearman P across the {n_drawn} metrics; "
            f"bold: ρ > 0 and q < {SIG} ({n_sig} of {n_drawn}).\n"
            f"Within each group the metrics are sorted by ρ. Fig. 2: the four metrics shown in Figure 2.")
    cv.text(1.0, H - 1.6, foot, fontsize=5.4, color=MUTED, ha="left", va="bottom", linespacing=1.4)
    mpf.save(cv.fig, name)


def scatter_range(x, y):
    """Common (lo, hi, ticks) of both axes: the data range padded by 9 %, never below 0; identical ticks on x and y."""
    from matplotlib.ticker import MaxNLocator
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    pad = 0.09 * (hi - lo if hi > lo else max(abs(hi), 1.0))
    lo, hi = max(lo - pad, 0.0), hi + pad
    ticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return lo, hi, ticks[(ticks >= lo - 1e-9) & (ticks <= hi + 1e-9)]


def draw_scatter(name, panels, info, ncol=5):
    """Small multiples in the style of Figure 2: one scatter per metric (x: nights 1-2, y: nights 3-4, identity line, one fixed
    colour per mouse, CCC and rho in the emptier corner), grouped by domain in the order of draw_summary()."""
    colors = mpf.mouse_colors()
    groups = ordered(panels)
    W = 183.0
    L, R, GAP = 9.5, 2.0, 8.0
    S = (W - L - R - (ncol - 1) * GAP) / ncol
    T, XB = 8.6, 5.0                      # title + unit rows above a panel; tick labels below it
    HEAD, XL, FOOT = 6.5, 3.6, 8.5        # domain header; x-label row under each domain block; footnote
    rows_of = [int(np.ceil(len(g) / ncol)) for g in groups]
    H = sum(HEAD + r * (T + S + XB) + XL for r in rows_of) + FOOT
    cv = Canvas(W, H)
    ids = sorted({m for g in groups for pn in g for m in pn["mice"]}, key=lambda m: int(m[1:]))
    MS, MEW = 3.4, 0.4
    face = {m: soften(colors[m], white=0.28) for m in ids}
    edge = {m: soften(colors[m], black=0.30) for m in ids}
    y0 = 0.0
    for k, g in enumerate(groups):
        panel_letter(cv, 1.0, y0 + HEAD - 2.4, "abc"[k])
        cv.text(5.0, y0 + HEAD - 2.4, DOMAINS[k], fontsize=7.5, fontweight="bold", ha="left", va="baseline")
        if k == 0:                          # identity key, right end of the first header row
            kx = W - R - 39.0
            for i, m in enumerate(ids[:3]):
                cv.marker(kx + i * 0.85, y0 + HEAD - 3.0 + 0.45 - i * 0.45, ms=MS, mfc=face[m], mec=edge[m], mew=MEW)
            cv.text(kx + 2 * 0.85 + 1.5, y0 + HEAD - 3.0, f"One colour per mouse (n = {len(ids)})", fontsize=5.5, ha="left", va="center")
        for j, pn in enumerate(g):
            r, c = divmod(j, ncol)
            x0, ytop = L + c * (S + GAP), y0 + HEAD + r * (T + S + XB) + T
            x, y, mice = pn["x"], pn["y"], pn["mice"]
            lo, hi, ticks = scatter_range(x, y)
            ax = cv.axes(x0, ytop, S, S)
            ax.plot([lo, hi], [lo, hi], color=PAL["identity"], lw=0.5, solid_capstyle="butt", zorder=1)
            for i in np.argsort(-(x + y)):
                ax.plot(x[i], y[i], "o", ms=MS, mfc=face[mice[i]], mec=edge[mice[i]], mew=MEW, zorder=3, clip_on=False)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_aspect("equal", adjustable="box")
            last_row = j + ncol >= len(g)
            if last_row:
                ax.set_xlabel("Nights 1–2")
            if c == 0:
                ax.set_ylabel("Nights 3–4")
                ax.yaxis.set_label_coords(-6.6 / S, 0.5)
            # statistics in the corner with fewer points (bottom right or top left)
            u, v = (x - lo) / (hi - lo), (y - lo) / (hi - lo)
            br, tl = ((u > 0.42) & (v < 0.30)).sum(), ((u < 0.58) & (v > 0.70)).sum()
            txt = f"CCC = {pn['ccc']:.2f}\nρ = {pn['rho']:.2f}".replace("-", "−")
            kw = dict(x=0.975, y=0.035, ha="right", va="bottom") if br <= tl else dict(x=0.035, y=0.975, ha="left", va="top")
            ax.text(s=txt, transform=ax.transAxes, fontsize=5.5, linespacing=1.3, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.75), **kw)
            tt = cv.text(x0, ytop - 5.0, pn["label"], fontsize=6.6, fontweight="bold", ha="left", va="baseline")
            if pn["fig2"]:
                fig2_tag(cv, cv.end_mm(tt) + 1.6, ytop - 5.0, ha="left", va="baseline")
            cv.text(x0, ytop - 2.0, f"({pn['unit']})", fontsize=5.6, color=MUTED, ha="left", va="baseline")
        y0 += HEAD + rows_of[k] * (T + S + XB) + XL
    foot = (f"Each dot is one mouse: mean of its hourly values in {night_text(info)}.\n"
            f"Grey line: identity. CCC: Lin's concordance correlation coefficient; ρ: Spearman. "
            f"Metrics are ordered as in the summary plot (by ρ within each group). Fig. 2: the four metrics shown in Figure 2.")
    cv.text(1.0, H - 1.6, foot, fontsize=5.4, color=MUTED, ha="left", va="bottom", linespacing=1.4)
    mpf.save(cv.fig, name)


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True, help="directory with the result files of the record (record.json, mice.csv, "
                    "regions.json, tracks_1hz.csv, timeline.csv, features.csv); read only when the cache has to be computed")
    ap.add_argument("--out-dir", type=Path, required=True, help="directory for the figures, the statistics table and the data cache")
    ap.add_argument("--record-id", required=True, help="record id (checked against record.json)")
    ap.add_argument("--device", default=None, help="optional: name of the device that holds the record; when given, it is checked against record.json")
    ap.add_argument("--formats", type=mpf.parse_formats, default=("png", "pdf"), help="comma-separated output formats: png, pdf, svg (default: png,pdf)")
    ap.add_argument("--min-width-px", type=int, default=0,
                    help="raise the PNG dpi of each figure so that it is at least this many pixels wide (never below 600 dpi; default 0 = off)")
    ap.add_argument("--recompute", action="store_true", help="recompute the data cache from the result files in --data-dir")
    ap.add_argument("--fig2-stats", type=Path, default=None,
                    help="optional: fig2_stats.csv written by make_paper_figures.py; the four Figure 2 metrics are checked against it")
    a = ap.parse_args()
    mpf.configure(a.out_dir, a.formats, a.min_width_px)
    mpf.OUT.mkdir(parents=True, exist_ok=True)
    if a.recompute or not (mpf.OUT / DATA_CSV).exists() or not mpf.MOUSE_COLORS_JSON.exists():
        loaded = mpf.load_record(a)
        mpf.write_mouse_colors(loaded)
        recompute(a, loaded)
    panels, st, info = prepare()
    st.to_csv(mpf.OUT / STATS_CSV, index=False, encoding="utf-8-sig")
    show = st[st["status"] != "excluded"]
    print(show[["domain", "metric", "status", "n", "mean_first", "mean_second", "pct_change", "ccc", "ccc_lo", "ccc_hi", "spearman", "p", "q_bh", "p_holm"]]
          .round(3).to_string(index=False))
    for _, r in show[show["flag"].fillna("") != ""].iterrows():
        print(f"  flag: {r['metric']}: {r['flag']} ({r['status']})")
    if a.fig2_stats:
        check_fig2(st, a.fig2_stats)
    mpf.style()
    draw_summary("stability-all-metrics", panels, info)
    draw_scatter("stability-all-metrics-scatter", panels, info)
    print("statistics written to", mpf.OUT / STATS_CSV)


if __name__ == "__main__":
    main()
