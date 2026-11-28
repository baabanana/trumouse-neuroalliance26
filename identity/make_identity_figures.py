# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26", "pandas>=2.1"]
# ///
"""Identity-accuracy figures for rec1, 0:00-4:00.

    uv run make_identity_figures.py --data-dir <figdata dir> --out-dir <output dir>
        [--formats png,pdf,svg] [--min-width-px 2400]

<figdata dir> holds identity_raster_per_second.csv, per_mouse_identity_0000-0400.csv,
system_corrections_vs_gold.csv and methods/*.csv (one per-second raster per compared method).
--formats and --min-width-px change only the file type and the PNG resolution, never the layout or the content.

Fig A  per-mouse identity timeline (raster), one block per run in RASTER_MAIN
Fig B  alluvial "what happens to identity across a contact" + event counts
Fig C  per-mouse frame-level identity accuracy
Fig S1 trackers run on the same YOLO26x detections (methods/G0x.csv, X03.csv): rasters for RASTER_S1, summary lines SUMMARY_S1
Fig S2 published animal-tracking tools (methods/M01, M02, M04): RASTER_S2 / SUMMARY_S2
Fig S3 general-purpose video foundation models (methods/M05): RASTER_S3 / SUMMARY_S3
Fig D  main comparison: rasters for FIGE_RASTER + one summary line per method
Fig S4 method overview: frame-level dot-range chart (OVERVIEW) + correct-over-time by group

To add a method (idtracker.ai, TRex, SLEAP, ...): append its rows to
identity_raster_per_second.csv under a new run id, add one entry to RUNS and
list the id in RASTER_MAIN. Nothing else changes (the summary panel gets a line).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
# run id -> display name, headline statistic (official frame-level numbers from
# NUMBERS.md; NOT recomputed from the per-second raster), and whether the
# system's own identity events (system_corrections_vs_gold.csv) belong to it.
# Line styles reserved for published methods (Fig. S2), assigned in this order as
# methods are added: two hues x three broken dash patterns. Solid lines stay
# reserved for our own runs; ochre stays reserved for the generic trackers (S1).
# validate_palette.js --mode light --pairs all on blue / dark grey / purple / teal:
# normal-vision worst pair dE 17.1 (pass), contrast >= 3:1, CVD worst pair 6.4
# (purple vs blue, protan: floor band, so dash pattern + direct label carry identity).
_PUB_DASHES = [(0, (5, 1.6)), (0, (1, 1.4)), (0, (5, 1.4, 1, 1.4))]
PUB_STYLE = [dict(color=c, ls=d, lw=0.8) for c in ("#AA4499", "#2E9E83") for d in _PUB_DASHES]

RUNS: dict[str, dict] = {
    "B03_v4_noRFID_firstseen": dict(
        label="Same tracker, no RFID", short="No RFID", color="#3A3A3A",
        stat="51.4% correct \u00b7 47.5% wrong identity",
    ),
    "B02_v4_rules_RFID": dict(
        label="Trumouse (tracker + RFID)", short="Trumouse", color="#0072B2",
        stat="87.9% correct (95% CI 84.0\u201391.9) \u00b7 8.2% wrong identity",
        events=True,
    ),
    # kept for reference; not listed in RASTER_MAIN, so not drawn anywhere
    "B01_old_RFID": dict(
        label="Previous release", short="Previous", color="#8C6BB1",
        stat="85.9% correct",
    ),
    # Trackers run on the same YOLO26x detections (Fig. S1): generic multi-object trackers, no RFID, first-seen
    # mapping (methods/G0x.csv). Block titles carry the hard-coded frame-level numbers
    # (same format as S2/S3); expect_per_second is checked against the per-second raster.
    # One muted ochre + line styles: validated vs Trumouse blue and no-RFID dark grey
    # (validate_palette.js --pairs all: worst CVD pair dE 21.2, contrast >= 3:1).
    "G01_bytetrack_v4det_firstseen": dict(
        label="ByteTrack", short="ByteTrack", color="#A8842C", ls="-", lw=0.7,
        stat="52.3% correct (frame-level, first-seen; 64.3% with optimal mapping) \u00b7 contact continuity 88.1%",
        expect_per_second=(51.0, 47.9),
    ),
    "G02_botsort_v4det_firstseen": dict(
        label="BoT-SORT", short="BoT-SORT", color="#A8842C", ls=(0, (4, 1.8)), lw=0.7,
        stat="44.8% correct (frame-level, first-seen; 57.8% with optimal mapping) \u00b7 contact continuity 84.0%",
        expect_per_second=(43.1, 55.4),
    ),
    "G03_ocsort_v4det_firstseen": dict(
        label="OC-SORT", short="OC-SORT", color="#A8842C", ls=(0, (5, 1.4, 1, 1.4)), lw=0.7,   # dash-dot
        stat="41.5% correct (frame-level, first-seen; 61.9% with optimal mapping) \u00b7 contact continuity 82.0%",
        expect_per_second=(40.1, 56.4),
    ),
    # TRex tracker on YOLO26x boxes (methods/X02.csv). TRex's visual identification (auto_train)
    # crashed in this version, so this is frame-to-frame tracking only. Dotted ochre
    # (the pattern OC-SORT used while it was drawn).
    "X02_trex_v4det_firstseen": dict(
        label="TRex tracker", qual="(visual ID not applied)", short="TRex trk",
        color="#A8842C", ls=(0, (1, 1.4)), lw=0.7,
        stat="58.5% correct (frame-level, first-seen; 74.9% with optimal mapping) \u00b7 contact continuity 88.4%",
        expect_per_second=(56.1, 42.8, 1.1), expect_counts=(958, 731, 18),
    ),
    # SLEAP tracker module (Nat. Methods 2022) on YOLO26x boxes + keypoints (methods/X03.csv).
    # Dash-dot-dot: a pattern not used by PUB_STYLE.
    "X03_sleap_tracker_v4det_firstseen": dict(
        label="SLEAP tracker", short="SLEAP trk", color="#A8842C", ls=(0, (6, 1.3, 1, 1.3, 1, 1.3)), lw=0.7,
        stat="43.0% correct (frame-level, first-seen; 60.0% with optimal mapping) \u00b7 contact continuity 84.5%",
        expect_per_second=(42.4, 57.6, 0.0),
    ),
    # Published methods (methods/M0x.csv), no RFID, first-seen mapping. Frame-level
    # numbers in the title are hard-coded; expect_per_second = (correct, wrong, no ID)
    # is checked against the raster.
    "M01_idtrackerai_v6_firstseen": dict(
        label="idtracker.ai v6", short="idtracker.ai", **PUB_STYLE[0],
        stat="23.4% correct (frame-level, first-seen; 34.5% with optimal mapping) \u00b7 contact continuity 32.8%",
        expect_per_second=(22.1, 64.4, 13.4),   # 1100/1707 = 64.44% (43.6 + 20.9 rounds to 64.5)
    ),
    # Official TRex pipeline (background subtraction + tracking), methods/M02.csv.
    # Visual identification (auto_train) crashed, so tracking only.
    "M02_trex_official_firstseen": dict(
        label="TRex", qual="(tracking only; visual identification failed)", short="TRex", **PUB_STYLE[1],
        stat="21.9% correct (frame-level, first-seen; 41.1% with optimal mapping) \u00b7 contact continuity 36.9%",
        expect_per_second=(20.4, 71.1, 8.6), expect_counts=(348, 1213, 146),
    ),
    # Multi-animal DeepLabCut 3.0.2 (PyTorch, bottom-up ResNet-50 on our 8 keypoints,
    # auto_track n_tracks = 19), methods/M04.csv.
    "M04_dlc_multianimal_firstseen": dict(
        label="DeepLabCut 3 (multi-animal)", short="DLC", **PUB_STYLE[2],
        stat="16.5% correct (frame-level, first-seen; 40.9% with optimal mapping) \u00b7 contact continuity 45.8%",
        expect_per_second=(15.5, 77.3, 7.1), expect_counts=(265, 1320, 122),
    ),
    # Full SLEAP pipeline: sleap-nn 0.3.5 top-down (centroid + centered_instance) trained on
    # our 8 keypoints, tracker parameters as X03; methods/M03.csv. Purple like the other
    # published full pipelines (teal is SAM 2.1 only), with a fourth dash pattern (short dash).
    "M03_sleap_trained_firstseen": dict(
        label="SLEAP (full pipeline, trained)", short="SLEAP", color="#AA4499", ls=(0, (2.4, 1.2)), lw=0.8,
        stat="20.2% correct (frame-level, first-seen; 42.5% with optimal mapping) \u00b7 contact continuity 39.9%",
        expect_per_second=(19.6, 72.5, 7.9), expect_counts=(335, 1237, 135),
    ),
    # General-purpose video foundation models (Fig. S3). SAM 2.1: official
    # SAM2VideoPredictor (hiera_large), prompted once with the 16 YOLO26x boxes on frame 0,
    # no re-prompting; methods/M05.csv.
    "M05_sam21_v4prompt_firstseen": dict(
        label="SAM 2.1 (video predictor)", short="SAM 2.1", **PUB_STYLE[3],
        stat="33.6% correct (frame-level, first-seen; 41.9% with optimal mapping) \u00b7 contact continuity 42.8%",
        expect_per_second=(32.6, 32.0, 35.4), expect_counts=(556, 546, 605),
    ),
}
RASTER_MAIN = ["B03_v4_noRFID_firstseen", "B02_v4_rules_RFID"]          # top -> bottom

# Fig. D (main comparison; config names keep the FIGE_ prefix): four raster blocks + one summary with a line per method.
FIGE_RASTER = ["B02_v4_rules_RFID", "M01_idtrackerai_v6_firstseen", "M04_dlc_multianimal_firstseen",
               "M03_sleap_trained_firstseen"]
FIGE_STAT = {"B02_v4_rules_RFID":
             "87.9% correct (frame-level; 95% CI 84.0\u201391.9) \u00b7 contact continuity 91.5%"}
# summary-panel methods grouped by category: rows of (group title, [(run id, end label), ...]).
# All 12 curves are labelled directly at the right end (FIGE_LABELS); FIGE_KEY explains the colours.
FIGE_LEGEND = [
    [("Trackers on YOLO26x detections:", [
        ("X02_trex_v4det_firstseen", "TRex tracker\u2021"), ("G01_bytetrack_v4det_firstseen", "ByteTrack"),
        ("G03_ocsort_v4det_firstseen", "OC-SORT"), ("G02_botsort_v4det_firstseen", "BoT-SORT"),
        ("X03_sleap_tracker_v4det_firstseen", "SLEAP tracker")])],
    [("Published full pipelines:", [
        ("M01_idtrackerai_v6_firstseen", "idtracker.ai v6"), ("M02_trex_official_firstseen", "TRex\u2021"),
        ("M03_sleap_trained_firstseen", "SLEAP (full)"), ("M04_dlc_multianimal_firstseen", "DeepLabCut 3")]),
     ("General video model:", [("M05_sam21_v4prompt_firstseen", "SAM 2.1")])],
]
FIGE_DIRECT = ["B02_v4_rules_RFID", "B03_v4_noRFID_firstseen"]
FIGE_SUMMARY = [rid for row in FIGE_LEGEND for _, items in row for rid, _ in items] + FIGE_DIRECT[::-1]
FIGE_LABELS = {rid: lab for row in FIGE_LEGEND for _, items in row for rid, lab in items}
FIGE_LABELS.update({"B02_v4_rules_RFID": "Trumouse", "B03_v4_noRFID_firstseen": "No RFID"})
FIGE_KEY = [("#A8842C", "trackers on YOLO26x detections"), ("#AA4499", "published full pipelines"),
            ("#2E9E83", "general video model")]
FIGE_LW = {"B02_v4_rules_RFID": 1.6, "B03_v4_noRFID_firstseen": 1.0}   # every other line 0.7 pt
FIGE_NOTES = ["\u2021 TRex: visual identification failed (software error); tracking only."]

# Fig. S4 overview. Numbers come from the gold-standard evaluation (frame-level, % of
# gold-standard box-frames); they are hard-coded here and NOT recomputed from the CSVs.
# Row = (name, run id, optimal mapping, first-seen, contact continuity, gold-box coverage);
# None = not provided. Trumouse has no optimal-mapping value (identity comes from RFID).
# Coverage = matched_share, % of reference boxes matched at IoU >= 0.3.
# OVERVIEW_CI = 95% CI of the first-seen value (10-s block bootstrap, 24 blocks, 2,000 resamples).
OVERVIEW = [
    dict(group="Trumouse (YOLO26x + RFID rules)", color="#0072B2", rows=[
        ("Trumouse", "B02_v4_rules_RFID", None, 87.9, 91.5, 97.3)]),
    dict(group="Same YOLO26x tracker, no RFID", color="#3A3A3A", short="No RFID", rows=[
        ("YOLO26x tracker, no RFID", "B03_v4_noRFID_firstseen", 66.6, 51.4, 91.5, 97.3)]),
    dict(group="Trackers on YOLO26x detections", color="#A8842C", short="Trackers on YOLO26x", rows=[
        ("TRex tracker\u2020", "X02_trex_v4det_firstseen", 74.9, 58.5, 88.4, 96.0),
        ("ByteTrack", "G01_bytetrack_v4det_firstseen", 64.3, 52.3, 88.1, 96.4),
        ("BoT-SORT", "G02_botsort_v4det_firstseen", 57.8, 44.8, 84.0, 96.0),
        ("SLEAP tracker", "X03_sleap_tracker_v4det_firstseen", 60.0, 43.0, 84.5, 98.2),
        ("OC-SORT", "G03_ocsort_v4det_firstseen", 61.9, 41.5, 82.0, 93.1)]),
    dict(group="Published full pipelines (own detection)", color="#AA4499", short="Full pipelines", rows=[
        ("idtracker.ai v6", "M01_idtrackerai_v6_firstseen", 34.5, 23.4, 32.8, 67.4),
        ("TRex\u2020", "M02_trex_official_firstseen", 41.1, 21.9, 36.9, 62.7),
        ("SLEAP (full pipeline)", "M03_sleap_trained_firstseen", 42.5, 20.2, 39.9, 73.1),
        ("DeepLabCut 3", "M04_dlc_multianimal_firstseen", 40.9, 16.5, 45.8, 76.4)]),
    dict(group="General video model", color="#2E9E83", short="SAM 2.1", rows=[
        ("SAM 2.1", "M05_sam21_v4prompt_firstseen", 41.9, 33.6, 42.8, 59.0)]),
]
OVERVIEW_CI = {
    "B02_v4_rules_RFID": (84.0, 91.9), "B03_v4_noRFID_firstseen": (39.9, 64.2),
    "X02_trex_v4det_firstseen": (49.3, 68.3), "G01_bytetrack_v4det_firstseen": (41.2, 64.1),
    "G03_ocsort_v4det_firstseen": (29.8, 54.2), "X03_sleap_tracker_v4det_firstseen": (33.4, 53.5),
    "G02_botsort_v4det_firstseen": (33.8, 57.4), "M01_idtrackerai_v6_firstseen": (17.1, 30.7),
    "M02_trex_official_firstseen": (12.9, 32.2), "M03_sleap_trained_firstseen": (9.9, 32.1),
    "M04_dlc_multianimal_firstseen": (9.6, 24.5), "M05_sam21_v4prompt_firstseen": (24.4, 44.3),
}
OVERVIEW_TRUMOUSE = "B02_v4_rules_RFID"            # drawn with a solid capped CI bar
OVERVIEW_NOTE = "\u2020 TRex visual identification failed (software error); tracking only."
OVERVIEW_CI_NOTE = ("Bars: 95% CI of the first-seen value, 10-s block bootstrap (24 blocks, 2,000 resamples). "
                    "Group curves in b: median across the group's methods at each time point.")
# Supplementary Fig. S1 (trackers run on the same YOLO26x detections): raster blocks, and the lines of its summary panel
# Ordered by per-second correct, high to low. OC-SORT (G03) keeps its RUNS entry but is
# not drawn (space); it is reported in the text table only.
RASTER_S1 = ["X02_trex_v4det_firstseen", "G01_bytetrack_v4det_firstseen", "G02_botsort_v4det_firstseen",
             "X03_sleap_tracker_v4det_firstseen"]
SUMMARY_S1 = ["B02_v4_rules_RFID", "B03_v4_noRFID_firstseen"] + RASTER_S1
# Supplementary Fig. S2: published methods (append TRex, SLEAP, DLC, SAM run ids here)
RASTER_S2 = ["M01_idtrackerai_v6_firstseen", "M02_trex_official_firstseen", "M04_dlc_multianimal_firstseen",
             "M03_sleap_trained_firstseen"]
SUMMARY_S2 = ["B02_v4_rules_RFID", "B03_v4_noRFID_firstseen"] + RASTER_S2
S2_NOTES = [
    "idtracker.ai segments huddles as single blobs and covered 67% of gold-standard boxes; "
    "unmatched items are scored as errors. Self-reported accuracy (idtracker.ai): 90.26%.",
    "TRex visual identification (auto_train) crashed with a software error in this version; results reflect "
    "segmentation and frame-to-frame tracking only. Background subtraction covered 62.7% of gold-standard boxes.",
    "DeepLabCut tracklet stitching reconstructed only 14 of 19 tracks on this video (\u2264 14 boxes per frame); "
    "76.4% of gold-standard boxes matched. Its transformer re-ID did not improve results (17.3% first-seen; not shown).",
    "SLEAP (full pipeline): top-down model trained on our keypoints; detector misses animals in huddles "
    "(median 13 boxes per frame vs 16.4 for YOLO26x; 17 tracks built); 73.1% of gold-standard boxes matched.",
]
# Supplementary Fig. S3: general-purpose video segmentation / tracking models
RASTER_S3 = ["M05_sam21_v4prompt_firstseen"]
SUMMARY_S3 = ["B02_v4_rules_RFID", "B03_v4_noRFID_firstseen"] + RASTER_S3
S3_NOTES = [
    "Prompted once with YOLO26x boxes on frame 0 (16 mice; 3 never prompted), no re-prompting. Masks progressively "
    "collapse onto the same animals (~14 distinct objects in 0\u201330 s, ~10 after 30 s), leaving many mice "
    "without a mask (no ID). 59.0% of gold-standard boxes matched.",
]
S1_DAGGER_SUFFIX = " 3 tags without gold standard not shown."
S1_NOTES = [
    "Trackers run on the same YOLO26x detections (ByteTrack, BoT-SORT, SLEAP tracker on YOLO26x boxes and keypoints, "
    "TRex tracker on YOLO26x boxes); identity assigned once at first appearance (no RFID). "
    "TRex visual identification not applied (software error in auto_train). "
    "OC-SORT omitted for space (41.5% correct, frame-level, first-seen; 61.9% with optimal mapping).",
]
SUMMARY_WINDOW_S = 10     # centred rolling window of the summary panel
MIN_GOLD_S = 30.0         # mice with less gold-standard time than this are flagged with a dagger

# Display classes. The raw states stay separate in the CSV; wrong_other and
# lost_new_id are merged into one red class only here, at plot time.
# Validated with the dataviz skill's validate_palette.js (--mode light
# --pairs all): blue vs red CVD dE 26.9 / normal 35.4; all four classes worst
# CVD pair 13.4, normal 15.1. The two greys are intentionally achromatic.
CLASSES = {
    "correct": ("#56B4E9", "Correct"),
    "wrong":   ("#CC3311", "Wrong identity (another mouse's ID or a new track ID)"),
    "no_id":   ("#8C8C8C", "No ID assigned"),
    "no_gold": ("#EFEFEF", "No gold standard (huddle or out of view)"),
}
STATE_CLASS = {"correct": "correct", "wrong_other": "wrong", "lost_new_id": "wrong",
               "no_id": "no_id", "no_gold": "no_gold"}
C_OK, C_BAD, C_NOID = CLASSES["correct"][0], CLASSES["wrong"][0], CLASSES["no_id"][0]
INK, INK2, INK3 = "#1A1A1A", "#5A5A5A", "#9A9A9A"
RESCUE = "#009E73"

# Alluvial data: tracker outcome x final tag, one entry per system (None = skip).
# All panels share one scale (mm per crossing), so ribbon widths are comparable.
TRACKER_ORDER = ["Correct", "Broken", "Swapped", "Wrong join"]
FINAL_ORDER = ["Consistent", "Undetermined", "Inconsistent"]
ALLUVIAL: dict[str, dict | None] = {
    "ours": dict(
        label="Trumouse (tracker + RFID)",
        table={
            "Correct":    [501, 37, 22],
            "Broken":     [10, 19, 3],
            "Swapped":    [0, 4, 13],
            "Wrong join": [0, 0, 3],
        },
    ),
    "previous": dict(
        label="Previous release",
        table={
            "Correct":    [468, 43, 25],
            "Broken":     [30, 8, 10],
            "Swapped":    [1, 4, 16],
            "Wrong join": [1, 3, 3],
        },
    ),
}
ALLUVIAL_ORDER = ["ours"]   # left -> right; add "previous" to draw it next to ours

# Counts for the 4-min window (NUMBERS.md). Retro / first-assignment totals are
# cross-checked against system_corrections_vs_gold.csv at run time.
COUNTS = dict(
    contacts=155, huddles3=40, huddles45=18, breaks=42, crossings=612,
    id_events=[
        # name, total, (correct, wrong) or None, note
        ("RFID-driven re-assignments", 9, (5, 1), "6 checkable: 5 correct, 1 wrong"),
        ("First tag assignments", 32, (11, 7),
         "18 checkable: 11 correct, 7 wrong (2 episodes)"),
        ("Re-linked after track break", 21, None, None),
        ("Reset to unknown (duplicate tag)", 6, None, None),
        ("Swap requests rejected", 71, None, None),
    ],
)
OFFICIAL = dict(frame_weighted=87.9, median=92.5)

MM = 1 / 25.4
W1, W2 = 89.0, 183.0
FORMATS = ("png", "pdf")      # set by --formats
MIN_WIDTH_PX = 0              # set by --min-width-px
ALLOWED_FORMATS = ("png", "pdf", "svg")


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


def setup_style() -> None:
    """Matplotlib settings shared by all figures (fonts, sizes, line widths)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6, "axes.labelsize": 6.5, "axes.titlesize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.35, "xtick.major.size": 2.2, "xtick.minor.size": 1.3,
        "ytick.major.size": 2.2, "lines.linewidth": 0.75,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "path",                      # SVG text as outlines: no dependence on installed fonts
        "figure.dpi": 150, "savefig.dpi": 300, "figure.facecolor": "white",
    })


class Sheet:
    """A figure addressed in millimetres, origin top-left."""

    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))
        self.cv = self.fig.add_axes([0, 0, 1, 1], zorder=5)   # free-drawing canvas
        self.cv.set_xlim(0, w)
        self.cv.set_ylim(h, 0)
        self.cv.axis("off")
        self.cv.patch.set_alpha(0)

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault("va", "center")
        return self.cv.text(x, y, s, **kw)

    def width(self, s, **kw) -> float:
        t = self.cv.text(0, 0, s, **kw)
        bb = t.get_window_extent(self.fig.canvas.get_renderer())
        t.remove()
        return bb.width / self.fig.dpi * 25.4

    def letter(self, x, y, ch):
        self.text(x, y, ch, fontsize=8, fontweight="bold", ha="left", va="center")

    def legend_row(self, x, y, items, fontsize=6, gap=3.2, color=INK):
        """Flow legend items left to right. item = (kind, style, label)."""
        for kind, st, label in items:
            if kind == "title":
                self.text(x, y, label, fontsize=fontsize, color=INK2, ha="left")
                x += self.width(label, fontsize=fontsize) + 1.6
                continue
            if kind == "patch":
                self.cv.add_patch(Rectangle((x, y - 1.05), 3.0, 2.1, fc=st["fc"],
                                            ec=st.get("ec", "none"), lw=0.3))
                x += 3.0
            elif kind == "marker":
                self.cv.plot([x + 1.0], [y], **st)
                x += 2.0
            elif kind == "line":
                ln = st.get("length", 4.0)
                self.cv.plot([x, x + ln], [y, y], **{k: v for k, v in st.items() if k != "length"})
                x += ln
            elif kind == "errdot":
                self.cv.plot([x, x + 4.0], [y, y], color=st["color"], lw=0.75)
                self.cv.plot([x + 2.0], [y], marker="o", ms=3.2, mfc=st["color"], mec=st["color"], mew=0.6, ls="")
                x += 4.0
            x += 0.9
            self.text(x, y, label, fontsize=fontsize, color=color, ha="left")
            x += self.width(label, fontsize=fontsize) + gap
        return x - gap

    def save(self, out_dir: Path, stem: str, png_dpi: int = 300) -> list[Path]:
        """Write the sheet in every format of FORMATS; png_dpi is the base PNG resolution (--min-width-px can only raise it)."""
        paths = []
        dpi = png_dpi_for(self.fig.get_figwidth(), png_dpi, MIN_WIDTH_PX)
        for ext in FORMATS:
            p = out_dir / f"{stem}.{ext}"
            self.fig.savefig(p, dpi=dpi if ext == "png" else 300, **({"metadata": {"Date": None}} if ext == "svg" else {}))
            paths.append(p)
        plt.close(self.fig)
        return paths


# ----------------------------------------------------------------------------
# Fig A / S: identity raster
# ----------------------------------------------------------------------------
EVENT_STYLE = {
    "correct": dict(marker="v", ms=3.4, mfc=INK, mec=INK, mew=0.6, ls=""),
    "wrong":   dict(marker="X", ms=3.6, mfc=C_BAD, mec=C_BAD, mew=0.3, ls=""),
    "no gold": dict(marker="v", ms=3.4, mfc="white", mec=INK, mew=0.6, ls=""),
}
EVENT_LABEL = {"correct": "correct", "wrong": "wrong", "no gold": "not checkable"}


def row_table(d: pd.DataFrame) -> pd.DataFrame:
    """Per row: seconds with gold, correct seconds, % correct (per-second majority basis)."""
    g = d.assign(gold=d.state != "no_gold", ok=d.state == "correct")
    t = g.groupby(["row_order", "alias", "tag"], as_index=False).agg(gold_s=("gold", "sum"), correct_s=("ok", "sum"))
    t["pct"] = np.where(t.gold_s > 0, 100 * t.correct_s / t.gold_s.where(t.gold_s > 0, 1), np.nan)
    return t.sort_values("row_order").reset_index(drop=True)


def rolling_correct(d: pd.DataFrame, window: int):
    """Pooled share of gold-standard mouse-seconds that are correct, in a centred
    window [t - w/2, t + w/2) around each time t = 0..240 (truncated at the ends)."""
    g = d.assign(gold=d.state != "no_gold", ok=d.state == "correct").groupby("second")[["gold", "ok"]].sum()
    g = g.reindex(range(240), fill_value=0)
    cg, co = np.r_[0, g.gold.cumsum()], np.r_[0, g.ok.cumsum()]
    t = np.arange(0, 241)
    lo, hi = np.clip(t - window // 2, 0, 240), np.clip(t + window - window // 2, 0, 240)
    den = cg[hi] - cg[lo]
    return t, np.where(den > 0, 100 * (co[hi] - co[lo]) / np.maximum(den, 1), np.nan), g.gold.to_numpy()


def draw_raster(ax, d: pd.DataFrame, show_x: bool) -> int:
    """One run's identity raster: one row per mouse ("alias · tag"), one coloured cell per second. Returns the number of rows."""
    rows = (d[["row_order", "alias", "tag"]].drop_duplicates().sort_values("row_order"))
    n = len(rows)
    has_gold = d[d.state != "no_gold"].row_order.unique()
    for i, r in enumerate(rows.itertuples()):
        s = d[d.row_order == r.row_order].sort_values("second")
        sec, st = s.second.to_numpy(), s.state.map(STATE_CLASS).to_numpy()
        cut = np.flatnonzero(np.r_[True, (st[1:] != st[:-1]) | (np.diff(sec) != 1)])
        ends = np.r_[cut[1:], len(st)]
        ax.broken_barh([(sec[a], sec[b - 1] + 1 - sec[a]) for a, b in zip(cut, ends)], (i, 1),
                       facecolors=[CLASSES[st[a]][0] for a in cut], linewidth=0, antialiased=False)
    for i in range(1, n):
        ax.axhline(i, color="white", lw=0.45, zorder=3)
    n_gold = sum(r in has_gold for r in rows.row_order)
    if n_gold < n:
        ax.axhline(n_gold, color=INK3, lw=0.4, zorder=4)
        ax.text(120, (n_gold + n) / 2, "no gold standard for these tags in this window",
                ha="center", va="center", fontsize=5.5, color=INK3, style="italic", zorder=4)
    ax.set_xlim(0, 240)
    ax.set_ylim(n, 0)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels([f"{r.alias} \u00b7 {r.tag}" for r in rows.itertuples()], fontsize=5.5)
    for lab, ro in zip(ax.get_yticklabels(), rows.row_order):
        if ro not in has_gold:
            lab.set_color(INK3)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xticks(np.arange(0, 241, 30))
    ax.set_xticks(np.arange(0, 241, 10), minor=True)
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    if show_x:
        ax.set_xlabel("Time (s)", labelpad=1.5)
    else:
        ax.tick_params(axis="x", labelbottom=False)
    return n


def fig_raster(raster: pd.DataFrame, events: pd.DataFrame, run_ids: list[str], out_dir: Path, stem: str,
               gold_seconds: dict[str, float] | None = None, summary_ids: list[str] | None = None,
               note: str | list[str] | None = None, col_w: float = 9.5, sum_h: float = 20.0, label_dx: float = 1.0,
               row_h: float = 2.45, drop_no_gold: bool = False, dagger_suffix: str = "",
               gap: float = 3.5, note_pitch: float = 3.0, show_events: bool = True,
               stat_override: dict[str, str] | None = None, summary_lw: dict[str, float] | None = None,
               default_lw: float | None = None, summary_legend: list | None = None,
               direct_ids: list[str] | None = None, png_dpi: int = 300,
               summary_key: list | None = None, direct_labels: dict[str, str] | None = None,
               label_pitch: float = 2.4, big_label_ids: tuple = (), annot_leaders: bool = False):
    """Raster blocks for run_ids (one per method) plus a summary panel with one rolling-accuracy line per run in summary_ids.
    Used for Fig. A, D, S1, S2 and S3.
    gold_seconds: tag -> frame-level gold-standard seconds (per-mouse table), used for the
    < MIN_GOLD_S flag so it matches Fig C; tags missing from it fall back to the raster's
    per-row gold seconds."""
    gold_seconds = gold_seconds or {}
    run_ids = [r for r in run_ids if r in set(raster.run)]
    summary_ids = [r for r in (summary_ids or run_ids) if r in set(raster.run)]
    raster = raster[raster.run.isin(set(run_ids) | set(summary_ids))]
    notes = [note] if isinstance(note, str) else list(note or [])
    if notes:                                     # word-wrap each note to the footnote width
        tmp, wrapped = Sheet(W2, 10), []
        tmp.fig.set_dpi(300)                      # measure at the output dpi (hinting changes widths)
        for n_ in notes:
            line = ""
            for word in n_.split():
                trial = f"{line} {word}".strip()
                if line and tmp.width(trial, fontsize=5.5) > W2 - 19.0 - 5.0:
                    wrapped.append(line); line = word
                else:
                    line = trial
            wrapped.append(line)
        plt.close(tmp.fig)
        notes = wrapped
    L, R = 19.0, 2.5
    raster_all = raster                           # summary panel always uses every row
    if drop_no_gold:                              # hide rows (tags) that never have gold standard
        keep = raster[raster.state != "no_gold"].groupby("run").row_order.unique()
        raster = raster[[ro in keep.get(run, ()) for run, ro in zip(raster.run, raster.row_order)]]
    title_h, rug_h, top, bottom = 5.0, 3.6, 7.5, 12.5 + note_pitch * len(notes)
    has_ev = show_events and any(RUNS[r].get("events") for r in run_ids)
    if not has_ev:
        top -= 3.2                                # no second legend row
    leg_h = 3.0 * len(summary_legend) + 0.8 if summary_legend else 0.0
    if summary_key:
        leg_h += 3.8
    sum_title_h, n_h = 5.0, 4.5
    n_rows = raster.groupby("run").row_order.nunique()
    H = top + bottom + gap * len(run_ids) + sum_title_h + leg_h + sum_h + 1.5 + n_h
    for rid in run_ids:
        H += title_h + n_rows[rid] * row_h + (rug_h if show_events and RUNS[rid].get("events") else 0)
    sh = Sheet(W2, H)
    pw = W2 - L - R - col_w
    xr = L + pw                                   # right edge of the time axis

    present = set(raster[raster.run.isin(run_ids)].state.map(STATE_CLASS))
    items = [("patch", dict(fc=c, ec=INK3 if k == "no_gold" else "none"), lab)
             for k, (c, lab) in CLASSES.items() if k in present]
    sh.legend_row(L, 3.4, items, gap=2.6)
    if has_ev:
        ev_items = [("title", None, "RFID-driven re-assignment:")] + [
            ("marker", EVENT_STYLE[v], EVENT_LABEL[v]) for v in ("correct", "wrong", "no gold")]
        sh.legend_row(L, 6.6, ev_items, gap=2.2)

    tables = {}
    per_second = {}
    any_short = False
    y = top + 1.0
    for k, rid in enumerate(run_ids):
        cfg, d = RUNS[rid], raster[raster.run == rid]
        ty = y + title_h / 2 - 0.3
        sh.letter(1.5, ty, "abcdefgh"[k])
        sh.text(L, ty, cfg["label"], fontsize=7, fontweight="bold", ha="left")
        if cfg.get("qual"):
            sh.text(L + sh.width(cfg["label"], fontsize=7, fontweight="bold") + 1.2, ty + 0.1, cfg["qual"],
                    fontsize=6, color=INK2, ha="left")
        gold = d[d.state != "no_gold"]
        cls = gold.state.map(STATE_CLASS)
        ps = dict(correct=100 * cls.eq("correct").mean(), wrong=100 * cls.eq("wrong").mean(),
                  no_id=100 * cls.eq("no_id").mean())
        exp = cfg.get("expect_per_second")
        if exp and any(abs(ps[k] - e) > 0.051 for k, e in zip(("correct", "wrong", "no_id"), exp)):
            raise SystemExit(f"{rid}: per-second shares {ps} differ from expected {exp}")
        counts = tuple(int(cls.eq(k).sum()) for k in ("correct", "wrong", "no_id"))
        if cfg.get("expect_counts") and counts != tuple(cfg["expect_counts"]):
            raise SystemExit(f"{rid}: per-second counts {counts} differ from expected {cfg['expect_counts']}")
        ps["counts"] = counts
        per_second[rid] = ps
        sh.text(xr, ty, (stat_override or {}).get(rid, cfg["stat"]).format(**ps), fontsize=6.5, ha="right")
        y += title_h
        if show_events and cfg.get("events"):
            rug = sh.axes(L, y, pw, rug_h)
            rug.set_xlim(0, 240); rug.set_ylim(0, 1); rug.axis("off")
            rug.axhline(0.12, color=INK3, lw=0.35)
            for v, st in EVENT_STYLE.items():
                e = events[events.verdict == v]
                rug.plot(e.t, np.full(len(e), 0.55), clip_on=False, zorder=5, **st)
            sh.text(L - 1.2, y + rug_h * 0.45, "Re-assignments", fontsize=5.5, color=INK2, ha="right")
            y += rug_h
        h = n_rows[rid] * row_h
        ax = sh.axes(L, y, pw, h)
        draw_raster(ax, d, show_x=False)
        # per-row % correct column (per-second majority basis)
        tab = tables[rid] = row_table(d)
        sh.text(W2 - R, y - 1.6, "% correct", fontsize=5.5, color=INK2, ha="right")
        for i, r in enumerate(tab.itertuples()):
            txt = "\u2013" if np.isnan(r.pct) else f"{r.pct:.0f}"
            short = (not np.isnan(r.pct)) and gold_seconds.get(r.tag, r.gold_s) < MIN_GOLD_S
            any_short |= short
            sh.text(W2 - R - 1.5, y + (i + 0.5) * row_h, txt, fontsize=5.5, ha="right",
                    color=INK3 if (np.isnan(r.pct) or short) else INK)
            if short:
                sh.text(W2 - R - 1.4, y + (i + 0.5) * row_h - 0.3, "\u2020", fontsize=5.5, ha="left", color=INK3)
        y += h + gap

    # summary: share of gold-standard mice with the correct identity, one line per run
    ty = y + sum_title_h / 2 - 0.3
    sh.letter(1.5, ty, "abcdefgh"[len(run_ids)])
    sh.text(L, ty, "Mice with correct identity", fontsize=7, fontweight="bold", ha="left")
    sh.text(xr, ty, f"share of mice with gold standard, {SUMMARY_WINDOW_S}-s centred rolling window",
            fontsize=6, color=INK2, ha="right")
    y += sum_title_h

    def line_style(rid):
        c = RUNS[rid]
        lw = (summary_lw or {}).get(rid, default_lw if default_lw is not None else c.get("lw", 0.9))
        return dict(color=c["color"], lw=lw, ls=c.get("ls", "-"))

    for i, row in enumerate(summary_legend or []):  # legend grouped by category
        items = []
        for gtitle, entries in row:
            items.append(("title", None, gtitle))
            items += [("line", dict(length=7.0, **line_style(rid)), lab) for rid, lab in entries
                      if rid in summary_ids]
        sh.legend_row(L, y + 1.6 + 3.0 * i, items, fontsize=5.5, gap=2.4)
    if summary_key:                                 # one-line colour key
        sh.legend_row(L, y + leg_h - 2.2, [("line", dict(color=c_, lw=1.4, length=5.0), lab_)
                                           for c_, lab_ in summary_key], fontsize=5.5, gap=3.2, color=INK2)
    y += leg_h
    ax = sh.axes(L, y, pw, sum_h)
    ends = []
    n_gold = None
    for rid in summary_ids:
        t, pct, n_gold = rolling_correct(raster_all[raster_all.run == rid], SUMMARY_WINDOW_S)
        c = RUNS[rid]
        ax.plot(t, pct, **line_style(rid), solid_capstyle="round", zorder=4 if c.get("events") else 3)
        last = pct[~np.isnan(pct)][-1]
        if direct_ids is None or rid in direct_ids:
            ends.append([last, rid])
            if annot_leaders:                       # end dot anchoring the label leader
                ax.plot([240], [last], marker="o", ms=1.6, mfc=c["color"], mec=c["color"], mew=0, ls="",
                        clip_on=False, zorder=6)
    ax.set_xlim(0, 240); ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "", "50", "", "100"])
    for v in (25, 50, 75, 100):
        ax.axhline(v, color="#E8E8E8", lw=0.3, zorder=0)
    ax.set_ylabel("Correct (%)", labelpad=2)
    ax.set_xticks(np.arange(0, 241, 30)); ax.set_xticks(np.arange(0, 241, 10), minor=True)
    ax.tick_params(axis="x", labelbottom=False)
    # direct labels at the right end, nudged apart if they would collide
    ends.sort(key=lambda e: -e[0])
    y_true = [y + sum_h * (1 - e[0] / 103) for e in ends]
    ys = list(y_true)
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + label_pitch)
    if ys[-1] > y + sum_h - 0.5:                   # ran past the axis: push the stack back up
        ys[-1] = y + sum_h - 0.5
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - label_pitch)
    label_order = []
    for yy, yt, (_, rid) in zip(ys, y_true, ends):
        c = RUNS[rid]
        label_order.append(((direct_labels or {}).get(rid, c["short"]), round(float(yy - y), 2)))
        if annot_leaders:                           # thin annotation leader: stub, diagonal, stub
            x0, x3 = xr + 1.0, xr + label_dx - 0.4
            sh.cv.plot([x0, x0 + 0.8, x3 - 0.9, x3], [yt, yt, yy, yy], color=c["color"], lw=0.35, alpha=0.5,
                       solid_capstyle="butt", solid_joinstyle="round")
        elif label_dx > 1.5:                        # leader in the line's own style
            sh.cv.plot([xr + 0.3, xr + label_dx - 0.4], [yt, yy], **line_style(rid), solid_capstyle="butt")
        sh.text(xr + label_dx, yy, (direct_labels or {}).get(rid, c["short"]),
                fontsize=6.5 if rid in big_label_ids else 5.5, color=c["color"], ha="left", fontweight="bold")
    if direct_labels:
        print(f"{stem}: end labels top to bottom (mm below axis top):", label_order)
    y += sum_h + 1.5
    # number of mice with gold standard per second (own small axis, not a twin)
    axn = sh.axes(L, y, pw, n_h)
    axn.fill_between(np.arange(0, 241), np.r_[n_gold, n_gold[-1]], step="post", color="#CFCFCF", lw=0)
    nmax = int(n_gold.max())
    axn.set_xlim(0, 240); axn.set_ylim(0, nmax * 1.05)
    axn.set_yticks([0, nmax])
    axn.set_xticks(np.arange(0, 241, 30)); axn.set_xticks(np.arange(0, 241, 10), minor=True)
    axn.set_xlabel("Time (s)", labelpad=1.5)
    sh.text(xr + 1.0, y + n_h / 2, "mice with\ngold (n)", fontsize=5.5, color=INK2, ha="left", linespacing=1.0)
    fy = H - 2.4 - note_pitch * len(notes)
    if any_short:
        sh.text(L, fy, f"\u2020 < {MIN_GOLD_S:.0f} s of gold-standard data; not interpreted"
                + (f".{dagger_suffix}" if dagger_suffix else ""),
                fontsize=5.5, color=INK2, ha="left")
    for i, line in enumerate(notes):
        sh.text(L, fy + note_pitch * (i + 1), line, fontsize=5.5, color=INK2, ha="left")
    return sh.save(out_dir, stem, png_dpi=png_dpi), tables, per_second


# ----------------------------------------------------------------------------
# Fig B: alluvial + counts
# ----------------------------------------------------------------------------
FINAL_COLOR = {"Consistent": C_OK, "Undetermined": C_NOID, "Inconsistent": C_BAD}


def ribbon(cv, x0, x1, a0, a1, b0, b1, **kw):
    """Band from (x0, a0..a1) to (x1, b0..b1) with horizontal tangents."""
    xm = (x0 + x1) / 2
    verts = [(x0, a0), (xm, a0), (xm, b0), (x1, b0), (x1, b1), (xm, b1), (xm, a1), (x0, a1), (x0, a0)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    cv.add_patch(PathPatch(MPath(verts, codes), **kw))


def draw_alluvial(sh: Sheet, x, y, w, h, spec: dict, show_note=True):
    """Alluvial diagram: mice crossing a contact -> tracker outcome -> final RFID tag. Returns the totals."""
    cv = sh.cv
    tab = np.array([spec["table"][t] for t in TRACKER_ORDER], float)
    total = tab.sum()
    node_w, gap_mid, gap_fin = 1.6, 4.4, 4.4
    head = 8.5
    label_r = 21.0                                    # room for right-hand labels
    xs = [x + 1.0, x + (w - label_r) * 0.50, x + w - label_r]
    body = h - head
    scale = (body - gap_mid * (len(TRACKER_ORDER) - 1)) / total

    def stack(vals, gap, y0):
        out, yy = [], y0
        for v in vals:
            out.append((yy, yy + v * scale)); yy += v * scale + gap
        return out

    y0 = y + head
    mid = stack(tab.sum(1), gap_mid, y0)
    fin_h = total * scale + gap_fin * (len(FINAL_ORDER) - 1)
    fin = stack(tab.sum(0), gap_fin, y0 + (body - fin_h) / 2)
    src_top = y0 + (body - total * scale) / 2
    src = (src_top, src_top + total * scale)

    for xx, t in zip(xs, ["Mice crossing a contact", "Tracker outcome", "Final RFID tag"]):
        sh.text(xx, y + 3.0, t, fontsize=6, color=INK2, ha="left", va="baseline")

    # source -> tracker outcome
    yy = src[0]
    for (m0, m1), v in zip(mid, tab.sum(1)):
        ribbon(cv, xs[0] + node_w, xs[1], yy, yy + v * scale, m0, m1, fc="#D9D9D9", ec="#D9D9D9", lw=0.25)
        yy += v * scale
    # tracker outcome -> final tag
    fin_cur = [f[0] for f in fin]
    rescued_geom = None
    for i, t in enumerate(TRACKER_ORDER):
        yy = mid[i][0]
        for j, f in enumerate(FINAL_ORDER):
            v = tab[i, j]
            if v == 0:
                continue
            rescued = (t != "Correct" and f == "Consistent")
            col = RESCUE if rescued else FINAL_COLOR[f]
            ribbon(cv, xs[1] + node_w, xs[2], yy, yy + v * scale, fin_cur[j], fin_cur[j] + v * scale,
                   fc=col, ec=col, lw=0.6 if rescued else 0.25, alpha=1.0 if rescued else 0.5,
                   zorder=4 if rescued else 2)
            if rescued and (rescued_geom is None or v > rescued_v):
                rescued_v = v
                rescued_geom = ((xs[1] + node_w + xs[2]) / 2, (yy + fin_cur[j]) / 2 + v * scale / 2)
            yy += v * scale; fin_cur[j] += v * scale
    # nodes
    cv.add_patch(Rectangle((xs[0], src[0]), node_w, src[1] - src[0], fc=INK2, ec="none", zorder=6))
    sh.text(xs[0] + node_w + 1.2, (src[0] + src[1]) / 2, f"{int(total)}\ncrossings", fontsize=6.5, ha="left",
            linespacing=1.1, zorder=7)
    for (m0, m1), t, v in zip(mid, TRACKER_ORDER, tab.sum(1)):
        cv.add_patch(Rectangle((xs[1], m0), node_w, max(m1 - m0, 0.18), fc=INK2, ec="none", zorder=6))
        cnt = f"{int(v)} ({v / total:.1%})"
        xr = xs[1] + node_w
        sh.text(xr, m0 - 1.6, cnt, fontsize=6, color=INK2, ha="right", zorder=7)
        sh.text(xr - sh.width(cnt, fontsize=6) - 1.0, m0 - 1.6, t, fontsize=6.5, fontweight="bold",
                ha="right", zorder=7)
    for (f0, f1), f, v in zip(fin, FINAL_ORDER, tab.sum(0)):
        cv.add_patch(Rectangle((xs[2], f0), node_w, f1 - f0, fc=FINAL_COLOR[f], ec="none", zorder=6))
        sh.text(xs[2] + node_w + 1.3, (f0 + f1) / 2 - 1.25, f, fontsize=6.5, fontweight="bold", ha="left")
        sh.text(xs[2] + node_w + 1.3, (f0 + f1) / 2 + 1.25, f"{int(v)} ({v / total:.1%})", fontsize=6,
                color=INK2, ha="left")
    # rescue annotation
    n_err = int(tab[1:].sum()); n_res = int(tab[1:, 0].sum())
    if show_note and n_res:
        ny = y + h + 3.2
        cv.add_patch(Rectangle((xs[1], ny - 1.05), 3.0, 2.1, fc=RESCUE, ec="none"))
        sh.text(xs[1] + 4.0, ny, f"RFID rescued {n_res} of {n_err} tracker errors ({n_res / n_err:.0%})",
                fontsize=6.5, fontweight="bold", color=INK, ha="left")
    return dict(total=int(total), n_err=n_err, n_res=n_res)


def draw_counts(sh: Sheet, x, y, w, counts: dict, horizontal=False):
    """Event counts of the 4-min window: number tiles plus one labelled bar per kind of identity event."""
    cv = sh.cv
    c_ok, c_bad, c_nc, c_plain = C_OK, C_BAD, "#DADADA", "#ABABAB"
    # block 1: number tiles
    sh.text(x, y + 2.4, "Events in the 4-min window", fontsize=6.5, fontweight="bold", ha="left")
    w1 = w if not horizontal else w * 0.31
    tiles = [(counts["contacts"], "contacts"), (counts["breaks"], "track breaks"),
             (counts["crossings"], "mouse crossings")]
    tw = w1 / 3
    for i, (n, lab) in enumerate(tiles):
        sh.text(x + i * tw, y + 8.6, f"{n}", fontsize=11, fontweight="bold", ha="left")
        sh.text(x + i * tw, y + 12.6, lab, fontsize=6, color=INK2, ha="left")
    sh.text(x, y + 16.6, f"incl. {counts['huddles3']} huddles of ≥ 3 mice ({counts['huddles45']} with 4–5 mice)",
            fontsize=5.5, color=INK2, ha="left")
    # block 2: identity events as labelled meters
    if horizontal:
        bx, by, bw = x + w * 0.36, y, w * 0.64
    else:
        bx, by, bw = x, y + 23.0, w
        cv.plot([x, x + w], [y + 20.2, y + 20.2], color="#D0D0D0", lw=0.35)
    sh.text(bx, by + 2.4, "Identity events logged by the system", fontsize=6.5, fontweight="bold", ha="left")
    sh.legend_row(bx, by + 6.6, [("patch", dict(fc=c_ok), "correct"), ("patch", dict(fc=c_bad), "wrong"),
                                 ("patch", dict(fc=c_nc), "not checkable"),
                                 ("patch", dict(fc=c_plain), "no tag involved")], fontsize=5.5, gap=2.0, color=INK2)
    vmax = max(e[1] for e in counts["id_events"])
    bar_h = 1.7
    evs = counts["id_events"]
    if horizontal:
        cw = (bw - 7.0) / 2
        cols = [(bx, cw, evs[:2]), (bx + cw + 7.0, cw, evs[2:])]
    else:
        cols = [(bx, bw, evs)]
    y_end = by
    for cx, cw, col in cols:
        yy = by + 11.6
        for name, n, chk, note in col:
            sh.text(cx, yy, name, fontsize=6, ha="left")
            sh.text(cx + cw, yy, f"{n}", fontsize=6.5, fontweight="bold", ha="right")
            segs = [(n, c_plain)] if chk is None else [(chk[0], c_ok), (chk[1], c_bad), (n - sum(chk), c_nc)]
            xx = cx
            cv.add_patch(Rectangle((cx, yy + 1.7), cw, bar_h, fc="#F4F4F4", ec="none"))
            for v, colr in segs:
                ww = v / vmax * cw
                cv.add_patch(Rectangle((xx, yy + 1.7), ww, bar_h, fc=colr, ec="white", lw=0.4))
                xx += ww
            if note:
                sh.text(cx, yy + 5.2, note, fontsize=5.5, color=INK2, ha="left")
                yy += 2.6
            yy += 6.6
        y_end = max(y_end, yy)
    return y_end


def fig_alluvial(out_dir: Path, stem: str):
    """Fig. B: what happens to identity across contacts (alluvial) + event counts."""
    specs = [ALLUVIAL[k] for k in ALLUVIAL_ORDER if ALLUVIAL.get(k)]
    info = []
    if len(specs) == 1:
        H, aw = 82.0, 100.0
        sh = Sheet(W2, H)
        sh.letter(1.5, 3.2, "a")
        sh.text(6.0, 3.2, f"Identity across contacts — {specs[0]['label']}", fontsize=7, fontweight="bold", ha="left")
        info.append(draw_alluvial(sh, 6.0, 6.0, aw, H - 14.0, specs[0]))
        cx = 6.0 + aw + 9.0
        sh.letter(cx - 4.5, 3.2, "b")
        draw_counts(sh, cx, 0.8, W2 - cx - 3.0, COUNTS)
    else:
        ah = 67.0
        note_h = 7.0
        H = 6.0 + ah + note_h + 5.0 + 34.0
        sh = Sheet(W2, H)
        aw = (W2 - 6.0 - 3.0 - 6.0) / 2
        for k, sp in enumerate(specs[:2]):
            x = 6.0 + k * (aw + 6.0)
            sh.letter(x - 4.5, 3.2, "ab"[k])
            sh.text(x, 3.2, sp["label"], fontsize=7, fontweight="bold", ha="left")
            info.append(draw_alluvial(sh, x, 6.0, aw, ah, sp))
        cy = 6.0 + ah + note_h + 5.0
        sh.cv.plot([6.0, W2 - 3.0], [cy - 2.5, cy - 2.5], color="#D0D0D0", lw=0.35)
        sh.letter(1.5, cy + 2.4, "c")
        draw_counts(sh, 6.0, cy, W2 - 9.0, COUNTS, horizontal=True)
    return sh.save(out_dir, stem), info


# ----------------------------------------------------------------------------
# Fig C: per-mouse accuracy
# ----------------------------------------------------------------------------
def fig_per_mouse(pm: pd.DataFrame, out_dir: Path, stem: str, min_seconds=30.0):
    """Fig. C: frame-level identity accuracy per mouse with 95 % CI."""
    new = pm[pm.run == "new"].sort_values("correct", ascending=False).reset_index(drop=True)
    n = len(new)
    row_h, top, bottom, L, R = 3.5, 13.5, 12.0, 27.0, 3.5
    H = top + n * row_h + bottom
    sh = Sheet(W1, H)
    ax = sh.axes(L, top, W1 - L - R, n * row_h)
    c_new = "#0072B2"
    yv = np.arange(n)
    for i in yv:
        ax.axhline(i, color="#EBEBEB", lw=0.3, zorder=0)
    fw, med = OFFICIAL["frame_weighted"], OFFICIAL["median"]
    ax.axvline(fw, color=INK, lw=0.5, ls=(0, (4, 2)), zorder=1)
    ax.axvline(med, color=INK2, lw=0.5, ls=(0, (1, 1.6)), zorder=1)
    ax.hlines(yv, new.ci_lo * 100, new.ci_hi * 100, color=c_new, lw=0.75, zorder=2)
    ax.plot(new.correct * 100, yv, ls="", marker="o", ms=3.2, mfc=c_new, mec=c_new, mew=0.5, zorder=3)
    ax.set_xlim(-2, 102); ax.set_ylim(n - 0.4, -0.6)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticks(np.arange(0, 101, 5), minor=True)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Frames with correct identity (%)", labelpad=1.5)
    # label columns
    x_alias, x_tag, x_sec = 3.0, 10.5, L - 3.2
    hy = top - 2.2
    for xx, t, ha in ((x_alias, "Mouse", "left"), (x_tag, "Tag", "left"), (x_sec, "Gold (s)", "right")):
        sh.text(xx, hy, t, fontsize=5.5, color=INK3, ha=ha)
    any_short = False
    for i, r in enumerate(new.itertuples()):
        y = top + (i + 0.6) / (n + 0.2) * n * row_h
        short = r.seconds < min_seconds
        any_short |= short
        sh.text(x_alias, y, r.alias, fontsize=6, ha="left")
        sh.text(x_tag, y, str(r.tag), fontsize=6, ha="left")
        sh.text(x_sec, y, f"{r.seconds:.1f}", fontsize=6, ha="right")
        if short:
            sh.text(x_sec + 0.3, y - 0.5, "†", fontsize=6, ha="left")
    sh.legend_row(3.0, 3.2, [("errdot", dict(color=c_new), "Trumouse (tracker + RFID), 95% CI")], gap=2.6)
    sh.legend_row(3.0, 6.6, [("line", dict(color=INK, lw=0.5, ls=(0, (4, 2))), f"Frame-weighted mean {fw:.1f}%"),
                             ("line", dict(color=INK2, lw=0.5, ls=(0, (1, 1.6))), f"Median {med:.1f}%")], gap=2.6)
    if any_short:
        sh.text(3.0, H - 2.6, f"† < {min_seconds:.0f} s of gold-standard data; CI unreliable",
                fontsize=5.5, color=INK2, ha="left")
    return sh.save(out_dir, stem)


# ----------------------------------------------------------------------------
# Fig S4: method overview
# ----------------------------------------------------------------------------
def stack_labels(ys: list[float], lo: float, hi: float, pitch: float = 2.4) -> list[float]:
    """Spread label positions (sorted ascending) so they are >= pitch apart inside [lo, hi]."""
    ys = list(ys)
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + pitch)
    if ys and ys[-1] > hi:
        ys[-1] = hi
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - pitch)
    return [max(v, lo) for v in ys]


def fig_overview(raster: pd.DataFrame, out_dir: Path, stem: str):
    """Fig. S4: a, dot-range chart of every method (hard-coded gold-standard numbers); b, correct-over-time curves by group."""
    for g in OVERVIEW:                              # within a group: first-seen, descending
        assert [r[3] for r in g["rows"]] == sorted((r[3] for r in g["rows"]), reverse=True), g["group"]
    row_h, head_h, grp_gap = 4.0, 4.2, 1.6
    n_rows = sum(len(g["rows"]) for g in OVERVIEW)
    a_top = 13.0
    a_h = n_rows * row_h + len(OVERVIEW) * head_h + (len(OVERVIEW) - 1) * grp_gap
    b_title, b_h = 15.0, 36.0                       # title row + two legend rows above panel b
    H = a_top + a_h + 9.5 + 2.0 + b_title + b_h + 15.0
    sh = Sheet(W2, H)
    cv = sh.cv
    xL, xR = 50.0, 138.0                           # dot-range axis
    xc1, xc2 = 153.0, 171.5                        # text-table column centres

    # ---- panel a
    sh.letter(1.5, 3.2, "a")
    sh.text(6.0, 3.2, "Identity accuracy of every method on the same 4-min recording", fontsize=7,
            fontweight="bold", ha="left")
    mk = dict(ms=3.6, mew=0.7, ls="")
    sh.legend_row(6.0, 7.6, [
        ("marker", dict(marker="o", mfc=INK2, mec=INK2, **mk), "identity assigned once at first appearance (first-seen)"),
        ("marker", dict(marker="o", mfc="white", mec=INK2, **mk), "post-hoc optimal mapping (upper bound)"),
        ("line", dict(color=INK3, lw=2.2, alpha=0.55, solid_capstyle="butt"), "95% CI (10-s block bootstrap)"),
    ], gap=3.0)
    for xc, t in ((xc1, "Contact\ncontinuity (%)"), (xc2, "Gold-box\ncoverage (%)")):
        sh.text(xc, a_top - 3.4, t, fontsize=5.5, color=INK2, ha="center", linespacing=1.05)

    def X(v):
        return xL + (xR - xL) * v / 100.0

    y = a_top
    for v in (0, 25, 50, 75, 100):
        cv.plot([X(v), X(v)], [a_top, a_top + a_h], color="#E6E6E6", lw=0.3, zorder=0)
    for gi, g in enumerate(OVERVIEW):
        if gi:
            cv.plot([6.0, W2 - 3.0], [y - grp_gap / 2, y - grp_gap / 2], color="#D0D0D0", lw=0.3)
        cv.add_patch(Rectangle((6.0, y + head_h / 2 - 1.0), 1.4, 2.0, fc=g["color"], ec="none"))
        sh.text(8.4, y + head_h / 2, g["group"], fontsize=6, color=INK2, ha="left", fontweight="bold")
        y += head_h
        for name, rid, opt, fs, cont, cov in g["rows"]:
            yc = y + row_h / 2
            sh.text(8.4, yc, name, fontsize=6.5, ha="left")
            c = g["color"]
            lo, hi = OVERVIEW_CI.get(rid, (fs, fs))
            if rid == OVERVIEW_TRUMOUSE:             # solid bar with caps
                cv.plot([X(lo), X(hi)], [yc, yc], color=c, lw=1.0, zorder=3, solid_capstyle="butt")
                for e in (lo, hi):
                    cv.plot([X(e), X(e)], [yc - 0.8, yc + 0.8], color=c, lw=0.6, zorder=3)
            elif hi > lo:                            # pale band behind the dot and the connector
                cv.plot([X(lo), X(hi)], [yc, yc], color=c, lw=2.2, alpha=0.3, zorder=1, solid_capstyle="butt")
            sh.text(X(min(lo, fs)) - 1.6, yc, f"{fs:.1f}", fontsize=6, ha="right", fontweight="bold")
            if opt is not None:
                cv.plot([X(fs), X(opt)], [yc, yc], color=c, lw=0.6, zorder=2)
                cv.plot([X(opt)], [yc], marker="o", mfc="white", mec=c, zorder=4, **mk)
                sh.text(X(max(opt, hi)) + 1.6, yc, f"{opt:.1f}", fontsize=5.5, color=INK2, ha="left")
            cv.plot([X(fs)], [yc], marker="o", mfc=c, mec=c, zorder=5, **mk)
            for xc, v in ((xc1, cont), (xc2, cov)):
                sh.text(xc, yc, "\u2014" if v is None else f"{v:.1f}", fontsize=6, ha="center",
                        color=INK3 if v is None else INK)
            y += row_h
        y += grp_gap
    ya = a_top + a_h
    cv.plot([xL, xR], [ya, ya], color=INK, lw=0.5)
    for v in (0, 25, 50, 75, 100):
        cv.plot([X(v), X(v)], [ya, ya + 0.8], color=INK, lw=0.5)
        sh.text(X(v), ya + 2.4, f"{v}", fontsize=6, ha="center")
    sh.text((xL + xR) / 2, ya + 5.6, "Frames with correct identity (% of gold-standard box-frames)", fontsize=6.5,
            ha="center")

    # ---- panel b
    yb = ya + 9.5 + 2.0
    sh.letter(1.5, yb + 3.2, "b")
    sh.text(6.0, yb + 3.2, "Mice with correct identity over time", fontsize=7, fontweight="bold", ha="left")
    sh.text(W2 - 3.0, yb + 3.2, f"share of mice with gold standard, {SUMMARY_WINDOW_S}-s centred rolling window",
            fontsize=6, color=INK2, ha="right")
    bL, bR = 19.0, 25.5                             # right margin holds the direct labels (longest: "Trackers on YOLO26x")
    ax = sh.axes(bL, yb + b_title, W2 - bL - bR, b_h)
    have = set(raster.run)
    curves, legend, stats = [], [], {}
    t = np.arange(0, 241)
    for g in OVERVIEW:
        ids = [r[1] for r in g["rows"] if r[1] in have]
        if not ids:
            continue
        per = np.array([rolling_correct(raster[raster.run == rid], SUMMARY_WINDOW_S)[1] for rid in ids])
        med = np.nanmedian(per, axis=0)
        single = len(ids) == 1
        own = g["color"] in ("#0072B2", "#3A3A3A")
        if not single:
            ax.fill_between(t, np.nanmin(per, axis=0), np.nanmax(per, axis=0), color=g["color"], alpha=0.14, lw=0,
                            zorder=1)
        ax.plot(t, med, color=g["color"], lw=1.0 if own else 0.9, zorder=4 if own else 3, solid_capstyle="round")
        short = g.get("short", g["rows"][0][0])
        lab = g["rows"][0][0] if single else f"{g['group']} (median of {len(ids)})"
        curves.append([med[-1], short, g["color"]])
        legend.append(("line", dict(color=g["color"], lw=1.0), lab))
        pooled = []                                 # pooled per-second share over the whole window, per run
        for rid in ids:
            d = raster[(raster.run == rid) & (raster.state != "no_gold")]
            pooled.append(100 * (d.state == "correct").mean())
        stats[g["group"]] = dict(n=len(ids), end=float(med[-1]), time_mean=float(np.nanmean(med)),
                                 pooled_median=float(np.median(pooled)), pooled=dict(zip(ids, pooled)))
    ax.set_xlim(0, 240); ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    for v in (25, 50, 75, 100):
        ax.axhline(v, color="#E8E8E8", lw=0.3, zorder=0)
    ax.set_ylabel("Correct (%)", labelpad=2)
    ax.set_xticks(np.arange(0, 241, 30)); ax.set_xticks(np.arange(0, 241, 10), minor=True)
    ax.set_xlabel("Time (s)", labelpad=1.5)
    items = legend + [("patch", dict(fc="#CFCFCF"), "band: min\u2013max")]
    cut = (len(items) + 1) // 2                     # two rows: the group names are too long for one
    dpi0 = sh.fig.dpi
    sh.fig.set_dpi(300)                             # measure the long labels at the output dpi (hinting changes widths)
    sh.legend_row(6.0, yb + 7.8, items[:cut], gap=3.0, fontsize=5.5)
    sh.legend_row(6.0, yb + 10.8, items[cut:], gap=3.0, fontsize=5.5)
    sh.fig.set_dpi(dpi0)
    y0 = yb + b_title                               # direct labels at the right end
    curves.sort(key=lambda c_: -c_[0])
    y_true = [y0 + b_h * (1 - c_[0] / 103) for c_ in curves]
    ys = stack_labels(y_true, y0 + 1.0, y0 + b_h - 0.5)
    xr = W2 - bR
    for yy, yt, (_, short, col) in zip(ys, y_true, curves):
        cv.plot([xr + 0.3, xr + 2.6], [yt, yy], color=col, lw=0.7)
        sh.text(xr + 3.0, yy, short, fontsize=5.5, color=col, ha="left", fontweight="bold")
    sh.text(6.0, H - 5.6, OVERVIEW_NOTE, fontsize=5.5, color=INK2, ha="left")
    sh.text(6.0, H - 2.6, OVERVIEW_CI_NOTE, fontsize=5.5, color=INK2, ha="left")
    return sh.save(out_dir, stem, png_dpi=200), stats, H


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    global FORMATS, MIN_WIDTH_PX
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="figure-data directory: identity_raster_per_second.csv, per_mouse_identity_0000-0400.csv, "
                         "system_corrections_vs_gold.csv and methods/*.csv")
    ap.add_argument("--methods-dir", type=Path, default=None,
                    help="extra per-run raster CSVs (same columns); default <data-dir>/methods")
    ap.add_argument("--out-dir", type=Path, required=True, help="directory for the figures")
    ap.add_argument("--formats", type=parse_formats, default=("png", "pdf"),
                    help="comma-separated output formats: png, pdf, svg (default: png,pdf)")
    ap.add_argument("--min-width-px", type=int, default=0,
                    help="raise the PNG dpi of each figure so that it is at least this many pixels wide "
                         "(never below the figure's normal dpi; default 0 = off)")
    a = ap.parse_args()
    FORMATS, MIN_WIDTH_PX = a.formats, a.min_width_px
    a.out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    raster = pd.read_csv(a.data_dir / "identity_raster_per_second.csv", dtype={"tag": str})
    mdir = a.methods_dir or (a.data_dir / "methods")
    extra = [pd.read_csv(f, dtype={"tag": str}) for f in sorted(mdir.glob("*.csv"))] if mdir.is_dir() else []
    if extra:
        raster = pd.concat([raster, *extra], ignore_index=True)
    pm = pd.read_csv(a.data_dir / "per_mouse_identity_0000-0400.csv", dtype={"tag": str})
    ev = pd.read_csv(a.data_dir / "system_corrections_vs_gold.csv", dtype={"tag": str})
    ev["t"] = ev.t.str.rstrip("s").astype(float)
    unknown = set(raster.state) - set(STATE_CLASS)
    if unknown:
        raise SystemExit(f"unknown states in raster: {unknown}")
    retro = ev[ev.type == "retro_swap_applied"]

    out = []
    gold_s = pm[pm.run == "new"].set_index("tag").seconds.to_dict()
    paths, tables, _ = fig_raster(raster, retro, RASTER_MAIN, a.out_dir, "FigA_identity_raster", gold_s)
    out += paths
    s1_ps = {}
    if set(RASTER_S1) <= set(raster.run):
        paths, _, s1_ps = fig_raster(raster, retro, RASTER_S1, a.out_dir, "FigS1_generic_trackers", gold_s,
                                     summary_ids=SUMMARY_S1, note=S1_NOTES, col_w=13.5, sum_h=24.0, label_dx=3.2,
                                     row_h=2.25, drop_no_gold=True, dagger_suffix=S1_DAGGER_SUFFIX)
        out += paths
    else:
        print("methods CSVs not found: FigS1_generic_trackers skipped")
    s2_ids = [r for r in RASTER_S2 if r in set(raster.run)]
    if s2_ids:
        paths, _, ps2 = fig_raster(raster, retro, s2_ids, a.out_dir, "FigS2_published_methods", gold_s,
                                   summary_ids=SUMMARY_S2, note=S2_NOTES, col_w=13.5, sum_h=22.0, label_dx=3.2,
                                   row_h=2.1, drop_no_gold=True, dagger_suffix=S1_DAGGER_SUFFIX,
                                   gap=3.0, note_pitch=2.7)
        out += paths
        s1_ps.update(ps2)
    s3_ids = [r for r in RASTER_S3 if r in set(raster.run)]
    if s3_ids:
        paths, _, ps3 = fig_raster(raster, retro, s3_ids, a.out_dir, "FigS3_video_foundation_models", gold_s,
                                   summary_ids=SUMMARY_S3, note=S3_NOTES, col_w=13.5, sum_h=26.0, label_dx=3.2)
        out += paths
        s1_ps.update(ps3)
    paths, info = fig_alluvial(a.out_dir, "FigB_identity_through_contacts")
    out += paths
    out += fig_per_mouse(pm, a.out_dir, "FigC_per_mouse_identity")
    paths, ov_stats, ov_h = fig_overview(raster, a.out_dir, "FigS4_method_overview")
    out += paths
    if set(FIGE_RASTER) <= set(raster.run):
        paths, _, _ = fig_raster(raster, retro, FIGE_RASTER, a.out_dir, "FigD_main_comparison", gold_s,
                                 summary_ids=FIGE_SUMMARY, note=FIGE_NOTES, col_w=20.0, sum_h=32.0, label_dx=5.5,
                                 row_h=2.1, drop_no_gold=True, dagger_suffix=S1_DAGGER_SUFFIX, gap=3.0,
                                 note_pitch=2.7, show_events=False, stat_override=FIGE_STAT, summary_lw=FIGE_LW,
                                 default_lw=0.7, summary_key=FIGE_KEY, direct_labels=FIGE_LABELS, label_pitch=2.5,
                                 big_label_ids=("B02_v4_rules_RFID",), annot_leaders=True, png_dpi=200)
        out += paths

    # numbers derived from the data, for cross-checking against NUMBERS.md
    print("== derived numbers ==")
    for rid in RUNS:
        d = raster[(raster.run == rid) & (raster.state != "no_gold")]
        if len(d):
            vc = d.state.value_counts(normalize=True)
            print(f"raster per-second (majority vote) {rid}: n={len(d)} " +
                  ", ".join(f"{k} {v:.1%}" for k, v in vc.items()))
    new = pm[pm.run == "new"]; old = pm[pm.run == "old"]
    for nm, d in (("new", new), ("old", old)):
        print(f"per-mouse {nm}: frame-weighted {np.average(d.correct, weights=d.frames):.1%}, "
              f"median {d.correct.median():.1%}, range {d.correct.min():.1%}-{d.correct.max():.1%}, "
              f"n={len(d)}, frames={d.frames.sum()}")
    print("retro_swap_applied:", len(retro), retro.verdict.value_counts().to_dict())
    pre = ev[ev.type == "prefill_assigned"]
    print("prefill_assigned:", len(pre), pre.verdict.value_counts().to_dict())
    for i in info:
        print("alluvial:", i)
    for rid, ps in s1_ps.items():
        print(f"Fig S1/S2 per-second {rid}: correct {ps['correct']:.1f}%, wrong identity {ps['wrong']:.1f}%, "
              f"no ID {ps['no_id']:.1f}%  counts (correct, wrong, no ID) = {ps['counts']}")
    print(f"Fig S4: 183 x {ov_h:.1f} mm; panel b group curves (per-second raster, {SUMMARY_WINDOW_S}-s rolling):")
    for gname, st in ov_stats.items():
        print(f"  {gname}: n={st['n']}, median curve at 240 s {st['end']:.1f}%, time-mean of curve "
              f"{st['time_mean']:.1f}%, median of per-run pooled per-second correct {st['pooled_median']:.1f}% "
              + str({k.split('_')[0]: round(v, 1) for k, v in st['pooled'].items()}))
    print("per-row % correct in Fig A (correct seconds / gold seconds, per-second majority):")
    m = None
    for rid, t in tables.items():
        t = t.rename(columns={"gold_s": "gold_s", "correct_s": f"correct_s[{RUNS[rid]['short']}]",
                              "pct": f"pct[{RUNS[rid]['short']}]"})
        m = t if m is None else m.merge(t.drop(columns=["alias", "gold_s"]), on=["row_order", "tag"])
    print(m.round(1).to_string(index=False))
    for p in out:
        print(p.resolve())


if __name__ == "__main__":
    main()
