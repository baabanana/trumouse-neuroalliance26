#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "pandas>=2.0", "matplotlib>=3.8", "scipy>=1.10"]
# ///
"""Figures for one Trumouse record (all figure text is in English).

  T  Timeline: one region ribbon per mouse + data-quality track + hourly activity / food-zone time stacked by mouse; single-night zoom
  A  Region use: A1 time shares, A2 actogram + 24-h profile, A3 arena heat maps, A4 transition matrix + food-zone visits
  S  Individual stability: night-to-night repeatability (ICC) and rank agreement (Kendall's W), rank bump chart
  B  Data quality: B1 coverage, B2 split of untracked time, B3 acceptance, B4 identity confirmation per hour
  C  RFID: C1 readers visited per hour, C2 24-h profile

Usage:
    uv run make_figures.py --device D --record-id R --data-dir ./data_R --out-dir ./figures_R
    uv run make_figures.py --device D --record-id R --data-dir ./data_R --out-dir ./figures_R \
        --fetch-links results.json arena.json [--fetch-only]
      (results.json / arena.json = JSON output of the Trumouse MCP list_files(..., with_links=true); links expire after 15 minutes)

Inputs (--data-dir; files under derived/results keep their names, arena/* get an arena_ prefix):
    record.json acceptance.json regions.json arena_photo.png mice.csv tracks_1hz.csv timeline.csv features.csv heatmaps.json
Outputs (--out-dir): every figure in the formats given by --formats (PNG at 200 dpi or more), tables as CSV,
    metrics.json, summary_auto.md.

Region assignment: timeline.csv is used when it is complete (sampled at every whole second, unbiased for time shares);
otherwise regions are computed here from tracks_1hz.csv + regions.json.
When the tracking coverage of the whole record is below --min-coverage, the figures that need per-mouse positions are
skipped (no empty figures); --force overrides this.
The downloader never fetches raw_video / annotated_video / tracks_csv / detections_csv / visual_tracks_csv.

This module is also imported by make_paper_figures.py, which uses its loader and processing functions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib import transforms as mtransforms  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from scipy import stats  # noqa: E402

PNG_DPI = 200                 # base PNG resolution; --min-width-px can only raise it
FORMATS = ("png", "pdf")      # set by --formats
MIN_WIDTH_PX = 0              # set by --min-width-px
ALLOWED_FORMATS = ("png", "pdf", "svg")
HEAVY_KINDS = {"raw_video", "annotated_video", "tracks_csv", "detections_csv", "visual_tracks_csv"}

# ================================================================ 区域类别（图中英文）
CATS = ["Food", "Water", "Nest", "Shelter", "Other region", "Open field", "Not tracked"]
C_FOOD, C_WATER, C_NEST, C_SHELTER, C_OTHER, C_NONE, C_UNTRK = range(7)
RE_MATERIAL = r"材料|material"
CAT_PATTERNS = [  # 按区域名归类（中英文名都认）；其余命名区域 = Other region
    (C_FOOD, r"摄食|食物|喂食|food|feed"),
    (C_WATER, r"摄水|饮水|水瓶|water|drink"),
    (C_NEST, r"巢穴|nest"),
    (C_SHELTER, r"躲避|shelter|hide"),
]
GROUP_PATTERNS = [  # A4 转移矩阵的区域组
    ("Food", r"摄食|食物|喂食|food|feed"),
    ("Water", r"摄水|饮水|水瓶|water|drink"),
    ("Nest", r"巢穴|nest"),
    ("Shelter", r"躲避|shelter|hide"),
    ("Ramps & platform", r"坡|平台|ramp|platform"),
    ("S-maze", r"迷宫|maze"),
    ("Toys", r"玩具|新奇|toy|object"),
    ("Nesting material", r"筑巢材料|material"),
]
REGION_EN = [  # 区域名翻译：(正则, 英文前缀)，保留末尾编号
    (r"^摄食区", "Food "), (r"^摄水区", "Water "), (r"^巢穴", "Nest "), (r"^躲避盒", "Shelter "),
    (r"^S型迷宫$", "S-maze"), (r"^矮坡道$", "Low ramp"), (r"^陡坡道$", "Steep ramp"), (r"^平台$", "Platform"),
    (r"^玩具区域.*$", "Novel objects"), (r"^玩具", "Toy "), (r"^筑巢材料区域$", "Nesting material"),
]

# ================================================================ 配色（dataviz 参考色板；已用 validate_palette.js 校验）
BG = "#fbfaf8"  # 卡片底色
DARKBG = "#e7e4df"  # 暗期底纹
INK, INK2, GRIDC, AXISC = "#191919", "#666666", "#e7e5e1", "#c2c2c2"
CAT_COLORS = {
    "Food": "#f47230", "Water": "#257de0", "Nest": "#00b894", "Shelter": "#3b3355",
    "Other region": "#8d7b5e", "Open field": "#b9b9b9", "Not tracked": "#f1f1f1",
}
BASE8 = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # 名册颜色 1–8
BLUE_RAMP = ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = mcolors.LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
SEQ.set_bad(BG)
HEAT = plt.get_cmap("YlOrRd")  # 占用热图：语义“热度”的相邻色相渐变
CAMERA_GAP = "#dc3c3d"
STATUS = {"pass": ("#0aac23", "white", "✓ pass"), "warn": ("#fbb315", "#0b0b0b", "! warn"),
          "fail": ("#dc3c3d", "white", "✗ fail"), "skip": ("#c2c2c2", "#0b0b0b", "– skip")}
B2_CLASSES = ["Likely occluded in nest", "Truly lost", "No prior position"]
B2_COLORS = {"Likely occluded in nest": "#00b894", "Truly lost": "#ec4647", "No prior position": "#c2c2c2"}
ACCEPTANCE_EN = {
    "session_closed": "Recording session closed normally",
    "frame_ids_contiguous": "Frame ids contiguous",
    "camera_frame_no_contiguous": "Camera frame numbers contiguous (dropped frames)",
    "raw_frame_map_coverage": "Raw-video frame map covers all frames",
    "annotated_frame_map_coverage": "Annotated-video frame map coverage",
    "raw_chunks_closed": "All raw-video chunks closed",
    "annotated_chunks_closed": "All annotated-video chunks closed",
    "chunk_frame_counts": "Frame count per chunk matches",
    "frames_not_inferred": "Frames not inferred",
    "detections_coverage": "Detector (YOLO) ran on every frame",
    "visual_tracks_coverage": "Visual tracking ran on every frame",
    "identity_tracks_coverage": "Identity tracking ran on every frame",
    "run_state_cursor": "Processing cursor reached last frame",
    "no_failure_events": "No failure events",
    "heartbeat_errors": "No service heartbeat errors",
    "schema_and_integrity": "Schema and integrity",
    "rejected_rows": "No rejected rows",
    "degradation_events": "Degradation events (frame gaps / encoder failures)",
    "identity_progress": "Identity finalised up to last frame",
}


# ================================================================ 工具
def log(msg: str) -> None:
    print(msg, flush=True)


def natural_key(s: str):
    m = re.match(r"^(\D*)(\d+)(.*)$", str(s))
    return (m.group(1), int(m.group(2)), m.group(3)) if m else (str(s), 0, "")


def read_csv_bom(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def en_name(name: str) -> str:
    for pat, en in REGION_EN:
        if re.search(pat, name):
            return re.sub(pat, en, name).strip()
    return name


def fmt_pct(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    if v == 0:
        return "0%"
    if abs(v) < 0.001:
        return f"{v * 100:.4f}%"
    if abs(v) < 0.1:
        return f"{v * 100:.2f}%"
    return f"{v * 100:.1f}%"


def mix(c1: str, c2: str, t: float) -> str:
    a, b = np.array(mcolors.to_rgb(c1)), np.array(mcolors.to_rgb(c2))
    return mcolors.to_hex(a * (1 - t) + b * t)


def parse_formats(text: str) -> tuple:
    """argparse type for --formats: comma-separated list drawn from ALLOWED_FORMATS."""
    fmts = tuple(dict.fromkeys(f.strip().lower() for f in text.split(",") if f.strip()))
    bad = [f for f in fmts if f not in ALLOWED_FORMATS]
    if bad or not fmts:
        raise argparse.ArgumentTypeError(f"formats must be a comma-separated list of {', '.join(ALLOWED_FORMATS)}")
    return fmts


def png_dpi_for(width_in: float, base_dpi: float, min_width_px: int) -> float:
    """PNG dpi for an image `width_in` inches wide: `base_dpi`, raised just enough to reach `min_width_px` pixels."""
    if not min_width_px or width_in * base_dpi >= min_width_px:
        return base_dpi
    dpi = math.ceil(min_width_px / width_in)
    while int(width_in * dpi) < min_width_px:
        dpi += 1
    return dpi


def setup_fonts() -> str:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    have = {f.name for f in font_manager.fontManager.ttflist}
    latin = [f for f in ("Arial", "Helvetica Neue", "Helvetica", "Liberation Sans", "DejaVu Sans") if f in have]
    cjk = [f for f in ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC",
                       "WenQuanYi Micro Hei", "Microsoft YaHei", "SimHei") if f in have]  # fallback for region names without a translation
    fam = latin[:1] + cjk[:1] + ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": fam, "font.sans-serif": fam, "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.labelcolor": INK2, "axes.edgecolor": AXISC, "axes.linewidth": 0.8, "axes.facecolor": BG,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.handletextpad": 0.4, "legend.columnspacing": 1.2,
        "figure.facecolor": BG, "savefig.facecolor": BG,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",   # SVG text as outlines: no dependence on installed fonts
    })
    return fam[0]


# ================================================================ 下载
def local_name(path: str) -> str:
    if path.startswith("derived/results/"):
        return path.split("/")[-1]
    if path.startswith("arena/"):
        return "arena_" + path.split("/")[-1]
    return path.replace("/", "_")


def fetch(links_files: list[Path], data_dir: Path) -> None:
    """Download the files listed in saved list_files(with_links=true) JSON outputs into data_dir (curl, size and sha256 checked).
    The links are short-lived pre-signed URLs taken from those JSON files; nothing about the server is stored here."""
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "_headers").mkdir(exist_ok=True)
    entries = []
    for lf in links_files:
        obj = json.loads(Path(lf).read_text(encoding="utf-8"))
        entries += obj.get("entries", obj) if isinstance(obj, dict) else obj
    for e in entries:
        if e.get("type", "file") != "file" or not e.get("url"):
            continue
        if e.get("kind") in HEAVY_KINDS:
            log(f"skipping heavy file {e['path']} ({e.get('kind')})")
            continue
        name = local_name(e["path"])
        out, part, hdr = data_dir / name, data_dir / (name + ".part"), data_dir / "_headers" / (name + ".hdr")
        part.unlink(missing_ok=True)
        ok = False
        for attempt in range(3):  # resume within the same run
            r = subprocess.run(["curl", "-sS", "-fL", "-C", "-", "-D", str(hdr), "-o", str(part), e["url"]])
            if r.returncode == 0:
                ok = True
                break
            log(f"  retry {name} ({attempt + 1})")
        if not ok:
            sys.exit(f"download failed: {name} (links expire after 15 minutes; call list_files again for fresh links)")
        size = part.stat().st_size
        exp_sha = e.get("sha256")
        if not exp_sha and hdr.exists():
            m = re.search(r"(?im)^x-amz-meta-sha256:\s*([0-9a-f]{64})", hdr.read_text(errors="ignore"))
            exp_sha = m.group(1) if m else None
        if e.get("size") is not None and size != e["size"]:
            sys.exit(f"size mismatch: {name} {size} != {e['size']}")
        if exp_sha and sha256_file(part) != exp_sha:
            sys.exit(f"sha256 mismatch: {name}")
        part.replace(out)
        log(f"✓ {name}  {size:,} B  sha256 {'verified' if exp_sha else 'no reference value'}")


# ================================================================ 区域几何
def region_area(r: dict) -> float:
    if r["shape"] == "rect":
        return r["rect"]["w"] * r["rect"]["h"]
    if r["shape"] == "circle":
        return math.pi * r["circle"]["r"] ** 2
    p = np.asarray(r["points"], float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def region_outline(r: dict) -> np.ndarray:
    if r["shape"] == "rect":
        x, y, w, h = (r["rect"][k] for k in "xywh")
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], float)
    if r["shape"] == "circle":
        c = r["circle"]
        a = np.linspace(0, 2 * np.pi, 73)
        return np.c_[c["cx"] + c["r"] * np.cos(a), c["cy"] + c["r"] * np.sin(a)]
    p = np.asarray(r["points"], float)
    return np.vstack([p, p[:1]])


def region_contains(r: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if r["shape"] == "rect":
        q = r["rect"]
        return (x >= q["x"]) & (x <= q["x"] + q["w"]) & (y >= q["y"]) & (y <= q["y"] + q["h"])
    if r["shape"] == "circle":
        c = r["circle"]
        return (x - c["cx"]) ** 2 + (y - c["cy"]) ** 2 <= c["r"] ** 2
    if r["shape"] == "polygon":
        p = np.asarray(r["points"], float)
        out = np.zeros(len(x), bool)
        bb = (x >= p[:, 0].min()) & (x <= p[:, 0].max()) & (y >= p[:, 1].min()) & (y <= p[:, 1].max())
        if bb.any():
            out[bb] = MPath(p).contains_points(np.c_[x[bb], y[bb]])
        return out
    raise ValueError(f"unknown region shape {r['shape']}")


def classify_name(name: str, patterns, default):
    for key, pat in patterns:
        if re.search(pat, name, re.I):
            if key in (C_NEST, "Nest") and re.search(RE_MATERIAL, name, re.I):
                continue
            return key
    return default


# ================================================================ 读数据
class Data:
    pass


def load(args) -> Data:
    """Read the result files of one record from args.data_dir. args.record_id must match record.json; args.device,
    when given, must match the device recorded in record.json."""
    d = Data()
    dd = Path(args.data_dir)
    d.record = json.loads((dd / "record.json").read_text(encoding="utf-8"))
    if d.record.get("record_id") != args.record_id:
        sys.exit(f"record.json has record_id={d.record.get('record_id')}, but --record-id is {args.record_id}: wrong --data-dir?")
    device = getattr(args, "device", None)
    if device and d.record.get("host") and d.record["host"] != device:
        sys.exit(f"record.json was written by device {d.record['host']}, but --device is {device}")
    d.tz = d.record.get("timezone", {}).get("name", "Asia/Shanghai")
    light = d.record.get("light") or {}
    d.lights_on, d.lights_off = light.get("lights_on", "07:00"), light.get("lights_off", "19:00")
    d.px_per_cm = (d.record.get("scale") or {}).get("px_per_cm")
    cs = d.record.get("coordinate_space") or {"width": 1024, "height": 1024}
    d.W, d.H = cs["width"], cs["height"]

    rec_mice = {m["card_id"]: m for m in d.record.get("mice", [])}
    mc = read_csv_bom(dd / "mice.csv", dtype=str) if (dd / "mice.csv").exists() else pd.DataFrame(columns=["mouse_id", "alias", "color_index"])
    ids = list(dict.fromkeys(list(rec_mice) + list(mc["mouse_id"])))
    d.alias, color_idx = {}, {}
    for i in ids:
        row = mc[mc["mouse_id"] == i]
        a = rec_mice.get(i, {}).get("alias") or (row["alias"].iloc[0] if len(row) else None)
        d.alias[i] = a if isinstance(a, str) and a else i
        ci = rec_mice.get(i, {}).get("color") or (row["color_index"].iloc[0] if len(row) and "color_index" in row else None)
        color_idx[i] = int(ci) if ci not in (None, "") and pd.notna(ci) else None
    d.mice = sorted(ids, key=lambda i: natural_key(d.alias[i]))
    d.labels = [d.alias[m] for m in d.mice]
    # 每只鼠固定颜色：色相 = 名册颜色编号（1–8），同色相第 2 / 3 次出现用加深 / 提亮的版本
    d.mcol, seen = {}, {}
    for k, m in enumerate(d.mice):
        ci = color_idx.get(m) or (k % 8) + 1
        tier = seen.get(ci, 0)
        seen[ci] = tier + 1
        base = BASE8[(ci - 1) % 8]
        d.mcol[m] = [base, mix(base, "#000000", 0.4), mix(base, "#ffffff", 0.5)][tier] if tier < 3 else mix(base, "#ffffff", 0.7)

    rp = dd / "regions.json" if (dd / "regions.json").exists() else dd / "arena_regions.json"
    rj = json.loads(rp.read_text(encoding="utf-8"))
    d.regions = rj.get("regions") or rj.get("content", {}).get("regions")
    d.region_source = rp.name
    for r in d.regions:
        r["cat"] = classify_name(r["name"], CAT_PATTERNS, C_OTHER)
        r["group"] = classify_name(r["name"], GROUP_PATTERNS, en_name(r["name"]))
        r["area"] = region_area(r)
        r["en"] = en_name(r["name"])

    d.acceptance = json.loads((dd / "acceptance.json").read_text(encoding="utf-8")) if (dd / "acceptance.json").exists() else None
    d.photo = plt.imread(dd / "arena_photo.png") if (dd / "arena_photo.png").exists() else None
    d.heatmaps = json.loads((dd / "heatmaps.json").read_text(encoding="utf-8")) if (dd / "heatmaps.json").exists() else []
    d.timeline = read_csv_bom(dd / "timeline.csv", dtype={"mouse_id": str, "region_id": str}) if (dd / "timeline.csv").exists() else None
    log("reading tracks_1hz.csv …")
    d.tracks = read_csv_bom(dd / "tracks_1hz.csv", dtype={"mouse_id": str})
    if d.tracks["valid"].dtype != bool:
        d.tracks["valid"] = d.tracks["valid"].astype(str).str.lower().isin(["true", "1"])
    log("reading features.csv …")
    d.features = read_csv_bom(dd / "features.csv", dtype={"subject_id": str}) if (dd / "features.csv").exists() else None
    exclude_mice(d, args)
    return d


def exclude_mice(d: Data, args) -> None:
    """Drop the mice named by --exclude and (unless --keep-absent) the mice never seen by camera or RFID in the whole record (treated as absent)."""
    drop = {m for m in d.mice if m in set(args.exclude) or d.alias[m] in set(args.exclude)}
    if not args.keep_absent:
        valid = set(d.tracks.loc[d.tracks["valid"], "mouse_id"].unique())
        tl = set(d.timeline["mouse_id"].unique()) if d.timeline is not None else set()
        reads = set()
        if d.features is not None:
            r = d.features[(d.features["subject_type"] == "mouse") & (d.features["window_type"] == "run") & (d.features["feature_id"] == "reader_reads")]
            reads = set(r.loc[r["value"] > 0, "subject_id"])
        drop |= {m for m in d.mice if m not in valid and m not in tl and m not in reads}
    d.excluded = [d.alias[m] for m in d.mice if m in drop]
    if d.excluded:
        log(f"excluded mice (absent / excluded on request): {d.excluded}")
    d.mice = [m for m in d.mice if m not in drop]
    d.labels = [d.alias[m] for m in d.mice]


# ================================================================ 逐秒网格与区域归属
def build_grid(d: Data) -> None:
    tr = d.tracks
    extra = sorted(set(tr["mouse_id"]) - set(d.mice))
    if extra:
        log(f"⚠️ tracks_1hz has mouse_id values that are not in the roster (ignored): {extra}")
    t0 = int(round(tr["t"].min())) if len(tr) else int(d.record["started_at_unix"])
    t1 = int(round(tr["t"].max())) if len(tr) else int(d.record["ended_at_unix"])
    d.grid = np.arange(t0, t1 + 1, dtype=np.int64)
    n, M = len(d.grid), len(d.mice)
    d.valid = np.zeros((M, n), bool)
    d.X = np.full((M, n), np.nan, np.float32)
    d.Y = np.full((M, n), np.nan, np.float32)
    d.rows_per_mouse = {}
    for i, m in enumerate(d.mice):
        g = tr[tr["mouse_id"] == m]
        d.rows_per_mouse[m] = len(g)
        if not len(g):
            continue
        k = np.round(g["t"].to_numpy() - t0).astype(np.int64)
        ok = (k >= 0) & (k < n)
        x, y, v = g["x"].to_numpy()[ok], g["y"].to_numpy()[ok], g["valid"].to_numpy()[ok]
        v = v & np.isfinite(x) & np.isfinite(y)
        d.valid[i, k[ok]] = v
        d.X[i, k[ok]] = np.where(v, x, np.nan)
        d.Y[i, k[ok]] = np.where(v, y, np.nan)

    local = pd.to_datetime(d.grid, unit="s", utc=True).tz_convert(d.tz)
    sod = local.hour.to_numpy() * 3600 + local.minute.to_numpy() * 60 + local.second.to_numpy()
    on, off = _hh(d.lights_on) * 3600, _hh(d.lights_off) * 3600
    d.is_light = (sod >= on) & (sod < off) if on < off else ~((sod >= off) & (sod < on))
    h0 = local[0].floor("h")
    d.h0_unix = h0.timestamp()
    d.hb = ((d.grid - d.h0_unix) // 3600).astype(np.int64)  # 固定 UTC 偏移的时区下 = 本地整点小时
    d.nH = int(d.hb.max()) + 1
    d.hour_starts = pd.date_range(h0, periods=d.nH, freq="h")
    d.sec_per_hour = np.bincount(d.hb, minlength=d.nH)
    d.hour_is_dark = np.bincount(d.hb, weights=~d.is_light, minlength=d.nH) / np.maximum(d.sec_per_hour, 1) > 0.5
    d.xh = (d.grid - d.h0_unix) / 3600.0  # 每秒在“小时轴”上的位置

    # 区域归属：每个点归属包含它的最小区域（与平台 region_hidden 的约定一致）
    log("assigning positions to regions (point-in-polygon) …")
    d.region_idx = np.full((M, n), -1, np.int16)
    xv, yv = d.X[d.valid].astype(float), d.Y[d.valid].astype(float)
    assign = np.full(len(xv), -1, np.int16)
    for j in sorted(range(len(d.regions)), key=lambda j: d.regions[j]["area"]):
        free = assign < 0
        if not free.any():
            break
        hit = np.zeros(len(xv), bool)
        hit[free] = region_contains(d.regions[j], xv[free], yv[free])
        assign[hit] = j
    d.region_idx[d.valid] = assign
    d.reg_cat = np.array([r["cat"] for r in d.regions] + [C_NONE], np.int8)  # 索引 -1 → Open field
    d.cat = np.where(d.valid, d.reg_cat[d.region_idx], C_UNTRK).astype(np.int8)
    d.coverage_mouse = d.valid.mean(axis=1)
    d.coverage_all = float(d.valid.mean())
    d.cov_hour = np.stack([np.bincount(d.hb, weights=d.valid[i], minlength=d.nH) for i in range(M)]) / np.maximum(d.sec_per_hour, 1)


def sample_timeline(d: Data):
    """Sample the timeline.csv segments at every whole second (systematic sampling, unbiased for time shares). Where segments overlap: a second that is not in the current segment but is in the previous one takes the previous one."""
    tl = d.timeline
    rid2j = {r["id"]: j for j, r in enumerate(d.regions)}
    T = d.grid.astype(float)
    M, n = len(d.mice), len(d.grid)
    valid = np.zeros((M, n), bool)
    ridx = np.full((M, n), -1, np.int16)
    overlaps = 0
    for i, m in enumerate(d.mice):
        g = tl[tl["mouse_id"] == m].sort_values("t0")
        if not len(g):
            continue
        t0, t1 = g["t0"].to_numpy(), g["t1"].to_numpy()
        rj = np.array([rid2j.get(x, -1) if isinstance(x, str) and x else -1 for x in g["region_id"]], np.int16)
        overlaps += int((t0[1:] < t1[:-1] - 1e-6).sum())
        k = np.searchsorted(t0, T, side="right") - 1
        kk = np.maximum(k, 0)
        in_k = (k >= 0) & (T < t1[kk])
        km1 = np.maximum(k - 1, 0)
        in_prev = ~in_k & (k >= 1) & (T < t1[km1])
        use = np.where(in_k, kk, km1)
        cov = in_k | in_prev
        valid[i] = cov
        ridx[i] = np.where(cov, rj[use], -1)
    return valid, ridx, overlaps


def set_region_source(d: Data, use_timeline: bool) -> None:
    if use_timeline:
        d.a_valid, d.a_region_idx, d.tl_overlaps = sample_timeline(d)
        d.a_source = "timeline.csv (platform frame-level segments, sampled every second)"
    else:
        d.a_valid, d.a_region_idx, d.tl_overlaps = d.valid, d.region_idx, None
        d.a_source = "tracks_1hz.csv + regions.json (computed here; smallest containing region wins)"
    d.a_cat = np.where(d.a_valid, d.reg_cat[d.a_region_idx], C_UNTRK).astype(np.int8)
    d.a_cov_mouse = d.a_valid.mean(axis=1)
    d.a_has = d.a_cov_mouse >= 0.01  # 覆盖不足 1% 的鼠不进群体均值，避免把“没数据”当成 0


# ================================================================ 校验
def check_timeline(d: Data) -> dict:
    tl = d.timeline
    span = float(d.grid[-1] - d.grid[0] + 1)
    res = {"rows": 0, "mice": [], "t0": None, "t1": None, "span_ratio": 0.0, "complete": False}
    if tl is None or not len(tl):
        return res
    vt = d.grid[d.valid.any(axis=0)]
    res.update(rows=int(len(tl)), mice=sorted(tl["mouse_id"].unique().tolist(), key=lambda m: natural_key(d.alias.get(m, m))),
               t0=float(tl["t0"].min()), t1=float(tl["t1"].max()))
    res["span_ratio"] = (res["t1"] - res["t0"]) / span
    res["mice_with_valid_tracks"] = int((d.valid.sum(axis=1) > 0).sum())
    res["valid_tracks_t0"] = float(vt.min()) if len(vt) else None
    res["valid_tracks_t1"] = float(vt.max()) if len(vt) else None
    res["complete"] = bool(res["span_ratio"] >= 0.95 and len(res["mice"]) >= res["mice_with_valid_tracks"])
    rid = {r["id"] for r in d.regions}
    cmp = []
    for m in res["mice"]:
        if m not in d.mice:
            continue
        i = d.mice.index(m)
        g = tl[tl["mouse_id"] == m]
        tl_in = float(g.loc[g["region_id"].isin(rid), "duration_s"].sum())
        tl_tot = float(g["duration_s"].sum())
        cmp.append({"mouse": d.alias[m], "timeline_in_region_frac": round(tl_in / tl_tot, 4) if tl_tot else None,
                    "self_in_region_frac": round(float((d.region_idx[i] >= 0).sum() / max(d.valid[i].sum(), 1)), 4),
                    "timeline_total_s": round(tl_tot), "self_valid_s": int(d.valid[i].sum())})
    res["compare"] = cmp
    return res


def hour_index(d: Data, ws) -> np.ndarray:
    return np.floor((np.asarray(ws, float) - d.h0_unix) / 3600 + 1e-6).astype(int)


def check_features(d: Data) -> dict:
    """Regions: share of valid time per category, features (frame-level) vs the two sources used in this script; hourly coverage: features coverage vs tracks_1hz valid."""
    f = d.features
    out = {"region": [], "coverage_hour": {}}
    if f is None:
        return out
    reg = f[(f["subject_type"] == "region") & f["window_type"].isin(["light", "dark"])
            & f["feature_id"].isin(["region_time_s", "region_time_ratio"])].copy()
    if len(reg):
        sp = reg["subject_id"].str.split("|", n=1, expand=True)
        reg["mouse"], reg["rid"] = sp[0], sp[1]
        p = reg.pivot_table(index=["mouse", "rid", "window_type", "window_start"], columns="feature_id", values="value").reset_index()
        if {"region_time_ratio", "region_time_s"} <= set(p.columns):
            p["valid_s"] = np.where(p["region_time_ratio"] > 0, p["region_time_s"] / p["region_time_ratio"], np.nan)
            vw = p.groupby(["mouse", "window_type", "window_start"])["valid_s"].median().groupby(["mouse", "window_type"]).sum()
            p["cat"] = p["rid"].map({r["id"]: r["cat"] for r in d.regions})
            cs = p.groupby(["mouse", "window_type", "cat"])["region_time_s"].sum()
            srcs = {"tracks_1hz": (d.valid, d.cat)}
            if d.a_source.startswith("timeline"):
                srcs["timeline"] = (d.a_valid, d.a_cat)
            for i, m in enumerate(d.mice):
                for w, mask in (("light", d.is_light), ("dark", ~d.is_light)):
                    fv = vw.get((m, w), np.nan)
                    for src, (val, cat) in srcs.items():
                        vs = int((val[i] & mask).sum())
                        if vs < 600 or not np.isfinite(fv) or fv <= 0:
                            continue
                        for c in (C_FOOD, C_WATER, C_NEST, C_SHELTER, C_OTHER):
                            sr = ((cat[i] == c) & mask).sum() / vs
                            fr = float(cs.get((m, w, c), 0.0)) / fv
                            out["region"].append({"source": src, "mouse": d.alias[m], "window": w, "cat": CATS[c],
                                                  "self_ratio": sr, "features_ratio": fr, "diff_pp": (sr - fr) * 100})
    cov = f[(f["subject_type"] == "mouse") & (f["window_type"] == "hour") & (f["feature_id"] == "coverage")].copy()
    if len(cov):
        cov["h"] = hour_index(d, cov["window_start"])
        cov = cov[cov["subject_id"].isin(d.mice) & (cov["h"] >= 0) & (cov["h"] < d.nH) & cov["value"].notna()]
        diffs = np.array([d.cov_hour[d.mice.index(m), h] - v for m, h, v in zip(cov["subject_id"], cov["h"], cov["value"])])
        out["coverage_hour"] = {"n": int(len(diffs)), "mean_diff": float(diffs.mean()) if len(diffs) else None,
                                "max_abs_diff": float(np.abs(diffs).max()) if len(diffs) else None,
                                "n_absdiff_gt_0.05": int((np.abs(diffs) > 0.05).sum()) if len(diffs) else 0}
    return out


def heatmap_orientation(d: Data) -> dict:
    res = {}
    for e in d.heatmaps:
        if e.get("window_type") != "run" or e["mouse_id"] not in d.mice:
            continue
        i = d.mice.index(e["mouse_id"])
        v = d.valid[i]
        if v.sum() < 20:
            continue
        gw, gh, cw, ch = e["grid_w"], e["grid_h"], e["cell_w_px"], e["cell_h_px"]
        A = np.asarray(e["seconds"], float).reshape(gh, gw)
        Hh, _, _ = np.histogram2d(d.Y[i][v], d.X[i][v], bins=[gh, gw], range=[[0, gh * ch], [0, gw * cw]])

        def corr(a, b):
            a, b = a.ravel(), b.ravel()
            return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
        res[d.alias[e["mouse_id"]]] = {"n_points": int(v.sum()), "as_is": corr(A, Hh), "flipud": corr(np.flipud(A), Hh),
                                       "transpose": corr(A.T, Hh) if gw == gh else float("nan")}
    return res


def edge_check(d: Data) -> dict:
    """Heat maps summed over all mice: inside each food / water rectangle vs the adjacent band of the same size towards the arena centre. A ratio ≲ 1 means the hot spot lies outside the box, so region time is underestimated."""
    hm = [e for e in d.heatmaps if e.get("window_type") == "run"]
    if not hm:
        return {}
    e0 = hm[0]
    gw, gh, cw, ch = e0["grid_w"], e0["grid_h"], e0["cell_w_px"], e0["cell_h_px"]
    tot = sum(np.asarray(e["seconds"], float).reshape(gh, gw) for e in hm)
    X, Y = np.meshgrid((np.arange(gw) + 0.5) * cw, (np.arange(gh) + 0.5) * ch)
    out = {}
    for r in d.regions:
        if r["cat"] not in (C_FOOD, C_WATER) or r["shape"] != "rect":
            continue
        q = r["rect"]
        dx = q["w"] if q["x"] + q["w"] / 2 < d.W / 2 else -q["w"]
        inside = (X >= q["x"]) & (X < q["x"] + q["w"]) & (Y >= q["y"]) & (Y < q["y"] + q["h"])
        band = (X >= q["x"] + dx) & (X < q["x"] + q["w"] + dx) & (Y >= q["y"]) & (Y < q["y"] + q["h"])
        a, b = float(tot[inside].sum()), float(tot[band].sum())
        out[r["en"]] = {"inside_s": round(a), "inner_band_s": round(b), "inside_over_band": round(a / b, 2) if b else None}
    return out


# ================================================================ 画图辅助
class Saver:
    def __init__(self, out: Path, footer: str):
        self.out, self.footer, self.saved = out, footer, []

    def __call__(self, fig, name: str, note: str = "") -> None:
        hl = getattr(fig, "_headline", None)
        if hl:  # 大标题紧贴所有内容的上沿，避免大片空白或压字
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            tops = [b.y1 for b in (a.get_tightbbox(r) for a in fig.axes if a.get_visible()) if b is not None]
            tops += [lg.get_window_extent(r).y1 for lg in fig.legends]
            H = fig.get_figheight()
            top = max(tops) / (fig.dpi * H) if tops else 1.0
            title, sub = hl
            fig.text(0.01, top + (0.40 if sub else 0.14) / H, title, fontsize=14, fontweight="bold", color=INK, ha="left", va="bottom")
            if sub:
                fig.text(0.01, top + 0.14 / H, sub, fontsize=9, color=INK2, ha="left", va="bottom")
        txt = "\n".join(t for t in (note, self.footer) if t)
        fig.text(0.005, -0.005, txt, fontsize=7, color=INK2, ha="left", va="top", linespacing=1.5, wrap=False)
        pad = 0.25
        width_in = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * pad      # width of the saved image (inches)
        png_dpi = png_dpi_for(width_in, PNG_DPI, MIN_WIDTH_PX)
        for ext in FORMATS:                        # only resolution and file type vary; layout and content are fixed
            fig.savefig(self.out / f"{name}.{ext}", dpi=png_dpi if ext == "png" else PNG_DPI, bbox_inches="tight", pad_inches=pad,
                        **({"metadata": {"Date": None}} if ext == "svg" else {}))
        plt.close(fig)
        self.saved.append(name)
        log(f"  → {name} ({', '.join(FORMATS)})")


def headline(fig, title: str, subtitle: str = "", y: float | None = None) -> None:
    """Headline + grey subtitle at the top of a figure; Saver places them just above all other content when saving."""
    fig._headline = (title, subtitle)


def panel_title(ax, d: Data, m: str, right: str = "", fs: float = 9.5) -> None:
    """Small-panel title: dot in the mouse's colour + mouse name (in the text colour, so light colours stay readable), grey note on the right."""
    ax.annotate("●", (0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", fontsize=fs + 2,
                color=d.mcol[m], va="bottom", ha="left")
    ax.annotate(d.alias[m], (0, 1), xycoords="axes fraction", xytext=(fs + 4, 6), textcoords="offset points", fontsize=fs,
                color=INK, fontweight="bold", va="bottom", ha="left")
    if right:
        ax.annotate(right, (1, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", fontsize=7.5,
                    color=INK2, va="bottom", ha="right")


def mouse_yticks(ax, ys, mice, d: Data, labels=None, fs=8.5) -> None:
    """One y-axis row per mouse: coloured dot + mouse name (fixed per-mouse colour; the name is always written, so identity never relies on colour alone)."""
    ax.set_yticks(ys, labels or [d.alias[m] for m in mice], fontsize=fs)
    ax.tick_params(axis="y", length=0, pad=13)
    tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData) + \
        mtransforms.ScaledTranslation(-6.5 / 72, 0, ax.figure.dpi_scale_trans)
    ax.scatter(np.zeros(len(ys)), ys, s=26, c=[d.mcol[m] for m in mice], transform=tr, clip_on=False, zorder=6, linewidths=0)


def mouse_legend(fig_or_ax, d: Data, mice=None, ncol=None, **kw):
    mice = mice or d.mice
    h = [Line2D([], [], ls="", marker="o", ms=6.5, mfc=d.mcol[m], mec="none", label=d.alias[m]) for m in mice]
    return fig_or_ax.legend(handles=h, ncol=ncol or len(mice), handletextpad=0.15, columnspacing=0.9, **kw)


def dot_legend(fig_or_ax, labels_colors, **kw):
    h = [Line2D([], [], ls="", marker="o", ms=7.5, mfc=c, mec="#9a9a9a" if c in ("#f1f1f1", "#ffffff") else "none",
                mew=0.6, label=l) for l, c in labels_colors]
    return fig_or_ax.legend(handles=h, **kw)


def dark_spans_hours(d: Data):
    """Dark-phase intervals (on the hour axis; 0 = the first whole hour)."""
    dk = ~d.is_light
    edges = np.flatnonzero(np.diff(np.r_[0, dk.astype(int), 0]))
    return [(d.xh[a], d.xh[b - 1] + 1 / 3600) for a, b in zip(edges[::2], edges[1::2])]


def shade_dark(ax, d: Data, color=DARKBG, **kw) -> None:
    for a, b in dark_spans_hours(d):
        ax.axvspan(a, b, color=color, lw=0, zorder=0, **kw)


def time_axis(ax, d: Data, label_noon=True) -> None:
    """x = hour axis; midnight is labelled with the date (Nov 18), noon with 12:00."""
    major = [k for k, h in enumerate(d.hour_starts) if h.hour == 0]
    ax.set_xticks(major, [d.hour_starts[k].strftime("%b %d") for k in major])
    if label_noon:
        noon = [k for k, h in enumerate(d.hour_starts) if h.hour == 12]
        ax.set_xticks(noon, ["12:00"] * len(noon), minor=True)
        ax.tick_params(axis="x", which="minor", labelsize=7, labelcolor="#9a9a9a", length=2)
    ax.set_xlim(0, d.nH)


def draw_regions(ax, d: Data, labels=True, lw=0.9, fs=6.2) -> None:
    for r in d.regions:
        p = region_outline(r)
        ax.plot(p[:, 0], p[:, 1], color="white", lw=lw, zorder=4,
                path_effects=[pe.Stroke(linewidth=lw + 1.2, foreground="#191919", alpha=0.6), pe.Normal()])
        if labels:
            cx, cy = p[:-1].mean(axis=0)
            if r["area"] < 1500 and any(o is not r and o["area"] > r["area"] and region_contains(o, np.array([cx]), np.array([cy]))[0]
                                        for o in d.regions):
                continue  # 嵌在大区域里的小区域（Toy 1–5）不标名字，避免叠字
            ax.text(cx, cy, r["en"], fontsize=fs, color="white", ha="center", va="center", zorder=5,
                    path_effects=[pe.withStroke(linewidth=2, foreground="#191919")])


def pct_fmt(ax, axis="x"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def spread_labels(ys_disp: np.ndarray, gap: float) -> np.ndarray:
    """Spread positions in one dimension: keep the order, at least `gap` apart (display coordinates)."""
    order = np.argsort(ys_disp)
    y = ys_disp[order].astype(float).copy()
    for _ in range(200):
        moved = False
        for k in range(1, len(y)):
            if y[k] - y[k - 1] < gap:
                push = (gap - (y[k] - y[k - 1])) / 2
                y[k - 1] -= push
                y[k] += push
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return out


def end_labels(ax, x, ys, texts, colors, side="right", fs=7.5, dx_pt=6):
    """Direct labels at the line ends: spread vertically, with thin leader lines where needed."""
    fig = ax.figure
    fig.canvas.draw()
    ok = np.isfinite(ys)
    if not ok.any():
        return
    P = ax.transData.transform(np.c_[np.full(ok.sum(), x), np.asarray(ys)[ok]])
    lo, hi = ax.get_window_extent().y0, ax.get_window_extent().y1
    gap = min(fs * 1.25 * fig.dpi / 72, (hi - lo) / max(len(P), 1))
    ny = spread_labels(P[:, 1], gap)
    if ny.min() < lo:
        ny += lo - ny.min()
    if ny.max() > hi:
        ny -= ny.max() - hi
    inv = ax.transData.inverted()
    sgn = 1 if side == "right" else -1
    for (px, py), y2, t, c in zip(P, ny, np.asarray(texts)[ok], np.asarray(colors, dtype=object)[ok]):
        lx = px + sgn * dx_pt * fig.dpi / 72
        tx, ty = inv.transform((lx, y2))
        ax.annotate(t, (x, inv.transform((px, py))[1]), xytext=(tx, ty), textcoords="data", fontsize=fs, color=INK,
                    ha="left" if side == "right" else "right", va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.6, shrinkA=0, shrinkB=0) if abs(y2 - py) > 2 else None)


def repel_labels(ax, xs, ys, texts, fs=7.5):
    """Simple 2-D repulsion: labels push each other apart; a leader line is drawn when a label has moved far."""
    fig = ax.figure
    fig.canvas.draw()
    P = ax.transData.transform(np.c_[xs, ys])
    L = P + np.array([6.0, 6.0])
    w = np.array([fs * 0.62 * len(t) + 4 for t in texts]) * fig.dpi / 72
    h = np.full(len(texts), fs * 1.35 * fig.dpi / 72)
    for _ in range(1500):
        moved = False
        for a in range(len(L)):
            for b in range(a + 1, len(L)):
                dx, dy = L[a, 0] - L[b, 0], L[a, 1] - L[b, 1]
                ox, oy = (w[a] + w[b]) / 2 - abs(dx), (h[a] + h[b]) / 2 - abs(dy)
                if ox > 0 and oy > 0:
                    if oy < ox:
                        s = (oy / 2 + 0.5) * (1 if dy >= 0 else -1)
                        L[a, 1] += s
                        L[b, 1] -= s
                    else:
                        s = (ox / 2 + 0.5) * (1 if dx >= 0 else -1)
                        L[a, 0] += s
                        L[b, 0] -= s
                    moved = True
            for c in range(len(P)):
                dx, dy = L[a, 0] - P[c, 0], L[a, 1] - P[c, 1]
                if abs(dx) < w[a] / 2 + 3 and abs(dy) < h[a] / 2 + 3:
                    L[a, 1] += (h[a] / 2 + 3 - abs(dy)) * (1 if dy >= 0 else -1) * 0.5
                    moved = True
        if not moved:
            break
    inv = ax.transData.inverted()
    for k, t in enumerate(texts):
        lx, ly = inv.transform(L[k])
        far = np.hypot(*(L[k] - P[k])) > 18 * fig.dpi / 72
        ax.annotate(t, (xs[k], ys[k]), xytext=(lx, ly), textcoords="data", fontsize=fs, color=INK, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=AXISC, lw=0.6, shrinkA=0, shrinkB=3) if far else None)


def _hh(s: str) -> float:
    a, b = s.split(":")
    return int(a) + int(b) / 60


def clean(ax, left=False):
    for s in ("top", "right") + (("left",) if not left else ()):
        ax.spines[s].set_visible(False)


# ================================================================ 公用统计
def per_hour(d: Data, cat_id: int) -> np.ndarray:
    """Minutes per hour that each mouse spent in one region category (from the region source used for the figures)."""
    return np.stack([np.bincount(d.hb, weights=(d.a_cat[i] == cat_id), minlength=d.nH) for i in range(len(d.mice))]) / 60.0


def mouse_hour_feature(d: Data, fid: str) -> pd.DataFrame:
    """features.csv: one mouse × hour feature as an (M, nH) matrix, plus the window length (hours)."""
    f = d.features
    sub = f[(f["subject_type"] == "mouse") & (f["window_type"] == "hour") & (f["feature_id"] == fid) & f["subject_id"].isin(d.mice)]
    mat = np.full((len(d.mice), d.nH), np.nan)
    h = hour_index(d, sub["window_start"])
    ok = (h >= 0) & (h < d.nH)
    rows = np.array([d.mice.index(m) for m in sub["subject_id"]])
    if len(rows):
        mat[rows[ok], h[ok]] = sub["value"].to_numpy()[ok]
    return mat


def nights(d: Data) -> list[dict]:
    """Dark phases (runs of consecutive dark whole hours), each flagged as complete or not (≥ 95 % of its duration recorded)."""
    out, k = [], 0
    dark_len = (24 - (_hh(d.lights_off) - _hh(d.lights_on))) if _hh(d.lights_on) < _hh(d.lights_off) else _hh(d.lights_on) - _hh(d.lights_off)
    while k < d.nH:
        if d.hour_is_dark[k]:
            j = k
            while j + 1 < d.nH and d.hour_is_dark[j + 1]:
                j += 1
            secs = d.sec_per_hour[k:j + 1].sum()
            out.append({"h0": k, "h1": j, "full": secs >= 0.95 * dark_len * 3600,
                        "label": f"{d.hour_starts[k]:%b %d}→{(d.hour_starts[j] + pd.Timedelta(hours=1)):%d}"})
            k = j + 1
        else:
            k += 1
    return out


# ================================================================ T  Timeline
def ribbon_image(d: Data, i: int, sel: np.ndarray, bin_s: int) -> np.ndarray:
    """Region ribbon of one mouse over the selected seconds: each time bin takes the category with the most seconds."""
    cats = d.a_cat[i][sel]
    nb = math.ceil(len(cats) / bin_s)
    b = np.arange(len(cats)) // bin_s
    cnt = np.bincount(b * len(CATS) + cats, minlength=nb * len(CATS)).reshape(nb, len(CATS))
    rgb = np.array([mcolors.to_rgb(CAT_COLORS[c]) for c in CATS])
    return rgb[cnt.argmax(axis=1)][None, :, :]


def fig_T1(d: Data, save: Saver, args) -> dict:
    M = len(d.mice)
    dist = mouse_hour_feature(d, "distance_cm") / 100.0  # m / 小时
    food = per_hour(d, C_FOOD)
    gaps = np.zeros(d.nH)
    f = d.features
    rh = f[(f["subject_type"] == "run") & (f["window_type"] == "hour") & (f["feature_id"] == "camera_gap_frames")]
    hh = hour_index(d, rh["window_start"])
    ok = (hh >= 0) & (hh < d.nH)
    gaps[hh[ok]] = rh["value"].to_numpy()[ok]

    row_h = 0.30
    heights = [M * row_h, 0.32, 0.32, 2.5, 2.2, 0.3]
    H = sum(heights) + 1.9
    fig = plt.figure(figsize=(16, H))
    gs = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.22, top=1 - 0.35 / H, bottom=0.25 / H, left=0.07, right=0.99)
    ax = fig.add_subplot(gs[0])
    shade_dark(ax, d)
    bin_s = 60
    for i, m in enumerate(d.mice):
        img = ribbon_image(d, i, np.ones(len(d.grid), bool), bin_s)
        ax.imshow(img, aspect="auto", interpolation="nearest", extent=(d.xh[0], d.xh[-1] + 1 / 3600, i + 0.86, i + 0.14), zorder=2)
    ax.set_ylim(M, 0)
    time_axis(ax, d)
    ax.tick_params(axis="x", which="both", labelbottom=False, length=0)
    mouse_yticks(ax, np.arange(M) + 0.5, d.mice, d)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where each mouse was, minute by minute", fontsize=10.5)

    axl = fig.add_subplot(gs[1])
    axl.axis("off")
    h = [Line2D([], [], ls="", marker="o", ms=7.5, mfc=CAT_COLORS[c], mec="#9a9a9a" if c == "Not tracked" else "none", mew=0.6, label=c)
         for c in CATS]
    h += [Patch(color=DARKBG, label="Dark phase"), Line2D([], [], color=CAMERA_GAP, lw=1.6, label=f"Camera gap ({int(gaps.sum())} frames)")]
    axl.legend(handles=h, loc="center left", ncol=len(h), bbox_to_anchor=(0.0, 0.5), fontsize=9, handlelength=1.2)

    axq = fig.add_subplot(gs[2], sharex=ax)
    shade_dark(axq, d)
    for k in np.flatnonzero(gaps > 0):
        axq.axvline(k + 0.5, color=CAMERA_GAP, lw=1.4, ymin=0.15, ymax=0.85)
    axq.set_yticks([0.5], ["Data quality"])
    axq.set_ylim(0, 1)
    axq.tick_params(axis="y", length=0, pad=13, labelsize=8.5)
    axq.tick_params(axis="x", which="both", labelbottom=False, length=0)
    for s in axq.spines.values():
        s.set_visible(False)
    idr = f[(f["subject_type"] == "run") & (f["window_type"] == "run") & (f["feature_id"] == "identified_ratio")]["value"]

    def stacked(axb, mat, ylabel, title, unit):
        shade_dark(axb, d)
        x = np.arange(d.nH) + 0.5
        bottom = np.zeros(d.nH)
        for i, m in enumerate(d.mice):
            v = np.nan_to_num(mat[i])
            if not v.any():
                continue
            axb.bar(x, v, bottom=bottom, width=0.86, color=d.mcol[m], edgecolor=BG, linewidth=0.25, zorder=2)
            bottom += v
        axb.set_ylabel(ylabel)
        axb.grid(axis="y", color=GRIDC, lw=0.6, zorder=1)
        axb.set_title(title, fontsize=10.5)
        axb.set_ylim(0, bottom.max() * 1.08 if bottom.max() > 0 else 1)
        k = int(np.argmax(bottom))
        right = k > 0.8 * d.nH
        axb.annotate(f"peak {bottom[k]:,.0f} {unit} at {d.hour_starts[k]:%b %d %H:00}", (k + 0.5, bottom[k]), xytext=(-4 if right else 4, 2),
                     textcoords="offset points", fontsize=7.5, color=INK2, va="bottom", ha="right" if right else "left")
        clean(axb, left=True)
        return bottom

    axa = fig.add_subplot(gs[3], sharex=ax)
    tot_dist = stacked(axa, dist, "Distance (m / hour)", "Activity per hour: distance travelled, stacked by mouse", "m")
    axa.tick_params(axis="x", which="both", labelbottom=False)
    axf = fig.add_subplot(gs[4], sharex=ax)
    stacked(axf, food, "Food-zone time (min / hour)", "Food-zone time per hour, stacked by mouse", "min")
    time_axis(axf, d)
    axm = fig.add_subplot(gs[5])
    axm.axis("off")
    mouse_legend(axm, d, [m for i, m in enumerate(d.mice) if d.a_has[i]], loc="center left", bbox_to_anchor=(0, 0.5), fontsize=8.5)

    t0, t1 = (pd.to_datetime(t, unit="s", utc=True).tz_convert(d.tz) for t in (d.grid[0], d.grid[-1]))
    headline(fig, "Timeline", f"{M} mice · {d.nH} h · {t0:%b %d %H:%M} → {t1:%b %d %H:%M} ({d.tz}) · identity confirmed for "
             f"{fmt_pct(float(idr.iloc[0])) if len(idr) else '–'} of track rows", y=1.0 + 0.1 / H)
    nod = [d.alias[m] for i, m in enumerate(d.mice) if not d.a_has[i]]
    save(fig, "T1_timeline",
         f"Ribbons: region with the most seconds in each 1-min bin; source {d.a_source}. Distance from features.csv (tracked steps only, so it "
         "scales with coverage). Each mouse keeps one colour in every figure (hue = roster colour 1–8; repeats are darker / lighter)."
         + (f" No tracking data: {', '.join(nod)}." if nod else ""))
    return {"peak_distance_m_per_h": float(tot_dist.max())}


def fig_T1b(d: Data, save: Saver) -> dict:
    full = [n for n in nights(d) if n["full"]]
    if not full:
        return {}
    covs = [d.a_valid[:, (d.hb >= n["h0"]) & (d.hb <= n["h1"])].mean() for n in full]
    n = full[int(np.argmax(covs))]
    sel = (d.hb >= n["h0"]) & (d.hb <= n["h1"])
    M = len(d.mice)
    bin_s = 10
    fig, ax = plt.subplots(figsize=(16, M * 0.30 + 1.4))
    x0 = d.xh[sel][0]
    x1 = d.xh[sel][-1] + 1 / 3600
    for i in range(M):
        ax.imshow(ribbon_image(d, i, sel, bin_s), aspect="auto", interpolation="nearest", extent=(x0, x1, i + 0.86, i + 0.14), zorder=2)
    ax.set_xlim(x0, x1)
    ax.set_ylim(M, 0)
    ticks = [k for k in range(n["h0"], n["h1"] + 2)]
    ax.set_xticks(ticks, [f"{(d.hour_starts[0] + pd.Timedelta(hours=k)):%H:%M}" for k in ticks])
    mouse_yticks(ax, np.arange(M) + 0.5, d.mice, d)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="x", length=0)
    dot_legend(ax, [(c, CAT_COLORS[c]) for c in CATS], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(CATS), fontsize=8.5)
    headline(fig, f"One night up close: {n['label']}",
             f"10-second bins · dark phase {d.lights_off}–{d.lights_on} · the full night with the best coverage ({covs[int(np.argmax(covs))]:.0%})",
             y=1.0 + 0.45 / fig.get_figheight())
    save(fig, "T1b_timeline_one_night", f"Source: {d.a_source}. Each bin shows the region with the most seconds.")
    return {"zoom_night": n["label"]}


# ================================================================ A1
def fig_A1(d: Data, save: Saver) -> dict:
    share, rows = {}, []
    for w, mask in (("light", d.is_light), ("dark", ~d.is_light)):
        tot = mask.sum()
        share[w] = np.stack([((d.a_cat == c) & mask[None, :]).sum(axis=1) / tot for c in range(len(CATS))], axis=1)
        for i, m in enumerate(d.mice):
            rows.append({"mouse": d.alias[m], "card_id": m, "window": w, **{CATS[c]: share[w][i, c] for c in range(len(CATS))},
                         "sum": share[w][i].sum(), "window_seconds": int(tot), "has_data": bool(d.a_has[i])})
    tab = pd.DataFrame(rows)
    tab.to_csv(save.out / "A1_region_share.csv", index=False, encoding="utf-8-sig")
    M = len(d.mice)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.3 * M + 1.8), sharey=True)
    ypos = np.arange(M)
    for ax, (w, title) in zip(axes, (("light", f"Light phase ({d.lights_on}–{d.lights_off})"), ("dark", f"Dark phase ({d.lights_off}–{d.lights_on})"))):
        left = np.zeros(M)
        for c in range(len(CATS)):
            v = share[w][:, c] * 100
            ax.barh(ypos, v, left=left, height=0.74, color=CAT_COLORS[CATS[c]], edgecolor=BG, linewidth=0.9)
            left += v
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        pct_fmt(ax)
        ax.set_title(f"{title} · {(d.is_light if w == 'light' else ~d.is_light).sum() / 3600:.0f} h")
        ax.spines["left"].set_visible(False)
    mouse_yticks(axes[0], ypos, d.mice, d)
    axes[1].tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.subplots_adjust(top=1 - 0.95 / fig.get_figheight(), wspace=0.08)
    dot_legend(fig, [(c, CAT_COLORS[c]) for c in CATS], loc="lower left", ncol=len(CATS), bbox_to_anchor=(0.01, 1 - 0.55 / fig.get_figheight()))
    headline(fig, "Time budget by region", "Each bar = 100% of that mouse's time in the phase", y=1 + 0.05 / fig.get_figheight())
    low = (f"⚠ Only {fmt_pct(d.coverage_all)} of the record is tracked; almost everything is 'Not tracked'.\n" if d.coverage_all < 0.05 else "")
    save(fig, "A1_region_time_share",
         low + "Food = Food 1+2, Water = Water 1+2, Nest = Nest 1–4, Shelter = Shelter 1–6, Other region = maze / ramps / platform / toys / "
         f"nesting material, Open field = in no region, Not tracked = no identified position. Source: {d.a_source}.")
    return {"table": tab}


# ================================================================ A2
def fig_A2(d: Data, save: Saver) -> dict:
    food_min, water_min = per_hour(d, C_FOOD), per_hour(d, C_WATER)
    dates = sorted({h.date() for h in d.hour_starts})
    di = {dt: k for k, dt in enumerate(dates)}
    M = len(d.mice)
    ncol = 5
    nrow = math.ceil((M + 1) / ncol)
    mats = np.full((M, len(dates), 24), np.nan)
    for k, h in enumerate(d.hour_starts):
        if d.sec_per_hour[k] > 0:
            mats[:, di[h.date()], h.hour] = food_min[:, k]
    mats[~d.a_has] = np.nan
    vmax = max(float(np.nanpercentile(mats, 99)) if np.isfinite(mats).any() else 1.0, 1.0)
    norm = mcolors.Normalize(0, vmax)
    fig, axs = plt.subplots(nrow, ncol, figsize=(15, 2.05 * nrow + 0.4), sharex=True, sharey=True)
    axs = axs.ravel()
    for i, m in enumerate(d.mice):
        ax = axs[i]
        ax.imshow(mats[i], aspect="auto", cmap=SEQ, norm=norm, extent=(0, 24, len(dates), 0), interpolation="nearest")
        for a, b in ((0, _hh(d.lights_on)), (_hh(d.lights_off), 24)):
            ax.add_patch(Rectangle((a, -0.055), b - a, 0.04, transform=ax.get_xaxis_transform(), color="#5a5a5a", clip_on=False, lw=0))
        ax.tick_params(axis="x", length=0, pad=7)
        panel_title(ax, d, m, f"coverage {fmt_pct(d.a_cov_mouse[i])}")
        if not d.a_has[i]:
            ax.text(12, len(dates) / 2, "no tracking data", ha="center", va="center", fontsize=9, color=INK2)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_yticks(np.arange(len(dates)) + 0.5, [dt.strftime("%b %d") for dt in dates], fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axs[M:]:
        ax.axis("off")
    cax = axs[M].inset_axes([0.1, 0.55, 0.8, 0.1])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), cax=cax, orientation="horizontal")
    cb.set_label("minutes in food zone per hour", fontsize=8)
    cb.outline.set_visible(False)
    axs[M].text(0.1, 0.3, "dark bar under each panel = dark phase\nblank = hour not recorded\nrows = dates, columns = hour of day",
                transform=axs[M].transAxes, fontsize=8, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1))
    headline(fig, "Food-zone actogram", "Each panel is one mouse; each row is one day, 0–24 h", y=1.01)
    save(fig, "A2_actogram_food", f"Source: {d.a_source}. Colour scale capped at the 99th percentile. Minutes depend on tracking coverage "
         "(see B1); first and last hours are partial.")

    hod = np.array([h.hour for h in d.hour_starts])
    full = d.sec_per_hour >= 3000
    prof = {}
    has = np.flatnonzero(d.a_has)
    for name, arr in (("Food", food_min), ("Water", water_min)):
        pm = np.full((len(has), 24), np.nan)
        for hh in range(24):
            sel = (hod == hh) & full
            if sel.any():
                pm[:, hh] = arr[has][:, sel].mean(axis=1)
        prof[name] = pm
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axvspan(0, _hh(d.lights_on), color=DARKBG, lw=0, zorder=0)
    ax.axvspan(_hh(d.lights_off), 24, color=DARKBG, lw=0, zorder=0)
    x = np.arange(24) + 0.5
    out = {}
    for name in ("Food", "Water"):
        pm = prof[name]
        for r in pm:  # 个体细线（固定颜色太多会乱，这里用同类别的浅色）
            ax.plot(x, r, color=CAT_COLORS[name], lw=0.6, alpha=0.25, zorder=1)
        n = np.isfinite(pm).sum(axis=0)
        mu = np.nanmean(pm, axis=0)
        sem = np.nanstd(pm, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
        ax.fill_between(x, mu - sem, mu + sem, color=CAT_COLORS[name], alpha=0.22, lw=0, zorder=2)
        ax.plot(x, mu, color=CAT_COLORS[name], lw=2.4, zorder=3)
        ax.text(24.3, mu[-1], f"{name}", color=INK, fontsize=9, va="center", fontweight="bold")
        out[name] = mu
    k = int(np.nanargmax(out["Food"]))
    ax.annotate(f"peak {out['Food'][k]:.1f} min/h", (x[k], out["Food"][k]), xytext=(8, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_ylabel("minutes in zone per hour")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    headline(fig, "24-hour rhythm of food and water use",
             f"Mean ± SEM across {len(has)} mice (thick) and each mouse (thin); grey = dark phase", y=1.0)
    nod = [d.labels[i] for i in range(len(d.mice)) if not d.a_has[i]]
    save(fig, "A2b_24h_food_water", "Each mouse is first averaged over days at the same clock hour; hours under 50 min are excluded."
         + (f" Excluded (no tracking data): {', '.join(nod)}." if nod else ""))
    return {"profile": out, "food_min": food_min}


# ================================================================ A3
def fig_A3(d: Data, save: Saver) -> dict:
    hm = {e["mouse_id"]: e for e in d.heatmaps if e.get("window_type") == "run"}
    present = [m for m in d.mice if m in hm]
    if not present:
        return {"skipped": "no run window in heatmaps.json"}
    e0 = hm[present[0]]
    gw, gh, cw, ch = e0["grid_w"], e0["grid_h"], e0["cell_w_px"], e0["cell_h_px"]
    grids = {m: np.asarray(hm[m]["seconds"], float).reshape(gh, gw) for m in present}
    total = sum(grids.values())
    ext = (0, gw * cw, gh * ch, 0)  # y 向下：第 0 行在画面顶部

    def base(ax):
        if d.photo is not None:
            ax.imshow(d.photo, cmap="gray", extent=(0, d.W, d.H, 0), interpolation="bilinear")
            ax.imshow(np.zeros((2, 2)), cmap=mcolors.ListedColormap(["black"]), alpha=0.25, extent=(0, d.W, d.H, 0))
        ax.set_xlim(0, d.W)
        ax.set_ylim(d.H, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    pos = total[total > 0]
    norm = mcolors.LogNorm(vmin=max(pos.min(), 1.0) if len(pos) else 1, vmax=max(pos.max(), 10) if len(pos) else 10)
    fig, ax = plt.subplots(figsize=(9, 7.6))
    base(ax)
    ax.imshow(np.ma.masked_less_equal(total, 0), cmap=HEAT, norm=norm, extent=ext, alpha=0.72, interpolation="nearest", zorder=3)
    draw_regions(ax, d, labels=True)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=HEAT), ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(f"time spent (s, log scale; cell {cw:.0f}×{ch:.0f} px ≈ {cw / d.px_per_cm:.1f} cm)" if d.px_per_cm else "time spent (s, log)")
    cb.outline.set_visible(False)
    headline(fig, "Where the mice spend time", f"All {len(present)} mice pooled, whole record, over the arena photo", y=0.97)
    save(fig, "A3_heatmap_all", "Source: heatmaps.json (run window) on arena/photo.png; frame pixels, origin top-left, y down; "
         "white outlines = regions.json.")

    M = len(d.mice)
    ncol = 5
    nrow = math.ceil(M / ncol)
    allpos = np.concatenate([g[g > 0] for g in grids.values()])
    norm2 = mcolors.LogNorm(vmin=max(allpos.min(), 1.0) if len(allpos) else 1, vmax=max(allpos.max(), 10) if len(allpos) else 10)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.1 * nrow))
    axs = axs.ravel()
    for i, m in enumerate(d.mice):
        ax = axs[i]
        base(ax)
        if m in grids:
            ax.imshow(np.ma.masked_less_equal(grids[m], 0), cmap=HEAT, norm=norm2, extent=ext, alpha=0.75, interpolation="nearest", zorder=3)
        else:
            ax.text(0.5, 0.5, "no heatmap data", transform=ax.transAxes, ha="center", va="center", color="white", fontsize=9,
                    path_effects=[pe.withStroke(linewidth=2, foreground="#191919")])
        draw_regions(ax, d, labels=False, lw=0.5)
        panel_title(ax, d, m, f"coverage {fmt_pct(d.a_cov_mouse[i])}", fs=10)
    for ax in axs[M:]:
        ax.axis("off")
    cax = fig.add_axes([0.92, 0.25, 0.012, 0.5])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm2, cmap=HEAT), cax=cax)
    cb.set_label("time spent (s, log; one scale for all mice)")
    cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.01, right=0.9, top=0.95, bottom=0.01, wspace=0.04, hspace=0.14)
    headline(fig, "Arena heatmap per mouse", "Same colour scale in every panel", y=0.965)
    save(fig, "A3b_heatmap_per_mouse")
    return {"mice_in_heatmaps": len(present)}


# ================================================================ A4
def stays(d: Data, args):
    present = list(dict.fromkeys(r["group"] for r in d.regions))
    order = [g for g, _ in GROUP_PATTERNS]
    groups = [g for g in order if g in present] + [g for g in present if g not in order]
    gidx = np.array([groups.index(r["group"]) for r in d.regions] + [-1], np.int16)
    out = []
    for i in range(len(d.mice)):
        g = np.where(d.a_valid[i], gidx[d.a_region_idx[i]], -1)
        idx = np.flatnonzero(g >= 0)
        if not len(idx):
            out.append(pd.DataFrame(columns=["g", "s", "e", "dur"]))
            continue
        gv = g[idx]
        brk = np.r_[True, (gv[1:] != gv[:-1]) | (np.diff(idx) > args.merge_gap + 1)]
        st = np.flatnonzero(brk)
        en = np.r_[st[1:] - 1, len(idx) - 1]
        df = pd.DataFrame({"g": gv[st], "s": idx[st], "e": idx[en]})
        df["dur"] = df["e"] - df["s"] + 1
        out.append(df[df["dur"] >= args.min_stay].reset_index(drop=True))
    return groups, out


def fig_A4(d: Data, save: Saver, args) -> dict:
    groups, st = stays(d, args)
    G = len(groups)
    T = np.zeros((G, G))
    for df in st:
        if len(df) < 2:
            continue
        a, b = df.iloc[:-1], df.iloc[1:]
        ok = (a["g"].to_numpy() != b["g"].to_numpy()) & ((b["s"].to_numpy() - a["e"].to_numpy()) <= args.max_transition_gap)
        np.add.at(T, (a["g"].to_numpy()[ok].astype(int), b["g"].to_numpy()[ok].astype(int)), 1)
    rows = T.sum(axis=1)
    P = np.divide(T, rows[:, None], out=np.full_like(T, np.nan), where=rows[:, None] > 0)
    pd.DataFrame(P, index=groups, columns=groups).to_csv(save.out / "A4_transition_prob.csv", encoding="utf-8-sig")
    pd.DataFrame(T, index=groups, columns=groups).astype(int).to_csv(save.out / "A4_transition_counts.csv", encoding="utf-8-sig")

    fi = groups.index("Food") if "Food" in groups else None
    vis = []
    for i, df in enumerate(st):
        f = df[df["g"] == fi] if fi is not None else df.iloc[0:0]
        vis.append({"mouse": d.labels[i], "card_id": d.mice[i], "food_visits": len(f),
                    "mean_stay_s": float(f["dur"].mean()) if len(f) else np.nan, "coverage": d.a_cov_mouse[i]})
    vis = pd.DataFrame(vis)
    if d.features is not None:
        food_ids = {r["id"] for r in d.regions if r["cat"] == C_FOOD}
        f = d.features
        fr = f[(f["subject_type"] == "region") & (f["window_type"] == "run") & (f["feature_id"] == "region_entries")].copy()
        sp = fr["subject_id"].str.split("|", n=1, expand=True)
        fr["mouse"], fr["rid"] = sp[0], sp[1]
        vis["features_food_entries"] = vis["card_id"].map(fr[fr["rid"].isin(food_ids)].groupby("mouse")["value"].sum())
    vis.to_csv(save.out / "A4_food_visits.csv", index=False, encoding="utf-8-sig")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1.05, 1]})
    vmax = max(np.nanmax(P) if np.isfinite(P).any() else 1, 0.05)
    ax.imshow(np.ma.masked_invalid(P), cmap=SEQ, vmin=0, vmax=vmax)
    for a in range(G):
        for b in range(G):
            if a == b:
                ax.text(b, a, "—", ha="center", va="center", fontsize=7, color=INK2)
            elif np.isfinite(P[a, b]):
                ax.text(b, a, f"{P[a, b]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if P[a, b] > 0.55 * vmax else INK, fontweight="bold" if P[a, b] == np.nanmax(P[a]) else "normal")
    ax.set_xticks(range(G), groups, rotation=35, ha="right")
    ax.set_yticks(range(G), [f"{g}  (n={int(rows[k]):,})" for k, g in enumerate(groups)])
    ax.set_xlabel("to (next region group)")
    ax.set_ylabel("from")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"Transition probability ({int(T.sum()):,} transitions)")

    v = vis.dropna(subset=["mean_stay_s"])
    cols = [d.mcol[m] for m in v["card_id"]]
    ax2.scatter(v["food_visits"], v["mean_stay_s"], s=70, c=cols, edgecolor=BG, linewidth=1.5, zorder=3)
    ax2.grid(color=GRIDC, lw=0.6)
    ax2.set_xlabel("food-zone visits (whole record)")
    ax2.set_ylabel("mean stay per visit (s)")
    ax2.set_title("Food-zone visits vs mean stay, one dot per mouse")
    if len(v):
        ax2.set_xlim(0, v["food_visits"].max() * 1.12 + 1)
        ax2.set_ylim(0, v["mean_stay_s"].max() * 1.18 + 1)
        repel_labels(ax2, v["food_visits"].to_numpy(float), v["mean_stay_s"].to_numpy(float), v["mouse"].tolist())
    fig.tight_layout()
    headline(fig, "How mice move between regions", "Left: from row to column, bold = most likely next region · Right: how often vs how long at the food")
    save(fig, "A4_transitions_food_visits",
         f"Source: {d.a_source}. Stay = ≥{args.min_stay} s in one region group (gaps ≤{args.merge_gap} s bridged); transition = consecutive "
         f"stays in different groups ≤{args.max_transition_gap} s apart. Counts depend on coverage.")
    return {"transitions": int(T.sum()), "visits": vis}


# ================================================================ S  个体稳定性
def icc1(X: np.ndarray):
    """One-way random-effects ICC(1,1) with 95 % CI (McGraw & Wong). X: individuals × repeats, complete data."""
    n, k = X.shape
    gm = X.mean()
    rm = X.mean(axis=1)
    msb = k * ((rm - gm) ** 2).sum() / (n - 1)
    msw = ((X - rm[:, None]) ** 2).sum() / (n * (k - 1))
    icc = (msb - msw) / (msb + (k - 1) * msw)
    F = msb / msw if msw > 0 else np.inf
    fl = F / stats.f.ppf(0.975, n - 1, n * (k - 1))
    fu = F * stats.f.ppf(0.975, n * (k - 1), n - 1)
    return icc, (fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1)


def kendall_w(X: np.ndarray):
    """Kendall's W: rank agreement of k nights (judges) over n mice (objects)."""
    n, k = X.shape
    R = np.apply_along_axis(stats.rankdata, 0, X).sum(axis=1)
    S = ((R - R.mean()) ** 2).sum()
    W = 12 * S / (k ** 2 * (n ** 3 - n))
    chi = k * (n - 1) * W
    return W, stats.chi2.sf(chi, n - 1)


def stability_table(d: Data) -> tuple[list[dict], dict]:
    full = [n for n in nights(d) if n["full"]]
    dist = mouse_hour_feature(d, "distance_cm") / 100.0
    covf = mouse_hour_feature(d, "coverage")
    rv = mouse_hour_feature(d, "readers_visited")
    hours_len = d.sec_per_hour / 3600.0
    metrics = {
        "Food-zone time": ("% of tracked time", None),
        "Water-zone time": ("% of tracked time", None),
        "Distance": ("m per tracked hour", None),
        "RFID readers visited": ("readers per hour", None),
    }
    vals = {k: np.full((len(d.mice), len(full)), np.nan) for k in metrics}
    for j, n in enumerate(full):
        hs = np.arange(n["h0"], n["h1"] + 1)
        sel = (d.hb >= n["h0"]) & (d.hb <= n["h1"])
        for i in range(len(d.mice)):
            vs = d.a_valid[i, sel].sum()
            if d.a_has[i] and vs > 600:
                vals["Food-zone time"][i, j] = (d.a_cat[i, sel] == C_FOOD).sum() / vs * 100
                vals["Water-zone time"][i, j] = (d.a_cat[i, sel] == C_WATER).sum() / vs * 100
                tracked_h = np.nansum(covf[i, hs] * hours_len[hs])
                if tracked_h > 0.5:
                    vals["Distance"][i, j] = np.nansum(dist[i, hs]) / tracked_h
            r = rv[i, hs]
            if np.isfinite(r).any() and np.nansum(r) > 0:
                vals["RFID readers visited"][i, j] = np.nanmean(r)
    res = {}
    for k, X in vals.items():
        ok = np.isfinite(X).all(axis=1)
        Xo = X[ok]
        if len(Xo) >= 3 and Xo.shape[1] >= 2:
            icc, lo, hi = icc1(Xo)
            W, p = kendall_w(Xo)
            res[k] = {"icc": float(icc), "icc_lo": float(lo), "icc_hi": float(hi), "kendall_w": float(W), "p": float(p),
                      "n_mice": int(ok.sum()), "n_nights": int(X.shape[1]), "unit": metrics[k][0]}
    return full, {"values": vals, "stats": res}


def fig_S(d: Data, save: Saver) -> dict:
    full, st = stability_table(d)
    if len(full) < 2:
        return {"skipped": "fewer than 2 full nights"}
    vals, res = st["values"], st["stats"]
    rows = []
    for k, X in vals.items():
        for i, m in enumerate(d.mice):
            for j, n in enumerate(full):
                rows.append({"metric": k, "mouse": d.alias[m], "night": j + 1, "night_label": n["label"], "value": X[i, j]})
    pd.DataFrame(rows).to_csv(save.out / "S_stability_values.csv", index=False, encoding="utf-8-sig")

    names = list(vals)
    fig, axs = plt.subplots(2, 2, figsize=(14, 10.5))
    xs = np.arange(len(full)) + 1
    for ax, k in zip(axs.ravel(), names):
        X = vals[k]
        for i, m in enumerate(d.mice):
            if np.isfinite(X[i]).any():
                ax.plot(xs, X[i], color=d.mcol[m], lw=1.5, marker="o", ms=4.5, mec=BG, mew=0.8, zorder=3, alpha=0.95)
        ok = np.isfinite(X).all(axis=1)
        if ok.any():
            ax.plot(xs, np.nanmean(X[ok], axis=0), color=INK, lw=3.0, alpha=0.55, zorder=2, solid_capstyle="round")
        ax.set_xticks(xs, [f"Night {j}\n{n['label']}" for j, n in zip(xs, full)], fontsize=7.5)
        ax.set_xlim(0.8, len(full) + 0.75)
        ax.grid(axis="y", color=GRIDC, lw=0.6)
        ax.set_ylabel(res.get(k, {}).get("unit", ""))
        ax.set_title(k, fontsize=11)
        end_labels(ax, xs[-1], X[:, -1], [d.alias[m] for m in d.mice], [d.mcol[m] for m in d.mice], fs=7)
        if k in res:
            r = res[k]
            ptxt = "p < 0.001" if r["p"] < 0.001 else f"p = {r['p']:.3f}"
            ax.text(1.0, 1.015, f"ICC {r['icc']:.2f} [{r['icc_lo']:.2f}–{r['icc_hi']:.2f}]   ·   Kendall's W {r['kendall_w']:.2f}, {ptxt}",
                    transform=ax.transAxes, va="bottom", ha="right", fontsize=8.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRIDC, lw=0.8))
    fig.tight_layout(h_pad=2.5)
    headline(fig, "Are individual differences stable from night to night?",
             f"One line per mouse across {len(full)} full dark phases; thick grey = group mean", y=1.0)
    save(fig, "S1_individual_stability",
         "ICC(1): share of night-to-night variance due to stable differences between mice (0 = none, 1 = perfectly stable), "
         "with 95% CI. Kendall's W: agreement of the mouse ranking across nights (0 = random, 1 = identical). Distance is "
         "normalised by tracked time; food / water are % of tracked time.")

    # Bump chart：两项指标的逐晚排名
    picks = [k for k in ("Food-zone time", "Distance") if k in res]
    fig, axs = plt.subplots(1, len(picks), figsize=(7.2 * len(picks), 0.34 * len(d.mice) + 2.4), squeeze=False)
    for ax, k in zip(axs[0], picks):
        X = vals[k]
        ok = np.isfinite(X).all(axis=1)
        idx = np.flatnonzero(ok)
        R = np.apply_along_axis(lambda c: stats.rankdata(-c, method="ordinal"), 0, X[ok])  # 1 = 最高
        for r_i, i in zip(R, idx):
            m = d.mice[i]
            ax.plot(xs, r_i, color=d.mcol[m], lw=2.6, marker="o", ms=7, mec=BG, mew=1.2, solid_capstyle="round", zorder=3)
            ax.text(xs[0] - 0.12, r_i[0], d.alias[m], ha="right", va="center", fontsize=8, color=INK)
            ax.text(xs[-1] + 0.12, r_i[-1], d.alias[m], ha="left", va="center", fontsize=8, color=INK)
        ax.set_ylim(len(idx) + 0.6, 0.4)
        ax.set_yticks([1, len(idx)], ["rank 1\n(highest)", f"rank {len(idx)}"], fontsize=7.5)
        ax.set_xticks(xs, [f"Night {j}" for j in xs])
        ax.set_xlim(0.45, len(full) + 0.55)
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        r = res[k]
        ax.set_title(f"{k} rank  ·  Kendall's W = {r['kendall_w']:.2f}", fontsize=11)
    fig.tight_layout()
    headline(fig, "Who stays on top?", "Each mouse's rank among the group, night by night", y=1.0)
    save(fig, "S2_rank_bump", "Rank 1 = highest value that night. Lines that stay flat = stable individual differences.")
    return {"nights": [n["label"] for n in full], "stats": res}



# ================================================================ S3–S5  指标筛选：哪些个体差异稳定、哪些随天数变化；社交网络
FAMILY_STYLE = {  # 颜色 + 形状双编码（7 类在散点里颜色必然有相近的，靠形状和直标补）
    "Activity": ("#257de0", "o"), "Space": ("#f47230", "s"), "Hiding": ("#3b3355", "D"), "Social": ("#00b894", "^"),
    "Dominance": ("#ec4647", "v"), "RFID": ("#6a4ce2", "P"), "QC": ("#9a9a9a", "X"),
}
ZERO_SUM = {"David's score"}


def phase_windows(d: Data) -> dict:
    f = d.features
    w = f[(f["subject_type"] == "mouse") & f["window_type"].isin(["light", "dark"])][["window_type", "window_start", "window_end"]] \
        .drop_duplicates().sort_values("window_start")
    out = {"dark": [], "light": []}
    for ph in out:
        wp = w[w["window_type"] == ph]
        if not len(wp):
            continue
        full = (wp["window_end"] - wp["window_start"]) >= 0.95 * (wp["window_end"] - wp["window_start"]).max()
        for _, r in wp[full].iterrows():
            a = pd.to_datetime(r["window_start"], unit="s", utc=True).tz_convert(d.tz)
            b = pd.to_datetime(r["window_end"], unit="s", utc=True).tz_convert(d.tz)
            out[ph].append({"ws": float(r["window_start"]), "we": float(r["window_end"]),
                            "label": f"{a:%b %d}→{b:%d}" if ph == "dark" else f"{a:%b %d}"})
    return out


def davids_score(pairs, mice) -> dict:
    idx = {m: i for i, m in enumerate(mice)}
    n = len(mice)
    W = np.zeros((n, n))
    for a, b in pairs:
        if a in idx and b in idx and a != b:
            W[idx[a], idx[b]] += 1
    tot = W + W.T
    P = np.divide(W, tot, out=np.zeros_like(W), where=tot > 0)
    w, l = P.sum(1), P.sum(0)
    return dict(zip(mice, w + P @ w - l - P.T @ l))


def bh(p) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        ps = p[ok]
        o = np.argsort(ps)
        r = ps[o] * len(ps) / (np.arange(len(ps)) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty_like(ps)
        qq[o] = np.minimum(r, 1)
        q[ok] = qq
    return q


def screen_table(d: Data, args):
    """Value of every metric for every mouse in every complete light / dark phase (long table)."""
    f = d.features
    wins = phase_windows(d)
    rows = []
    mf = f[(f["subject_type"] == "mouse") & f["window_type"].isin(["light", "dark"])]
    mp = mf.pivot_table(index=["subject_id", "window_start"], columns="feature_id", values="value")
    rv = mouse_hour_feature(d, "readers_visited")
    hour_ws = d.h0_unix + np.arange(d.nH) * 3600.0
    groups, st = stays(d, args)
    fi = groups.index("Food") if "Food" in groups else None
    reg = f[(f["subject_type"] == "region") & f["window_type"].isin(["light", "dark"]) & (f["feature_id"] == "region_hidden_s")].copy()
    sp = reg["subject_id"].str.split("|", n=1, expand=True)
    reg["mouse"], reg["cat"] = sp[0], sp[1].map({r["id"]: r["cat"] for r in d.regions})
    reg["ws"] = reg["window_start"].round()
    hid = reg.groupby(["mouse", "ws", "cat"])["value"].sum()
    pf = f[(f["subject_type"] == "pair") & f["window_type"].isin(["light", "dark"])].copy()
    sp = pf["subject_id"].str.split("|", n=1, expand=True)
    pf["a"], pf["b"] = sp[0], sp[1]
    pf = pf[pf["a"].isin(d.mice) & pf["b"].isin(d.mice)]
    pf["ws"] = pf["window_start"].round()
    ev_path = Path(args.data_dir) / "events.csv"
    ch = pd.DataFrame(columns=["start_t", "mice"])
    if ev_path.exists():
        ev = read_csv_bom(ev_path, usecols=["type", "start_t", "mice"])
        ch = ev[ev["type"] == "chase"]
    pair_tabs = {}

    def add(metric, fam, ph, k, m, v, unit):
        rows.append({"metric": metric, "family": fam, "phase": ph, "win": k, "mouse": d.alias[m], "value": v, "unit": unit})

    for ph, wl in wins.items():
        for k, w in enumerate(wl):
            ws, we = w["ws"], w["we"]
            H = (we - ws) / 3600
            sel = (d.grid >= ws) & (d.grid < we)
            idx = np.flatnonzero(sel)
            i0, i1 = idx[0], idx[-1]
            hsel = (hour_ws >= ws - 1) & (hour_ws < we - 1)
            pw = pf[pf["ws"] == round(ws)].pivot_table(index=["a", "b"], columns="feature_id", values="value")
            pair_tabs[(ph, k)] = pw
            cw = ch[(ch["start_t"] >= ws) & (ch["start_t"] < we)]
            ds = davids_score([tuple(x.split("|")[:2]) for x in cw["mice"].astype(str)], d.mice)
            for i, m in enumerate(d.mice):
                r = mp.loc[(m, ws)] if (m, ws) in mp.index else None
                cov = float(r["coverage"]) if r is not None else np.nan
                trk = cov * H
                ok = r is not None and trk > 0.5
                add("Distance per tracked h", "Activity", ph, k, m, r["distance_cm"] / 100 / trk if ok else np.nan, "m/h")
                add("Active time", "Activity", ph, k, m, r["active_ratio"] * 100 if ok else np.nan, "% of tracked")
                add("Mean speed", "Activity", ph, k, m, r["speed_mean"] if ok else np.nan, "cm/s")
                add("Top speed (p95)", "Activity", ph, k, m, r["speed_p95"] if ok else np.nan, "cm/s")
                add("Immobile bout length", "Activity", ph, k, m, r["immobile_bout_mean_s"] if ok else np.nan, "s")
                add("Immobile bouts per tracked h", "Activity", ph, k, m, r["immobile_bouts"] / trk if ok else np.nan, "/h")
                add("RFID readers visited", "RFID", ph, k, m, np.nanmean(rv[i, hsel]) if np.isfinite(rv[i, hsel]).any() else np.nan, "readers/h")
                add("RFID reads per h", "RFID", ph, k, m, r["reader_reads"] / H if r is not None else np.nan, "/h")
                vs = d.a_valid[i, sel].sum()
                for c, name in ((C_FOOD, "Food-zone time"), (C_WATER, "Water-zone time"), (C_SHELTER, "Shelter time"),
                                (C_NONE, "Open-field time"), (C_OTHER, "Other-region time")):
                    add(name, "Space", ph, k, m, (d.a_cat[i, sel] == c).sum() / vs * 100 if vs > 600 else np.nan, "% of tracked")
                fv = st[i]
                fv = fv[(fv["g"] == fi) & (fv["s"] >= i0) & (fv["s"] <= i1)] if fi is not None else fv.iloc[0:0]
                add("Food visits per tracked h", "Space", ph, k, m, len(fv) / (vs / 3600) if vs > 600 else np.nan, "/h")
                add("Food visit length", "Space", ph, k, m, float(fv["dur"].mean()) if len(fv) else np.nan, "s")
                add("Hidden in nest", "Hiding", ph, k, m, hid.get((m, round(ws), C_NEST), 0.0) / (we - ws) * 100, "% of phase")
                add("Hidden in shelter", "Hiding", ph, k, m, hid.get((m, round(ws), C_SHELTER), 0.0) / (we - ws) * 100, "% of phase")
                if len(pw):
                    mine = pw[(pw.index.get_level_values(0) == m) | (pw.index.get_level_values(1) == m)]
                    is_a = mine.index.get_level_values(0) == m
                    for fid, name in (("copresence_ratio", "Co-presence"), ("body_contact_ratio", "Body contact"),
                                      ("nose_nose_ratio", "Nose-to-nose"), ("approach_ratio", "Approach"),
                                      ("speed_correlation", "Speed synchrony")):
                        if fid in mine:
                            add(name, "Social", ph, k, m, mine[fid].mean() * (100 if fid != "speed_correlation" else 1),
                                "% of both tracked" if fid != "speed_correlation" else "r")
                    if "sniff_a_to_b" in mine:
                        given = np.r_[mine["sniff_a_to_b"][is_a], mine["sniff_b_to_a"][~is_a]]
                        add("Anogenital sniffing given", "Social", ph, k, m, np.nanmean(given) * 100, "% of both tracked")
                    if "mean_distance_cm" in mine:
                        add("Distance to others", "Social", ph, k, m, mine["mean_distance_cm"].mean(), "cm")
                add("Chases given per h", "Dominance", ph, k, m, r["chase_count"] / H if r is not None else np.nan, "/h")
                add("Chased per h", "Dominance", ph, k, m, r["chased_count"] / H if r is not None else np.nan, "/h")
                if len(cw) >= 20:
                    add("David's score", "Dominance", ph, k, m, ds.get(m, np.nan), "score")
                add("Tracking coverage", "QC", ph, k, m, cov * 100, "%")
    return pd.DataFrame(rows), wins, pair_tabs


def screen_stats(tab: pd.DataFrame) -> pd.DataFrame:
    res = []
    for (metric, ph), g in tab.groupby(["metric", "phase"]):
        X = g.pivot(index="mouse", columns="win", values="value").to_numpy(float)
        ok = np.isfinite(X).all(axis=1)
        Xo = X[ok]
        if len(Xo) < 6 or Xo.shape[1] < 3 or np.nanstd(Xo) == 0:
            continue
        icc, lo, hi = icc1(Xo)
        W, pW = kendall_w(Xo)
        mice_ok = g.pivot(index="mouse", columns="win", values="value").index[ok]
        loo = [icc1(np.delete(Xo, j, axis=0))[0] for j in range(len(Xo))]
        j_inf = int(np.argmin(loo))  # 去掉后 ICC 降得最多的那只
        days = np.arange(Xo.shape[1], dtype=float)
        slopes = np.polyfit(days, Xo.T, 1)[0]
        gm = Xo.mean()
        trend = np.nan if metric in ZERO_SUM or gm == 0 else slopes.mean() / abs(gm) * 100
        pT = np.nan if metric in ZERO_SUM else (stats.wilcoxon(slopes).pvalue if np.any(slopes != 0) else 1.0)
        res.append({"metric": metric, "family": g["family"].iloc[0], "phase": ph, "unit": g["unit"].iloc[0], "n_mice": int(ok.sum()),
                    "n_windows": int(Xo.shape[1]), "icc": icc, "icc_lo": lo, "icc_hi": hi, "kendall_w": W, "p_w": pW,
                    "icc_without_most_influential": loo[j_inf], "most_influential_mouse": mice_ok[j_inf],
                    "trend_pct_per_day": trend, "p_trend": pT, "mean": gm,
                    "first": Xo[:, 0].mean(), "last": Xo[:, -1].mean()})
    r = pd.DataFrame(res)
    r["q_w"] = bh(r["p_w"])
    r["q_trend"] = bh(r["p_trend"])
    return r.sort_values(["phase", "icc"], ascending=[True, False])


def fig_S3(d: Data, save: Saver, st: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.6), sharey=True)
    lim = np.nanmax(np.abs(st.loc[st["family"] != "QC", "trend_pct_per_day"])) * 1.18
    for ax, ph, title in zip(axs, ("dark", "light"), ("Dark phase (active)", "Light phase (resting)")):
        g = st[st["phase"] == ph]
        ax.axvspan(0.5, 1.02, color="#eef4fb", lw=0, zorder=0)
        ax.axhline(0, color=AXISC, lw=0.8, zorder=1)
        for _, r in g.iterrows():
            col, mk = FAMILY_STYLE[r["family"]]
            y = r["trend_pct_per_day"] if np.isfinite(r["trend_pct_per_day"]) else 0.0
            sig = np.isfinite(r["q_trend"]) and r["q_trend"] < 0.05
            ax.scatter(r["icc"], y, s=70, marker=mk, facecolor=col if sig else BG, edgecolor=col, linewidth=1.6, zorder=3)
        labs = g.assign(y=g["trend_pct_per_day"].fillna(0))
        repel_labels(ax, labs["icc"].to_numpy(float), labs["y"].to_numpy(float), labs["metric"].tolist(), fs=7)
        ax.set_xlim(-0.35, 1.02)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("stability across days: ICC (0 = no lasting individual differences, 1 = perfectly stable)")
        ax.grid(color=GRIDC, lw=0.5)
        ax.set_title(title, fontsize=11.5)
        ax.text(0.99, 0.02, "stable individual trait →", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#2370cd")
        ax.text(0.01, 0.98, "↑ increases over days", transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK2)
        ax.text(0.01, 0.02, "↓ decreases over days", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK2)
    axs[0].set_ylabel("group trend: mean change per day (% of the metric's mean)")
    h = [Line2D([], [], ls="", marker=mk, ms=8, mfc=c, mec=c, label=fam) for fam, (c, mk) in FAMILY_STYLE.items()]
    h += [Line2D([], [], ls="", marker="o", ms=8, mfc=INK2, mec=INK2, label="filled = trend significant (FDR q < 0.05)"),
          Line2D([], [], ls="", marker="o", ms=8, mfc=BG, mec=INK2, label="open = no significant trend")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.01, 0.95), ncol=len(h), fontsize=8.5, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    nn = int(st["n_mice"].max())
    headline(fig, "Which behaviours are stable traits, and which change over the days?",
             f"Each point is one metric; {nn} mice × {int(st['n_windows'].max())} full nights / days")
    save(fig, "S3_stability_trend_map",
         "ICC(1) across the full dark phases (left) or light phases (right). Trend = mean per-mouse linear slope across days, as % of the "
         "metric's mean; tested with a Wilcoxon signed-rank test on the slopes, Benjamini–Hochberg FDR over all metrics. "
         "Tracking coverage (QC) is shown so a trend in it can be told apart from a behavioural trend.")


def fig_S4(d: Data, save: Saver, tab: pd.DataFrame, st: pd.DataFrame, wins: dict) -> list:
    beh = st[~st["family"].isin(["QC", "RFID"])]  # RFID 只当旁证（它主要反映“出来活动的时间”，和可见比例 r≈0.86）
    stable = beh[(beh["q_w"] < 0.05)].sort_values("icc", ascending=False).head(3)
    trend = beh[beh["q_trend"] < 0.05].assign(a=lambda x: x["trend_pct_per_day"].abs()).sort_values("a", ascending=False)
    trend = trend[~trend.set_index(["metric", "phase"]).index.isin(stable.set_index(["metric", "phase"]).index)].head(3)
    picks = [("stable", r) for _, r in stable.iterrows()] + [("trend", r) for _, r in trend.iterrows()]
    if not picks:
        return []
    ncol = 3
    nrow = math.ceil(len(picks) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(15, 4.6 * nrow), squeeze=False)
    for ax in axs.ravel()[len(picks):]:
        ax.axis("off")
    out = []
    for ax, (kind, r) in zip(axs.ravel(), picks):
        g = tab[(tab["metric"] == r["metric"]) & (tab["phase"] == r["phase"])]
        X = g.pivot(index="mouse", columns="win", values="value")
        xs = np.arange(X.shape[1]) + 1
        for mname, row in X.iterrows():
            m = next(mm for mm in d.mice if d.alias[mm] == mname)
            ax.plot(xs, row.to_numpy(float), color=d.mcol[m], lw=1.5, marker="o", ms=4, mec=BG, mew=0.7, alpha=0.95, zorder=3)
        ax.plot(xs, X.mean(axis=0).to_numpy(float), color=INK, lw=3.2, alpha=0.6, zorder=2, solid_capstyle="round")
        wl = wins[r["phase"]]
        ax.set_xticks(xs, [w["label"] for w in wl], fontsize=7.5)
        ax.set_xlim(0.8, len(xs) + 0.6)
        ax.grid(axis="y", color=GRIDC, lw=0.6)
        ax.set_ylabel(r["unit"])
        ph = "night" if r["phase"] == "dark" else "day"
        ax.set_title(f"{r['metric']} ({ph})", fontsize=10.5)
        last = X.iloc[:, -1]
        ext = list(last.nlargest(3).index) + list(last.nsmallest(3).index)  # 只标两端各 3 只，避免一大串引线
        end_labels(ax, xs[-1], last[ext].to_numpy(float), ext, [d.mcol[next(mm for mm in d.mice if d.alias[mm] == a)] for a in ext], fs=7)
        if kind == "stable":
            txt = (f"STABLE TRAIT · ICC {r['icc']:.2f} [{r['icc_lo']:.2f}–{r['icc_hi']:.2f}] · W {r['kendall_w']:.2f} · "
                   f"without {r['most_influential_mouse']}: ICC {r['icc_without_most_influential']:.2f}")
            col = "#2370cd"
        else:
            txt = f"TREND · {r['trend_pct_per_day']:+.0f}% per day · q = {r['q_trend']:.3f} · mean {r['first']:.3g} → {r['last']:.3g}"
            col = "#c0392b"
        ax.text(0.0, 1.10, txt, transform=ax.transAxes, fontsize=7.8, color=col, fontweight="bold", va="bottom")
        out.append({"kind": kind, "metric": r["metric"], "phase": r["phase"]})
    fig.tight_layout(h_pad=3.0)
    headline(fig, "The clearest stable traits and the clearest day-to-day trends",
             "One line per mouse (own colour); thick grey = group mean")
    save(fig, "S4_highlights", "Picked automatically from S3: top 3 by ICC among metrics with a significant Kendall's W, "
         "and top 3 by |trend| among metrics with a significant trend (FDR q < 0.05).")
    return out


def fig_S5(d: Data, save: Saver, pair_tabs: dict, wins: dict) -> dict:
    feats = [("copresence_ratio", "Co-presence"), ("body_contact_ratio", "Body contact"), ("contact_ratio", "Contact"),
             ("nose_nose_ratio", "Nose-to-nose"), ("speed_correlation", "Speed synchrony"), ("approach_ratio", "Approach")]
    cons = []
    mats = {}
    for ph in ("dark", "light"):
        tabs = [pair_tabs[(ph, k)] for k in range(len(wins[ph])) if (ph, k) in pair_tabs and len(pair_tabs[(ph, k)])]
        if len(tabs) < 2:
            continue
        for fid, name in feats:
            if not all(fid in t for t in tabs):
                continue
            M_ = pd.concat([t[fid] for t in tabs], axis=1).dropna()
            rs = [stats.spearmanr(M_.iloc[:, a], M_.iloc[:, b])[0] for a in range(M_.shape[1]) for b in range(a + 1, M_.shape[1])]
            cons.append({"metric": name, "fid": fid, "phase": ph, "r": float(np.mean(rs)), "r_min": float(np.min(rs)), "r_max": float(np.max(rs)),
                         "n_pairs": len(M_)})
            mats[(ph, fid)] = M_.mean(axis=1)
    c = pd.DataFrame(cons)
    if not len(c):
        return {}
    best = c.sort_values("r", ascending=False).iloc[0]
    vec = mats[(best["phase"], best["fid"])]
    M = len(d.mice)
    A = np.full((M, M), np.nan)
    for (a, b), v in vec.items():
        if a in d.mice and b in d.mice:
            i, j = d.mice.index(a), d.mice.index(b)
            A[i, j] = A[j, i] = v

    fig = plt.figure(figsize=(17, 6.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.25], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    names = [n for _, n in feats if n in set(c["metric"])]
    y = np.arange(len(names))
    for off, ph, col in ((-0.18, "dark", "#2370cd"), (0.18, "light", "#f2a600")):
        cc = c[c["phase"] == ph].set_index("metric").reindex(names)
        ax.barh(y + off, cc["r"], height=0.34, color=col, label="nights" if ph == "dark" else "days", zorder=2)
        ax.errorbar(cc["r"], y + off, xerr=[cc["r"] - cc["r_min"], cc["r_max"] - cc["r"]], fmt="none", ecolor=INK2, lw=0.8, capsize=2, zorder=3)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.axvline(0, color=AXISC, lw=0.8)
    ax.set_xlabel("pair-level consistency between days (mean Spearman r, range)")
    ax.grid(axis="x", color=GRIDC, lw=0.6)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Is 'who is with whom' the same every day?")

    ax2 = fig.add_subplot(gs[1])
    vals = A * (100 if best["fid"] != "speed_correlation" else 1)
    im = ax2.imshow(vals, cmap=SEQ, interpolation="nearest")
    ax2.set_xticks(range(M), d.labels, rotation=90, fontsize=7)
    ax2.set_yticks(range(M), d.labels, fontsize=7)
    for t, m in zip(ax2.get_xticklabels(), d.mice):
        t.set_color(INK)
    for s_ in ax2.spines.values():
        s_.set_visible(False)
    ax2.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    unit = "%" if best["fid"] != "speed_correlation" else "r"
    cb.set_label(f"{best['metric']} ({unit}, mean of all {'nights' if best['phase'] == 'dark' else 'days'})")
    ax2.set_title(f"{best['metric']} for every pair")

    ax3 = fig.add_subplot(gs[2])
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, M, endpoint=False)
    P = np.c_[np.cos(ang), np.sin(ang)]
    iu = np.triu_indices(M, 1)
    v = A[iu]
    thr = np.nanpercentile(v, 80)
    vmax = np.nanmax(v)
    order = np.argsort(np.nan_to_num(v, nan=-np.inf))
    for k in order:
        i, j = iu[0][k], iu[1][k]
        if not np.isfinite(v[k]) or v[k] < thr:
            continue
        t = (v[k] - thr) / max(vmax - thr, 1e-9)
        ax3.plot(P[[i, j], 0], P[[i, j], 1], color=mix("#9dc8f7", "#0e3d7e", t), lw=0.8 + 4.2 * t, alpha=0.85, zorder=2, solid_capstyle="round")
    strength = np.nansum(A, axis=1)
    sz = 120 + 520 * (strength - strength.min()) / max(np.ptp(strength), 1e-9)
    ax3.scatter(P[:, 0], P[:, 1], s=sz, c=[d.mcol[m] for m in d.mice], edgecolor=BG, linewidth=2, zorder=3)
    for (x, y_), m in zip(P, d.mice):
        ax3.text(x * 1.17, y_ * 1.17, d.alias[m], ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold")
    ax3.set_xlim(-1.35, 1.35)
    ax3.set_ylim(-1.3, 1.3)
    ax3.set_aspect("equal")
    ax3.axis("off")
    ax3.set_title(f"Strongest 20% of pairs ({best['metric']}); dot size = total")
    headline(fig, "Social structure", f"Most consistent pair metric: {best['metric']} in the {'dark' if best['phase'] == 'dark' else 'light'} phase "
             f"(mean r = {best['r']:.2f} between {'nights' if best['phase'] == 'dark' else 'days'})")
    save(fig, "S5_social_network", "Pair features from features.csv (both mice tracked). Consistency = Spearman correlation of the "
         f"{int(best['n_pairs'])} pair values between every two full nights (or days), averaged; bars show the range.")
    c.to_csv(save.out / "S5_pair_consistency.csv", index=False, encoding="utf-8-sig")
    return {"best": best.to_dict(), "consistency": c.to_dict("records")}



# ================================================================ R1–R3  个体内的指标相关：每只鼠一张 → 是否一致 → 平均
DIV = mcolors.LinearSegmentedColormap.from_list("div_br", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8e1b1c"])
R_GROUPS = [  # (组名, [指标])：只选有明确生物学含义、彼此不重复的指标
    ("Locomotion", ["Distance"]),
    ("Exploration / anxiety", ["Open field", "Object exploration", "Shelter"]),
    ("Ingestive", ["Feeding", "Drinking"]),
    ("Affiliative social", ["Body contact", "Nose-to-nose", "Anogenital sniff"]),  # Approach 去掉：与运动距离 r≈0.90，是运动量的另一种算法
    ("Aggression", ["Chasing", "Being chased"]),
]
R_METRICS = [m for _, ms in R_GROUPS for m in ms]


def hourly_table(d: Data, args, phase: str = "dark") -> pd.DataFrame:
    """Hourly metrics per mouse within one phase (dark / light): hours of ≥ 50 minutes; region shares need ≥ 5 minutes of tracked time."""
    dist = mouse_hour_feature(d, "distance_cm") / 100
    cov = mouse_hour_feature(d, "coverage")
    chase = mouse_hour_feature(d, "chase_count")
    chased = mouse_hour_feature(d, "chased_count")
    f = d.features
    ph = f[(f["subject_type"] == "pair") & (f["window_type"] == "hour")
           & f["feature_id"].isin(["body_contact_ratio", "nose_nose_ratio", "approach_ratio", "sniff_a_to_b", "sniff_b_to_a"])].copy()
    sp = ph["subject_id"].str.split("|", n=1, expand=True)
    ph["a"], ph["b"] = sp[0], sp[1]
    ph = ph[ph["a"].isin(d.mice) & ph["b"].isin(d.mice)]
    ph["h"] = hour_index(d, ph["window_start"])
    sym = ph[ph["feature_id"].isin(["body_contact_ratio", "nose_nose_ratio", "approach_ratio"])]
    both = pd.concat([sym.rename(columns={"a": "m"})[["m", "h", "feature_id", "value"]], sym.rename(columns={"b": "m"})[["m", "h", "feature_id", "value"]]])
    given = pd.concat([ph[ph["feature_id"] == "sniff_a_to_b"].rename(columns={"a": "m"})[["m", "h", "value"]],
                       ph[ph["feature_id"] == "sniff_b_to_a"].rename(columns={"b": "m"})[["m", "h", "value"]]])
    soc = both.groupby(["m", "h", "feature_id"])["value"].mean().unstack()
    sniff = given.groupby(["m", "h"])["value"].mean()
    hours = [k for k in range(d.nH) if (d.hour_is_dark[k] == (phase == "dark")) and d.sec_per_hour[k] >= 3000]
    rows = []
    for i, m in enumerate(d.mice):
        for k in hours:
            sel = d.hb == k
            vs = d.a_valid[i, sel].sum()
            ok = vs >= 300
            sh = (lambda c: (d.a_cat[i, sel] == c).sum() / vs * 100) if ok else (lambda c: np.nan)
            trk = cov[i, k] * d.sec_per_hour[k] / 3600
            g = lambda fid: soc.loc[(m, k), fid] * 100 if (m, k) in soc.index and fid in soc else np.nan  # noqa: E731
            rows.append({"mouse": d.alias[m], "hour": k, "phase": phase,
                         "Distance": dist[i, k] / trk if trk > 0.1 else np.nan,
                         "Open field": sh(C_NONE), "Object exploration": sh(C_OTHER), "Shelter": sh(C_SHELTER),
                         "Feeding": sh(C_FOOD), "Drinking": sh(C_WATER),
                         "Body contact": g("body_contact_ratio"), "Nose-to-nose": g("nose_nose_ratio"),
                         "Anogenital sniff": sniff.get((m, k), np.nan) * 100, "Approach": g("approach_ratio"),
                         "Chasing": chase[i, k], "Being chased": chased[i, k]})
    return pd.DataFrame(rows)


def _group_lines(ax, mets, lw=1.2, color="#fbfaf8"):
    """Draw separator lines between groups."""
    k = 0
    for _, ms in R_GROUPS:
        n = len([m for m in ms if m in mets])
        k += n
        if 0 < k < len(mets):
            ax.axhline(k - 0.5, color=color, lw=lw)
            ax.axvline(k - 0.5, color=color, lw=lw)


def fig_R(d: Data, save: Saver, args, adjust: bool = False,
          names=("R1_correlation_per_mouse", "R2_correlation_consistency", "R3_correlation_average")) -> dict:
    """adjust=True: first subtract from every hourly value the mean of all mice in that hour (removes the shared circadian / within-night rhythm, day-to-day trends and cage-wide events)."""
    tab = hourly_table(d, args)
    mets = [m for m in R_METRICS if tab[m].notna().sum() > 0]
    if adjust:
        tab = tab.copy()
        tab[mets] = tab[mets] - tab.groupby("hour")[mets].transform("mean")
    tab.to_csv(save.out / ("R_hourly_metrics_dark_rhythm_removed.csv" if adjust else "R_hourly_metrics_dark.csv"), index=False, encoding="utf-8-sig")
    sfx = " (shared rhythm removed)" if adjust else ""
    adj_note = ("Before correlating, each hour's value is taken relative to the mean of all mice in that same hour: this removes the "
                "time-of-night rhythm, day-to-day trends and cage-wide events shared by all mice. " if adjust else "")
    K = len(mets)
    mice = [d.alias[m] for m in d.mice if d.alias[m] in set(tab["mouse"])]
    m_by = {d.alias[m]: m for m in d.mice}
    Rm = {m: tab[tab["mouse"] == m][mets].corr(method="spearman", min_periods=15).to_numpy() for m in mice}
    Z = np.arctanh(np.clip(np.stack([Rm[m] for m in mice]), -0.999, 0.999))
    meanR = np.tanh(np.nanmean(Z, axis=0))
    iu = np.triu_indices(K, 1)
    pairs = []
    for a, b in zip(*iu):
        z = Z[:, a, b]
        z = z[np.isfinite(z)]
        mr = np.tanh(z.mean())
        pairs.append({"a": mets[a], "b": mets[b], "ia": a, "ib": b, "mean_r": mr, "agree": int((np.sign(z) == np.sign(mr)).sum()),
                      "n": len(z), "p": stats.wilcoxon(z).pvalue if len(z) >= 6 and np.any(z != 0) else np.nan})
    pr = pd.DataFrame(pairs)
    pr["q"] = bh(pr["p"])
    nm = len(mice)
    need = int(np.ceil(nm * 5 / 6))
    pr["consistent"] = (pr["q"] < 0.05) & (pr["agree"] >= need)
    pr.drop(columns=["ia", "ib"]).to_csv(save.out / ("R_pair_consistency_rhythm_removed.csv" if adjust else "R_pair_consistency.csv"),
                                         index=False, encoding="utf-8-sig")
    cons = np.zeros((K, K), bool)
    for _, r in pr.iterrows():
        cons[r["ia"], r["ib"]] = cons[r["ib"], r["ia"]] = bool(r["consistent"])

    # ---- R1 每只鼠一张（完整对称矩阵）
    ncol = 6
    nrow = math.ceil(nm / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(17, 3.0 * nrow + 0.9))
    axs = axs.ravel()
    for j, (ax, m) in enumerate(zip(axs, mice)):
        R = Rm[m].copy()
        np.fill_diagonal(R, np.nan)
        ax.imshow(np.ma.masked_invalid(R), cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
        _group_lines(ax, mets)
        panel_title(ax, d, m_by[m], f"{int(tab[(tab['mouse'] == m)]['Distance'].notna().sum())} h")
        ax.set_xticks(range(K), mets if j >= nm - ncol else [""] * K, rotation=90, fontsize=6.5)
        ax.set_yticks(range(K), mets if j % ncol == 0 else [""] * K, fontsize=6.5)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    for ax in axs[nm:]:
        ax.axis("off")
    cax = fig.add_axes([0.92, 0.3, 0.01, 0.4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.Normalize(-1, 1), cmap=DIV), cax=cax)
    cb.set_label("Spearman r across that mouse's night hours")
    cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.9, top=0.94, bottom=0.13, wspace=0.08, hspace=0.22)
    headline(fig, "How behaviours co-vary within each mouse" + sfx,
             "One matrix per mouse · each point = one dark-phase hour (≥ 50 min) across all nights · groups: "
             + " | ".join(g for g, _ in R_GROUPS))
    save(fig, names[0],
         adj_note + "Distance = m per tracked hour; Open field / Object exploration (maze, ramps, toys, nesting material) / Shelter / Feeding / Drinking = "
         "% of tracked time in that area (one shared time budget, so some negative correlation among them is built in); "
         "Body contact, Nose-to-nose, Approach = mean over partners (% of both-tracked time); Anogenital sniff = given; Chasing / Being chased = events per hour.")

    # ---- R2 一致性：每对指标 18 只鼠的 r
    srt = pr.reindex(pr["mean_r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    half = math.ceil(len(srt) / 2)
    fig, axs2 = plt.subplots(1, 2, figsize=(16, 0.24 * half + 2.0), sharex=True)
    for ax, part in zip(axs2, (srt.iloc[:half], srt.iloc[half:])):
        for yy, (_, r) in enumerate(part.iterrows()):
            if r["consistent"]:
                ax.axhspan(yy - 0.45, yy + 0.45, color="#eaf2fb", lw=0, zorder=0)
            ia, ib = mets.index(r["a"]), mets.index(r["b"])
            for m in mice:
                v = Rm[m][ia, ib]
                if np.isfinite(v):
                    ax.scatter(v, yy, s=16, color=d.mcol[m_by[m]], zorder=2, linewidths=0, alpha=0.9)
            ax.scatter(r["mean_r"], yy, s=60, marker="D", color=INK, zorder=3)
            ax.text(1.03, yy, f"{r['agree']}/{r['n']}", va="center", fontsize=7.5, color=INK if r["consistent"] else INK2,
                    transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(part)), [f"{a} × {b}" for a, b in zip(part["a"], part["b"])], fontsize=7.8)
        ax.set_ylim(len(part) - 0.5, -0.5)
        ax.axvline(0, color=AXISC, lw=0.9, zorder=1)
        ax.set_xlim(-1, 1)
        ax.grid(axis="x", color=GRIDC, lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Spearman r (dots = mice in their own colour, ◆ = mean)")
    fig.tight_layout(w_pad=7)
    headline(fig, "Is each correlation the same in every mouse?" + sfx,
             f"Blue rows = consistent: ≥ {need}/{nm} mice share the sign and Wilcoxon on Fisher-z, BH-FDR q < 0.05 "
             f"({int(pr['consistent'].sum())} of {len(pr)} pairs) · number = mice agreeing with the mean's sign")
    save(fig, names[1], adj_note + "Pairs sorted by |mean r|.")

    # ---- R3 平均矩阵（只给一致的格子上色）+ 每只鼠的典型程度
    fig = plt.figure(figsize=(15.5, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.65], wspace=0.38)
    ax = fig.add_subplot(gs[0])
    show = meanR.copy()
    show[~cons] = np.nan
    np.fill_diagonal(show, np.nan)
    ax.imshow(np.where(~cons & ~np.eye(K, dtype=bool), 1, np.nan), cmap=mcolors.ListedColormap(["#ececec"]), vmin=0, vmax=1)
    ax.imshow(np.ma.masked_invalid(show), cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
    for a in range(K):
        for b in range(K):
            if a == b or not np.isfinite(meanR[a, b]):
                continue
            v = meanR[a, b]
            ax.text(b, a, f"{v:+.2f}".replace("+0.", "+.").replace("-0.", "−."), ha="center", va="center",
                    fontsize=7.6 if cons[a, b] else 6.6, fontweight="bold" if cons[a, b] else "normal",
                    color=("white" if abs(v) > 0.45 else INK) if cons[a, b] else "#a8a8a8")
    _group_lines(ax, mets, lw=2.0)
    ax.set_xticks(range(K), mets, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(K), mets, fontsize=8.5)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.Normalize(-1, 1), cmap=DIV), ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("mean Spearman r (Fisher-z average over mice)")
    cb.outline.set_visible(False)
    ax.set_title("Average within-mouse correlation (coloured = consistent across mice; grey = not)")
    ax2 = fig.add_subplot(gs[1])
    typ = []
    for j, m in enumerate(mice):
        others = np.tanh(np.nanmean(np.delete(Z, j, axis=0), axis=0))[iu]
        mine = Rm[m][iu]
        ok = np.isfinite(mine) & np.isfinite(others)
        typ.append(stats.spearmanr(mine[ok], others[ok])[0])
    order = np.argsort(typ)[::-1]
    ax2.barh(range(nm), np.array(typ)[order], color=[d.mcol[m_by[mice[i]]] for i in order], height=0.7)
    ax2.set_yticks(range(nm), [mice[i] for i in order], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.grid(axis="x", color=GRIDC, lw=0.6)
    ax2.set_xlabel("similarity to the other mice's average pattern (Spearman r)")
    ax2.set_title("How typical is each mouse's pattern?")
    headline(fig, "The average picture: which behaviours go together" + sfx, f"{nm} mice · dark-phase hours · {K} behaviours")
    save(fig, names[2], adj_note + "Each mouse's correlations compared with the mean of all other mice (leave-one-out).")
    return {"metrics": mets, "n_pairs": int(len(pr)), "n_consistent": int(pr["consistent"].sum()),
            "consistent_pairs": pr[pr["consistent"]].sort_values("mean_r", key=np.abs, ascending=False)[["a", "b", "mean_r", "agree", "q"]].round(3).to_dict("records"),
            "typicality": dict(zip(mice, np.round(typ, 3)))}



# ================================================================ D1–D3  指标的数据分布
LOGISH = {"Nose-to-nose", "Anogenital sniff", "Chasing", "Being chased"}  # 偏态 / 零膨胀：symlog 轴
UNITS = {"Distance": "m per tracked h", "Open field": "% of tracked time", "Object exploration": "% of tracked time",
         "Shelter": "% of tracked time", "Feeding": "% of tracked time", "Drinking": "% of tracked time",
         "Body contact": "% of both-tracked time", "Nose-to-nose": "% of both-tracked time",
         "Anogenital sniff": "% of both-tracked time", "Chasing": "chases per h", "Being chased": "times chased per h"}
PHASE_COL = {"dark": "#2370cd", "light": "#f2a600"}


def _icc_unbalanced(df: pd.DataFrame, col: str) -> float:
    """ICC(1) from a one-way ANOVA: share of the variance in the hourly data explained by differences between individuals (unequal numbers of hours per mouse allowed)."""
    g = df[["mouse", col]].dropna().groupby("mouse")[col]
    n_i, m_i = g.size(), g.mean()
    N, k = n_i.sum(), len(n_i)
    gm = df[col].dropna().mean()
    ssb = (n_i * (m_i - gm) ** 2).sum()
    ssw = g.apply(lambda x: ((x - x.mean()) ** 2).sum()).sum()
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def _yscale(ax, m, vals):
    if m in LOGISH:
        lt = 1 if m in ("Chasing", "Being chased") else max(np.nanpercentile(vals, 25), 0.1)
        ax.set_yscale("symlog", linthresh=lt)
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def fig_D(d: Data, save: Saver, args) -> dict:
    dark = hourly_table(d, args, "dark")
    light = hourly_table(d, args, "light")
    allh = pd.concat([dark, light], ignore_index=True)
    allh.to_csv(save.out / "D_hourly_metrics_both_phases.csv", index=False, encoding="utf-8-sig")
    mets = [m for m in R_METRICS if dark[m].notna().sum() > 0]
    mice = [d.alias[m] for m in d.mice if d.alias[m] in set(dark["mouse"])]
    m_by = {d.alias[m]: m for m in d.mice}
    rng = np.random.default_rng(0)
    summ = []

    # ---- D1 每只鼠的分布（暗期小时），灰色短横 = 该鼠明期中位数
    ncol = 3
    nrow = math.ceil(len(mets) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(17, 3.3 * nrow + 0.6))
    axs = axs.ravel()
    x = np.arange(len(mice))
    for ax, m in zip(axs, mets):
        allv = dark[m].dropna().to_numpy()
        _yscale(ax, m, allv)
        ax.axhline(np.median(allv), color=INK2, lw=0.9, zorder=1)
        for j, mm in enumerate(mice):
            v = dark.loc[dark["mouse"] == mm, m].dropna().to_numpy()
            if not len(v):
                continue
            col = d.mcol[m_by[mm]]
            ax.scatter(j + rng.uniform(-0.28, 0.28, len(v)), v, s=6, color=col, alpha=0.45, linewidths=0, zorder=2)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.add_patch(Rectangle((j - 0.32, q1), 0.64, max(q3 - q1, 1e-9), fill=False, ec=INK, lw=0.9, zorder=3))
            ax.plot([j - 0.32, j + 0.32], [med, med], color=INK, lw=2.2, zorder=4, solid_capstyle="butt")
            lv = light.loc[light["mouse"] == mm, m].dropna()
            if len(lv):
                ax.plot([j - 0.22, j + 0.22], [lv.median()] * 2, color="#b0b0b0", lw=2.2, zorder=3, solid_capstyle="butt")
        icc = _icc_unbalanced(dark, m)
        ax.set_xticks(x, mice, fontsize=7, rotation=90)
        ax.set_xlim(-0.7, len(mice) - 0.3)
        ax.grid(axis="y", color=GRIDC, lw=0.5)
        ax.set_ylabel(UNITS.get(m, ""), fontsize=7.5)
        ax.set_title(m, fontsize=10.5)
        ax.text(1.0, 1.02, f"individual differences explain {max(icc, 0):.0%} of hourly variance", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color=INK2)
        lv = light[m].dropna()
        summ.append({"metric": m, "unit": UNITS.get(m, ""), "dark_median": float(np.median(allv)),
                     "dark_p5": float(np.percentile(allv, 5)), "dark_p95": float(np.percentile(allv, 95)),
                     "light_median": float(lv.median()) if len(lv) else np.nan, "zero_share_dark": float((allv == 0).mean()),
                     "skew_dark": float(stats.skew(allv)), "icc_hourly_dark": icc,
                     "between_mouse_cv": float(dark.groupby("mouse")[m].median().std() / abs(dark.groupby("mouse")[m].median().mean()))})
    for ax in axs[len(mets):]:
        ax.axis("off")
    if len(mets) < len(axs):
        lax = axs[len(mets)]
        h = [Line2D([], [], ls="", marker="o", ms=5, mfc="#7a7a7a", mec="none", alpha=0.6, label="one night hour"),
             Patch(fill=False, ec=INK, lw=0.9, label="box = middle 50% (dark)"),
             Line2D([], [], color=INK, lw=2.2, label="that mouse's dark median"),
             Line2D([], [], color="#b0b0b0", lw=2.2, label="that mouse's light median"),
             Line2D([], [], color=INK2, lw=0.9, label="group dark median")]
        lax.legend(handles=h, loc="center left", fontsize=9, frameon=False)
    fig.tight_layout(h_pad=2.2)
    headline(fig, "How each behaviour is distributed, mouse by mouse",
             f"{len(mice)} mice · every dark-phase hour (≥ 50 min) as a dot · log-like axis for skewed counts ({', '.join(sorted(LOGISH))})")
    save(fig, "D1_distribution_per_mouse", "Share of variance from individual differences = ICC(1) from one-way ANOVA over hourly values "
         "(the rest is hour-to-hour variation within a mouse).")

    # ---- D2 全体合并：暗期 vs 明期
    fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.9 * nrow + 0.6))
    axs = axs.ravel()
    for ax, m in zip(axs, mets):
        dv, lv = dark[m].dropna().to_numpy(), light[m].dropna().to_numpy()
        both = np.r_[dv, lv]
        if m in LOGISH:
            hi = np.nanpercentile(both, 99.5)
            bins = np.r_[-0.5, np.arange(0.5, max(hi, 2) + 1, 1)] if m in ("Chasing", "Being chased") else np.geomspace(max(np.nanmin(both[both > 0]), 1e-3), hi, 40)
            if m not in ("Chasing", "Being chased"):
                ax.set_xscale("log")
        else:
            bins = np.linspace(np.nanpercentile(both, 0.5), np.nanpercentile(both, 99.5), 40)
        for ph, v in (("light", lv), ("dark", dv)):
            ax.hist(v, bins=bins, color=PHASE_COL[ph], alpha=0.55, label=f"{ph} (median {np.median(v):.3g})", edgecolor=BG, linewidth=0.3)
            ax.axvline(np.median(v), color=PHASE_COL[ph], lw=1.8)
        ax.set_title(m, fontsize=10.5)
        ax.set_xlabel(UNITS.get(m, ""), fontsize=7.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.legend(fontsize=7.5, loc="upper right")
        if (dv == 0).mean() > 0.2:
            ax.text(0.98, 0.55, f"{(dv == 0).mean():.0%} of dark hours = 0", transform=ax.transAxes, ha="right", fontsize=7.5, color=INK2)
    for ax in axs[len(mets):]:
        ax.axis("off")
    fig.tight_layout(h_pad=2.0)
    headline(fig, "All mice pooled: dark vs light phase", "Histogram of hourly values · vertical line = median")
    save(fig, "D2_distribution_dark_vs_light", "Light-phase region shares are based on the hours when the mouse was visible at all (≥ 5 min).")

    # ---- D3 个体画像：每只鼠暗期中位数相对群体的位置（z）
    med = dark.groupby("mouse")[mets].median().reindex(mice)
    z = (med - med.mean()) / med.std()
    order = list(z.index)
    fig, ax = plt.subplots(figsize=(12.5, 0.36 * len(mice) + 2.2))
    lim = np.nanmax(np.abs(z.to_numpy()))
    ax.imshow(z.to_numpy(), cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(order)):
        for j in range(len(mets)):
            v = z.iloc[i, j]
            if np.isfinite(v) and abs(v) >= 1.5:
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 2.2 else INK, fontweight="bold")
    _group_lines(ax, mets, lw=2.0)
    ax.set_xticks(range(len(mets)), mets, rotation=35, ha="right")
    mouse_yticks(ax, np.arange(len(order)), [m_by[o] for o in order], d)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.Normalize(-lim, lim), cmap=DIV), ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("z-score of the mouse's dark-phase median vs the group")
    cb.outline.set_visible(False)
    headline(fig, "Each mouse's behavioural profile", "Red = higher than the group, blue = lower · numbers shown where |z| ≥ 1.5")
    save(fig, "D3_individual_profiles", "Per-mouse median over all dark-phase hours, standardised across the 18 mice.")
    st = pd.DataFrame(summ)
    st.to_csv(save.out / "D_distribution_summary.csv", index=False, encoding="utf-8-sig")
    return {"summary": st.round(3).to_dict("records"), "extremes": {c: z[c].abs().idxmax() + f" ({z[c].loc[z[c].abs().idxmax()]:+.1f})" for c in mets}}



# ================================================================ F1–F2  行为指纹（去节律后的行为 FC，仿 Finn 2015）
def _night_of(d: Data, k: int):
    h = d.hour_starts[k]
    return (h - pd.Timedelta(hours=12)).date()  # 19:00–07:00 归到傍晚那天


def _fc_vec(g: pd.DataFrame, mets, min_n=8):
    R = g[mets].corr(method="spearman", min_periods=min_n).to_numpy()
    iu = np.triu_indices(len(mets), 1)
    return np.arctanh(np.clip(R[iu], -0.999, 0.999))


def _sim(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    S = np.full((len(A), len(B)), np.nan)
    for i in range(len(A)):
        for j in range(len(B)):
            ok = np.isfinite(A[i]) & np.isfinite(B[j])
            if ok.sum() >= 5:
                S[i, j] = np.corrcoef(A[i, ok], B[j, ok])[0, 1]
    return S


def _ident(S: np.ndarray, rng, n_perm=5000):
    n = len(S)
    acc = np.mean([(np.nanargmax(S[i]) == i) for i in range(n)] + [(np.nanargmax(S[:, j]) == j) for j in range(n)])
    best_r = np.array([np.nanargmax(S[i]) for i in range(n)])      # 每只鼠（A 半）最像的是 B 半的谁
    best_c = np.array([np.nanargmax(S[:, j]) for j in range(n)])   # 反方向
    null = []
    for _ in range(n_perm):  # 只打乱 B 半的身份标签：随机对应下“认对”的比例
        p, q = rng.permutation(n), rng.permutation(n)
        null.append(np.mean(np.r_[best_r == p, best_c == q]))
    null = np.array(null)
    diag = np.diag(S)
    off = S[~np.eye(n, dtype=bool)]
    return {"acc": float(acc), "p": float((np.sum(null >= acc) + 1) / (len(null) + 1)), "null95": float(np.percentile(null, 95)),
            "idiff": float(np.nanmean(diag) - np.nanmean(off)), "self": diag, "null": null}


def fig_F(d: Data, save: Saver, args) -> dict:
    tab = hourly_table(d, args)
    mets = [m for m in R_METRICS if tab[m].notna().sum() > 0]
    tab[mets] = tab[mets] - tab.groupby("hour")[mets].transform("mean")  # 去掉共同节律
    tab["night"] = [_night_of(d, k) for k in tab["hour"]]
    nights = sorted(tab["night"].unique())
    mice = [d.alias[m] for m in d.mice if d.alias[m] in set(tab["mouse"])]
    K = len(mets)
    iu = np.triu_indices(K, 1)
    edge_names = [f"{mets[a]} × {mets[b]}" for a, b in zip(*iu)]
    splits = {"early vs late nights": (nights[: len(nights) // 2], nights[len(nights) // 2:]),
              "odd vs even nights": (nights[0::2], nights[1::2])}
    rng = np.random.default_rng(0)
    res, mats = {}, {}
    for sname, (na, nb) in splits.items():
        A_ = tab[tab["night"].isin(na)]
        B_ = tab[tab["night"].isin(nb)]
        fcA = np.stack([_fc_vec(A_[A_["mouse"] == m], mets) for m in mice])
        fcB = np.stack([_fc_vec(B_[B_["mouse"] == m], mets) for m in mice])
        pa = A_.groupby("mouse")[mets].mean().reindex(mice)
        pb = B_.groupby("mouse")[mets].mean().reindex(mice)
        pa, pb = (pa - pa.mean()) / pa.std(), (pb - pb.mean()) / pb.std()
        S_fc, S_pr = _sim(fcA, fcB), _sim(pa.to_numpy(), pb.to_numpy())
        r_fc, r_pr = _ident(S_fc, rng), _ident(S_pr, rng)
        # 去掉群体平均 FC 后再比（只看个体偏离群体的耦合）
        gA, gB = np.nanmean(fcA, 0), np.nanmean(fcB, 0)
        S_dev = _sim(fcA - gA, fcB - gB)
        r_dev = _ident(S_dev, rng)
        # 每条边的重测信度：跨鼠 Spearman（A 半 vs B 半）
        edge_rel = [stats.spearmanr(fcA[:, e], fcB[:, e], nan_policy="omit")[0] for e in range(len(edge_names))]
        res[sname] = {"fc": r_fc, "fc_dev": r_dev, "profile": r_pr, "edge_rel": edge_rel,
                      "hours": (int(A_.groupby("mouse").size().median()), int(B_.groupby("mouse").size().median())),
                      "nights": ([str(x) for x in na], [str(x) for x in nb])}
        mats[sname] = (S_dev, S_pr)

    # ---- F1
    fig = plt.figure(figsize=(17, 11.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9], wspace=0.32, hspace=0.42)
    for row, sname in enumerate(splits):
        r = res[sname]
        for col, (S, lab, rr) in enumerate(((mats[sname][0], "Behavioural FC (individual deviation)", r["fc_dev"]),
                                            (mats[sname][1], "Mean behaviour levels", r["profile"]))):
            ax = fig.add_subplot(gs[row, col])
            lim = np.nanmax(np.abs(S))
            ax.imshow(S, cmap=DIV, vmin=-lim, vmax=lim)
            for i in range(len(mice)):
                j = int(np.nanargmax(S[i]))
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK if j == i else "#dc3c3d", lw=1.3))
            ax.set_xticks(range(len(mice)), mice, rotation=90, fontsize=6.5)
            ax.set_yticks(range(len(mice)), mice, fontsize=6.5)
            ax.tick_params(length=0)
            for s_ in ax.spines.values():
                s_.set_visible(False)
            na, nb = r["nights"]
            ax.set_xlabel(f"nights {', '.join(x[5:] for x in nb)}", fontsize=8)
            ax.set_ylabel(f"nights {', '.join(x[5:] for x in na)}", fontsize=8)
            ax.set_title(f"{lab}\n{sname}: identified {rr['acc']:.0%} (chance ≈ {1 / len(mice):.0%}, p = {rr['p']:.4f})", fontsize=9.5)
        ax = fig.add_subplot(gs[row, 2])
        keys = [("fc", "FC (raw)"), ("fc_dev", "FC (deviation)"), ("profile", "Mean levels")]
        for k_, (key, lab) in enumerate(keys):
            rr = r[key]
            vp = ax.violinplot(rr["null"], positions=[k_], widths=0.7, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor("#cfcfcf")
                b.set_alpha(0.8)
            ax.scatter([k_], [rr["acc"]], s=90, color="#2370cd" if rr["p"] < 0.05 else INK2, zorder=3, marker="D")
            ax.text(k_ + 0.12, rr["acc"], f"{rr['acc']:.0%}\np={rr['p']:.3f}", fontsize=8, va="center")
        ax.set_xticks(range(len(keys)), [l for _, l in keys], fontsize=8.5)
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.6, len(keys) - 0.2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(axis="y", color=GRIDC, lw=0.6)
        ax.set_ylabel("identification accuracy")
        ax.set_title(f"{sname} · ◆ observed, grey = shuffled labels", fontsize=9.5)
    headline(fig, "Behavioural fingerprinting: can we tell which mouse it is from its behaviour?",
             f"Shared rhythm removed · {len(mice)} mice · black box = best match is the same mouse, red = a different mouse")
    save(fig, "F1_behavioural_fingerprint",
         "Behavioural FC = within-mouse Spearman correlations among the 11 behaviours across dark-phase hours (Fisher-z), each half "
         "of the nights separately. 'Deviation' = after subtracting the group-average FC of that half (Finn et al. 2015 style). "
         "Mean levels = each behaviour's average (relative to the group) in that half, z-scored across mice. Accuracy averages both "
         "directions (A→B and B→A); null from 5,000 label shuffles.")

    # ---- F2 每条边的重测信度
    rel = np.nanmean(np.array([res[s]["edge_rel"] for s in splits]), axis=0)
    Mrel = np.full((K, K), np.nan)
    for e, (a, b) in enumerate(zip(*iu)):
        Mrel[a, b] = Mrel[b, a] = rel[e]
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    ax.imshow(np.ma.masked_invalid(Mrel), cmap=DIV, vmin=-1, vmax=1)
    for a in range(K):
        for b in range(K):
            if a != b and np.isfinite(Mrel[a, b]):
                v = Mrel[a, b]
                ax.text(b, a, f"{v:+.2f}".replace("+0.", "+.").replace("-0.", "−."), ha="center", va="center", fontsize=7.2,
                        color="white" if abs(v) > 0.55 else INK, fontweight="bold" if v > 0.4 else "normal")
    _group_lines(ax, mets, lw=2.0)
    ax.set_xticks(range(K), mets, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(K), mets, fontsize=8.5)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.Normalize(-1, 1), cmap=DIV), ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("test–retest r across mice (half vs half)")
    cb.outline.set_visible(False)
    headline(fig, "Which couplings are individual-specific?",
             "For each pair of behaviours: does a mouse with a strong coupling in one half of the nights also have it in the other half?")
    save(fig, "F2_edge_reliability", "Spearman correlation across the 18 mice between the edge strength in the two halves; mean of the "
         "two splits (early vs late, odd vs even nights). Bold = r > 0.4.")
    top = sorted(zip(edge_names, rel), key=lambda x: -np.nan_to_num(x[1], nan=-9))[:8]
    out = {s: {k: {kk: (vv if not isinstance(vv, np.ndarray) else None) for kk, vv in res[s][k].items() if kk not in ("null", "self")}
               for k in ("fc", "fc_dev", "profile")} | {"hours_per_half": res[s]["hours"], "nights": res[s]["nights"]} for s in splits}
    out["top_reliable_edges"] = [(n, round(float(v), 3)) for n, v in top]
    out["self_match"] = {s: dict(zip(mice, np.round(res[s]["fc_dev"]["self"], 3))) for s in splits}
    return out



# ================================================================ P1–P3  测量稳定性：测多久才可靠 / 群体逐天稳定 / 群体分布
P_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]  # 逐天（有序）：蓝色阶 250→700


def _all_hours(d: Data, args) -> pd.DataFrame:
    t = pd.concat([hourly_table(d, args, "dark"), hourly_table(d, args, "light")], ignore_index=True)
    return t.sort_values(["mouse", "hour"]).reset_index(drop=True)


def fig_P(d: Data, save: Saver, args) -> dict:
    t = _all_hours(d, args)
    mets = [m for m in R_METRICS if t[m].notna().sum() > 0]
    mice = [d.alias[m] for m in d.mice if d.alias[m] in set(t["mouse"])]
    m_by = {d.alias[m]: m for m in d.mice}
    hours = sorted(t["hour"].unique())
    cube = {m: t.pivot(index="mouse", columns="hour", values=m).reindex(index=mice, columns=hours).to_numpy() for m in mets}
    H = len(hours)
    rng = np.random.default_rng(0)
    Ls = [1, 2, 3, 6, 12, 24, 36, 48, H // 2]
    rel = {m: {} for m in mets}
    for L in Ls:
        starts = np.arange(0, H - L + 1)
        pairs = []
        for _ in range(4000):
            a, b = rng.choice(starts, 2, replace=False)
            if abs(a - b) >= L:
                pairs.append((a, b))
            if len(pairs) >= 300:
                break
        for m in mets:
            X = cube[m]
            rs = []
            for a, b in pairs:
                A = X[:, a:a + L]
                B = X[:, b:b + L]
                okA = np.isfinite(A).sum(1) >= max(1, L // 2)
                okB = np.isfinite(B).sum(1) >= max(1, L // 2)
                ok = okA & okB
                if ok.sum() < 10:
                    continue
                with np.errstate(all="ignore"):
                    ma, mb = np.nanmean(A[ok], 1), np.nanmean(B[ok], 1)
                if np.std(ma) > 0 and np.std(mb) > 0:
                    rs.append(stats.spearmanr(ma, mb)[0])
            rel[m][L] = np.array(rs)

    # ---- P1
    ncol = 4
    nrow = math.ceil(len(mets) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(16, 3.2 * nrow + 0.4), sharex=True, sharey=True)
    axs = axs.ravel()
    need = {}
    for ax, m in zip(axs, mets):
        med = np.array([np.median(rel[m][L]) if len(rel[m][L]) else np.nan for L in Ls])
        lo = np.array([np.percentile(rel[m][L], 10) if len(rel[m][L]) else np.nan for L in Ls])
        hi = np.array([np.percentile(rel[m][L], 90) if len(rel[m][L]) else np.nan for L in Ls])
        ax.axhspan(0.8, 1.0, color="#eaf2fb", lw=0, zorder=0)
        ax.fill_between(Ls, lo, hi, color="#338ced", alpha=0.2, lw=0)
        ax.plot(Ls, med, color="#2370cd", lw=2.2, marker="o", ms=4.5)
        ax.axhline(0, color=AXISC, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(Ls, [str(L) for L in Ls], fontsize=7.5)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(-0.3, 1.0)
        ax.grid(color=GRIDC, lw=0.5)
        cross = next((L for L, v in zip(Ls, med) if np.isfinite(v) and v >= 0.8), None)
        need[m] = cross
        ax.set_title(m, fontsize=10.5)
        ax.text(0.03, 0.95, f"r ≥ 0.8 after {cross} h" if cross else f"max r = {np.nanmax(med):.2f}", transform=ax.transAxes,
                fontsize=8.5, va="top", color="#0e3d7e" if cross else INK2, fontweight="bold")
    for ax in axs[len(mets):]:
        ax.axis("off")
    for ax in axs[::ncol]:
        ax.set_ylabel("test–retest r across mice")
    for ax in axs[-ncol:]:
        ax.set_xlabel("recording length per session (h, continuous)")
    fig.tight_layout(h_pad=1.5)
    headline(fig, "How long must you record to rank mice reliably?",
             f"Two non-overlapping continuous sessions of the same length, {len(mice)} mice · line = median, band = 10–90% of 300 random session pairs · blue zone = r ≥ 0.8")
    save(fig, "P1_reliability_vs_duration", "Each session's per-mouse mean of the hourly values; Spearman correlation of the mice's values between "
         "the two sessions. Sessions start at random times (light or dark), so short sessions are penalised for time-of-day mismatch, as in a real "
         "experiment run at an arbitrary time.")

    # ---- P2 群体逐天稳定：每天的 24 h 群体曲线
    t["clock"] = [d.hour_starts[k].hour for k in t["hour"]]
    t["day"] = [(d.hour_starts[k] - pd.Timedelta(hours=12)).date() for k in t["hour"]]  # 12:00–次日 12:00 为一天
    show = ["Distance", "Shelter", "Feeding", "Body contact"]
    order_clock = [(12 + i) % 24 for i in range(24)]
    fig, axs = plt.subplots(1, len(show) + 1, figsize=(19, 4.6), gridspec_kw={"width_ratios": [1] * len(show) + [0.9]})
    p2 = {}
    for ax, m in zip(axs, show):
        prof = t.groupby(["day", "clock"])[m].mean().unstack().reindex(columns=order_clock)
        full = prof.dropna(thresh=20)
        x = np.arange(24)
        ax.axvspan(order_clock.index(19) - 0.5, order_clock.index(7) - 0.5, color=DARKBG, lw=0, zorder=0)
        for j, (dy, row) in enumerate(full.iterrows()):  # 只画 ≥ 20 小时的完整天
            ax.plot(x, row.to_numpy(), color=P_RAMP[min(j, len(P_RAMP) - 1)], lw=1.8, alpha=0.95, label=f"{dy:%b %d} 12:00 →")
        R = np.corrcoef(full.to_numpy()) if len(full) > 1 else np.array([[1.0]])
        r_days = R[np.triu_indices(len(full), 1)]
        daily = t.groupby("day")[m].mean().loc[full.index]
        cv = daily.std() / daily.mean()
        p2[m] = {"profile_r_mean": float(np.mean(r_days)), "profile_r_min": float(np.min(r_days)), "daily_mean_cv": float(cv), "n_days": len(full)}
        ax.set_xticks(x[::3], [f"{h:02d}" for h in order_clock[::3]])
        ax.set_xlabel("clock hour")
        ax.set_ylabel(UNITS.get(m, ""), fontsize=8)
        ax.grid(axis="y", color=GRIDC, lw=0.5)
        ax.set_title(m, fontsize=10.5, pad=30)
        ax.text(0.0, 1.02, f"day-to-day profile r = {np.mean(r_days):.2f} (min {np.min(r_days):.2f}) · daily mean CV = {cv:.0%}",
                transform=ax.transAxes, fontsize=7.8, va="bottom", color=INK)
    hh, ll = axs[0].get_legend_handles_labels()
    # 群体平均的行为相关结构逐晚是否一样
    dark = t[[d.hour_is_dark[k] for k in t["hour"]]].copy()
    dark[mets] = dark[mets] - dark.groupby("hour")[mets].transform("mean")
    dark["night"] = [_night_of(d, k) for k in dark["hour"]]
    iu = np.triu_indices(len(mets), 1)
    gfc = {}
    for nt, g in dark.groupby("night"):
        Zs = [np.arctanh(np.clip(gg[mets].corr(method="spearman", min_periods=6).to_numpy()[iu], -.999, .999)) for _, gg in g.groupby("mouse")]
        if len(g["hour"].unique()) >= 8:
            gfc[nt] = np.nanmean(Zs, 0)
    nts = sorted(gfc)
    C = np.array([[np.corrcoef(*[np.r_[gfc[a]], np.r_[gfc[b]]])[0, 1] for b in nts] for a in nts])
    ax = axs[-1]
    ax.imshow(C, cmap=SEQ, vmin=0, vmax=1)
    for i in range(len(nts)):
        for j in range(len(nts)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if C[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(nts)), [f"{n:%b %d}" for n in nts], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(nts)), [f"{n:%b %d}" for n in nts], fontsize=8)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    off = C[np.triu_indices(len(nts), 1)]
    ax.set_title(f"Group behaviour-coupling pattern,\nnight vs night (mean r = {off.mean():.2f})", fontsize=10)
    fig.tight_layout(w_pad=2)
    fig.legend(hh, ll, loc="lower right", bbox_to_anchor=(0.99, 1.0), ncol=len(ll), fontsize=8.5)
    headline(fig, "At the group level the daily rhythm repeats, and the behaviour-coupling pattern is the same every night",
             "Group-mean 24-h profile on each day (darker = later day; grey = dark phase) · right: similarity of the group's behaviour-coupling matrix between nights")
    save(fig, "P2_group_day_to_day", "Profile r = Pearson correlation of the 24 hourly group means between two days (days with ≥ 20 hours). Daily mean CV = "
         "variation of the whole-day group mean across days. Right: per night, the 11×11 within-mouse correlation matrix (shared rhythm removed) "
         "averaged over mice, then correlated between nights.")

    # ---- P3 群体分布：每只鼠全程暗期均值
    dm = t[[d.hour_is_dark[k] for k in t["hour"]]].groupby("mouse")[mets].mean().reindex(mice)
    fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.6 * nrow + 0.4))
    axs = axs.ravel()
    p3 = {}
    for ax, m in zip(axs, mets):
        v = dm[m].dropna()
        med = v.median()
        mad = stats.median_abs_deviation(v, scale="normal")
        rz = (v - med) / mad if mad > 0 else v * 0
        sw = stats.shapiro(v).pvalue if len(v) >= 3 else np.nan
        xs = np.linspace(v.min() - 0.15 * np.ptp(v), v.max() + 0.15 * np.ptp(v), 200)
        kde = stats.gaussian_kde(v)(xs)
        ax.fill_between(xs, 0, kde / kde.max(), color="#cce3fd", lw=0)
        ax.plot(xs, kde / kde.max(), color="#2370cd", lw=1.5)
        jit = rng.uniform(0.08, 0.32, len(v))
        for (mm, val), jj in zip(v.items(), jit):
            out = abs(rz[mm]) > 3.5
            ax.scatter(val, jj, s=46 if out else 28, color=d.mcol[m_by[mm]], edgecolor=INK if out else BG, linewidth=1.2 if out else 0.6, zorder=3)
            if out:
                ax.annotate(mm, (val, jj), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
        cv = v.std() / abs(v.mean())
        outs = [mm for mm in v.index if abs(rz[mm]) > 3.5]
        p3[m] = {"shapiro_p": float(sw), "cv": float(cv), "outliers": outs}
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(0, 1.12)
        ax.set_title(m, fontsize=10.5)
        ax.set_xlabel(UNITS.get(m, ""), fontsize=7.5)
        ax.text(0.99, 0.97, f"CV {cv:.0%} · Shapiro p = {sw:.2f}" + (f"\noutlier: {', '.join(outs)}" if outs else ""),
                transform=ax.transAxes, ha="right", va="top", fontsize=7.8, color=INK)
    for ax in axs[len(mets):]:
        ax.axis("off")
    fig.tight_layout(h_pad=1.8)
    headline(fig, "Do these mice form one population?",
             f"Each dot = one mouse's mean over all dark-phase hours ({len(mice)} mice) · curve = kernel density · labelled = robust outlier (|z| > 3.5, median/MAD)")
    save(fig, "P3_population_distribution", "Shapiro–Wilk p > 0.05: no evidence against a normal distribution (with n = 18 the test has limited power). "
         "CV = between-mouse coefficient of variation.")
    return {"hours_to_r08": need, "reliability_median": {m: {L: float(np.median(rel[m][L])) for L in Ls if len(rel[m][L])} for m in mets},
            "group_day_to_day": p2, "group_fc_night_r": float(off.mean()), "population": p3}



# ================================================================ P4  前一半 vs 后一半：重测散点（每只鼠一个点）
def _ccc(x, y) -> float:
    """Lin's concordance correlation coefficient: how close the points are to y = x (penalises both rank disagreement and an overall shift)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    sxy = ((x - mx) * (y - my)).mean()
    return float(2 * sxy / (x.var() + y.var() + (mx - my) ** 2))


def fig_P4(d: Data, save: Saver, args) -> dict:
    t = hourly_table(d, args, "dark")
    mets = [m for m in R_METRICS if t[m].notna().sum() > 0]
    mice = [d.alias[m] for m in d.mice if d.alias[m] in set(t["mouse"])]
    m_by = {d.alias[m]: m for m in d.mice}
    full = [n for n in nights(d) if n["full"]]  # 只用完整的暗期（19:00–07:00），前后两半各含整夜
    k = len(full) // 2
    nA, nB = full[:k], full[-k:]
    inA = lambda h: any(n["h0"] <= h <= n["h1"] for n in nA)  # noqa: E731
    inB = lambda h: any(n["h0"] <= h <= n["h1"] for n in nB)  # noqa: E731
    tA, tB = t[t["hour"].map(inA)], t[t["hour"].map(inB)]
    first = tA.groupby("mouse")[mets].mean().reindex(mice)
    second = tB.groupby("mouse")[mets].mean().reindex(mice)
    n1, n2 = tA["hour"].nunique(), tB["hour"].nunique()
    ncol = 4
    nrow = math.ceil((len(mets) + 1) / ncol)
    fig = plt.figure(figsize=(16.5, 4.35 * nrow))
    gs = fig.add_gridspec(nrow, ncol, wspace=0.42, hspace=0.55)
    out = {}
    for k, m in enumerate(mets):
        ax = fig.add_subplot(gs[k // ncol, k % ncol])
        x, y = first[m].to_numpy(float), second[m].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        xs, ys = x[ok], y[ok]
        logax = m == "Chasing"
        hi = max(xs.max(), ys.max())
        lims = (0, hi * 1.08)  # 从 0 开始：这些量都有真零点，看的是相对差异
        if logax:
            ax.set_xscale("symlog", linthresh=1)
            ax.set_yscale("symlog", linthresh=1)
            lims = (0, hi * 1.3)
        ax.plot(lims, lims, color=AXISC, lw=1.2, zorder=1)
        ax.scatter(xs, ys, s=46, c=[d.mcol[m_by[mm]] for mm, o in zip(mice, ok) if o], edgecolor=BG, linewidth=1.0, zorder=3)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color=GRIDC, lw=0.5)
        ax.tick_params(labelsize=7.5)
        # 标注：离对角线最远的 2 只 + 两端各 1 只
        names = np.array([mm for mm, o in zip(mice, ok) if o])
        dev = np.abs(ys - xs)
        avg = (xs + ys) / 2
        pick = list(dict.fromkeys(list(names[np.argsort(dev)[-2:]]) + [names[np.argmax(avg)], names[np.argmin(avg)]]))
        idx = [list(names).index(pp) for pp in pick]
        repel_labels(ax, xs[idx], ys[idx], pick, fs=7)
        # 两边的分布（前一半在上，后一半在右）
        grid = np.linspace(*lims, 200)
        for (vals, orient) in ((xs, "top"), (ys, "right")):
            kd = stats.gaussian_kde(vals)(grid)
            kd = kd / kd.max()
            if orient == "top":
                axm = ax.inset_axes([0, 1.02, 1, 0.16], sharex=ax)
                axm.fill_between(grid, 0, kd, color="#cce3fd", lw=0)
                axm.plot(grid, kd, color="#2370cd", lw=1.2)
            else:
                axm = ax.inset_axes([1.02, 0, 0.16, 1], sharey=ax)
                axm.fill_betweenx(grid, 0, kd, color="#ffe0c9", lw=0)
                axm.plot(kd, grid, color="#f47230", lw=1.2)
            axm.axis("off")
        ccc = _ccc(xs, ys)
        rho = stats.spearmanr(xs, ys)[0]
        chg = (ys.mean() - xs.mean()) / abs(xs.mean()) * 100
        out[m] = {"ccc": ccc, "spearman": float(rho), "mean_change_pct": float(chg),
                  "far_from_diagonal": list(names[np.argsort(dev)[-2:]][::-1])}
        ax.text(0.03, 0.97, f"CCC {ccc:.2f} · r {rho:.2f}\nmean {chg:+.0f}%", transform=ax.transAxes, va="top", fontsize=8,
                color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRIDC, lw=0.6))
        ax.set_title(m, fontsize=10.5, pad=34)
        ax.set_xlabel("first half", fontsize=7.5)
        ax.set_ylabel("second half", fontsize=7.5)
        ax.text(1.0, -0.2, UNITS.get(m, ""), transform=ax.transAxes, ha="right", fontsize=6.8, color=INK2)
    lax = fig.add_subplot(gs[len(mets) // ncol, len(mets) % ncol])
    lax.axis("off")
    lax.text(0.0, 0.95,
             "How to read\n\n"
             "• one dot = one mouse (own colour)\n"
             "• grey line = same value in both halves\n"
             "• on the line → stable individual\n"
             "• whole cloud shifted → group changed\n"
             "• blue curve (top) = distribution, first half\n"
             "• orange curve (right) = distribution, second half\n\n"
             "CCC = Lin's concordance: how close the dots\n"
             "are to the grey line (1 = on it)\n"
             "r = Spearman rank correlation\n"
             "mean = change of the group mean",
             transform=lax.transAxes, va="top", fontsize=9, color=INK, linespacing=1.45)
    headline(fig, "First half vs second half of the record: is each mouse the same?",
             f"Whole dark phases only · first half = nights {', '.join(n['label'] for n in nA)} ({n1} h) · "
             f"second half = nights {', '.join(n['label'] for n in nB)} ({n2} h) · {len(mice)} mice")
    save(fig, "P4_first_vs_second_half", "Per-mouse mean of the hourly values over whole nights (19:00–07:00) in each half; the incomplete "
         "last night is left out so both halves cover the same clock hours. Axes start at 0. Labelled: the 2 mice furthest from the "
         "grey line, and the highest and lowest mouse. Chasing on log-like axes.")
    pd.DataFrame(out).T.to_csv(save.out / "P4_first_vs_second_half.csv", encoding="utf-8-sig")
    return out



# ================================================================ H1  对新奇物体的习惯化
def fig_H(d: Data, save: Saver, args) -> dict:
    groups, st = stays(d, args)
    gidx = np.array([groups.index(r["group"]) for r in d.regions] + [-1], np.int16)
    M = len(d.mice)
    G = np.where(d.a_valid, gidx[d.a_region_idx], -1)          # 每秒所在区域组（-1 = 不在区域或未追踪）
    open_f = d.a_valid & (d.a_region_idx < 0)
    has = np.flatnonzero(d.a_has)
    full = [n for n in nights(d) if n["full"]]
    show = [("Toys", "Novel objects (toy area)"), ("S-maze", "S-maze"), ("Ramps & platform", "Ramps & platform"),
            ("Nesting material", "Nesting material"), ("Food", "Food zone (reference)"), ("__open", "Open field (reference)")]

    def share(i, sel, key):
        vs = d.a_valid[i, sel].sum()
        if vs < 600:
            return np.nan
        hit = open_f[i, sel] if key == "__open" else (G[i, sel] == groups.index(key))
        return hit.sum() / vs * 100

    # 每晚每只鼠
    tab = {key: np.full((M, len(full)), np.nan) for key, _ in show}
    for j, n in enumerate(full):
        sel = (d.hb >= n["h0"]) & (d.hb <= n["h1"])
        for i in has:
            for key, _ in show:
                tab[key][i, j] = share(i, sel, key)
    ti = groups.index("Toys")
    visits = np.full((M, len(full)), np.nan)
    vlen = np.full((M, len(full)), np.nan)
    for j, n in enumerate(full):
        lo_i = np.searchsorted(d.hb, n["h0"])
        hi_i = np.searchsorted(d.hb, n["h1"], side="right")
        for i in has:
            df = st[i]
            v = df[(df["g"] == ti) & (df["s"] >= lo_i) & (df["s"] < hi_i)]
            trk = d.a_valid[i, lo_i:hi_i].sum() / 3600
            if trk > 0.5:
                visits[i, j] = len(v) / trk
                vlen[i, j] = v["dur"].mean() if len(v) else np.nan
    res = {}

    def stats_row(X):
        ok = np.isfinite(X).all(axis=1)
        Xo = X[ok]
        mean = Xo.mean(axis=0)
        chg = (mean[-1] - mean[0]) / mean[0] * 100
        slopes = np.polyfit(np.arange(Xo.shape[1]), Xo.T, 1)[0]
        fr = stats.friedmanchisquare(*Xo.T).pvalue
        return {"night_means": mean.round(3).tolist(), "change_pct": float(chg), "n_down": int((slopes < 0).sum()), "n": int(ok.sum()),
                "friedman_p": float(fr), "wilcoxon_slope_p": float(stats.wilcoxon(slopes).pvalue)}

    # 逐小时：玩具区（全体均值 ± SEM，用 1 小时格）
    hourly = np.full((M, d.nH), np.nan)
    for k in range(d.nH):
        sel = d.hb == k
        if d.sec_per_hour[k] < 3000:
            continue
        for i in has:
            vs = d.a_valid[i, sel].sum()
            if vs >= 300:
                hourly[i, k] = (G[i, sel] == ti).sum() / vs * 100

    fig = plt.figure(figsize=(16.5, 13.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1, 1], hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    shade_dark(ax, d)
    x = np.arange(d.nH) + 0.5
    mu = np.nanmean(hourly[has], axis=0)
    n_ok = np.isfinite(hourly[has]).sum(axis=0)
    se = np.nanstd(hourly[has], axis=0, ddof=1) / np.sqrt(np.maximum(n_ok, 1))
    good = n_ok >= 9
    mu[~good] = np.nan
    ax.fill_between(x, mu - se, mu + se, color="#338ced", alpha=0.22, lw=0)
    ax.plot(x, mu, color="#2370cd", lw=2)
    for j, n in enumerate(full):  # 每晚均值的横线
        v = np.nanmean(tab["Toys"][has, j])
        ax.plot([n["h0"], n["h1"] + 1], [v, v], color=INK, lw=2.2, solid_capstyle="butt")
        ax.annotate(f"night {j + 1}: {v:.1f}%", ((n["h0"] + n["h1"] + 1) / 2, v), xytext=(0, 9), textcoords="offset points", fontsize=8.5,
                    va="bottom", ha="center", color=INK, fontweight="bold", path_effects=[pe.withStroke(linewidth=3, foreground=BG)], zorder=6)
    time_axis(ax, d)
    ax.set_ylabel("% of tracked time in toy area")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    ax.set_title("Time at the novel objects, hour by hour (mean ± SEM of mice; black bar = that night's mean; grey = dark phase)")

    slots = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1)]
    xs = np.arange(len(full)) + 1
    for (r_, c_), (key, title) in zip(slots, show):
        ax = fig.add_subplot(gs[r_, c_])
        X = tab[key]
        for i in has:
            ax.plot(xs, X[i], color=d.mcol[d.mice[i]], lw=1.0, alpha=0.55, marker="o", ms=3)
        m_ = np.nanmean(X[has], axis=0)
        ax.plot(xs, m_, color=INK, lw=3, alpha=0.8, marker="o", ms=6, zorder=5)
        r = stats_row(X[has])
        res[key] = r
        ptxt = "p < 0.001" if r["friedman_p"] < 0.001 else f"p = {r['friedman_p']:.3f}"
        col = "#c0392b" if r["friedman_p"] < 0.05 and r["change_pct"] < 0 else ("#2370cd" if r["friedman_p"] < 0.05 else INK2)
        ax.text(0.0, 1.03, f"{r['change_pct']:+.0f}% night 1→{len(full)} · {r['n_down']}/{r['n']} mice down · {ptxt}",
                transform=ax.transAxes, fontsize=7.8, color=col, fontweight="bold", va="bottom")
        ax.set_title(title, fontsize=10.5, pad=20)
        ax.set_xticks(xs, [f"N{j}" for j in xs])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRIDC, lw=0.5)
        ax.set_ylabel("% of tracked time", fontsize=8)
    for (r_, c_), X, title, unit in (((2, 2), visits, "Toy-area visits", "visits per tracked hour"),
                                     ((2, 3), vlen, "Toy-area visit length", "seconds per visit")):
        ax = fig.add_subplot(gs[r_, c_])
        for i in has:
            ax.plot(xs, X[i], color=d.mcol[d.mice[i]], lw=1.0, alpha=0.55, marker="o", ms=3)
        ax.plot(xs, np.nanmean(X[has], axis=0), color=INK, lw=3, alpha=0.8, marker="o", ms=6, zorder=5)
        r = stats_row(X[has])
        res[title] = r
        ptxt = "p < 0.001" if r["friedman_p"] < 0.001 else f"p = {r['friedman_p']:.3f}"
        col = "#c0392b" if r["friedman_p"] < 0.05 and r["change_pct"] < 0 else ("#2370cd" if r["friedman_p"] < 0.05 else INK2)
        ax.text(0.0, 1.03, f"{r['change_pct']:+.0f}% night 1→{len(full)} · {r['n_down']}/{r['n']} mice down · {ptxt}",
                transform=ax.transAxes, fontsize=7.8, color=col, fontweight="bold", va="bottom")
        ax.set_title(title, fontsize=10.5, pad=20)
        ax.set_xticks(xs, [f"N{j}" for j in xs])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRIDC, lw=0.5)
        ax.set_ylabel(unit, fontsize=8)
    headline(fig, "Habituation to novel objects over four nights",
             f"{len(has)} mice · nights N1–N{len(full)} = " + ", ".join(n["label"] for n in full)
             + " · thin lines = mice (own colour), thick = mean · red = significant decrease, blue = significant increase")
    save(fig, "H1_novel_object_habituation",
         f"Source: {d.a_source}. Share of tracked time in each region group during whole dark phases (19:00–07:00); toy area = the novel-object "
         "zone with toys 1–5. Food zone and open field are references: a general drop in activity would lower them too. Friedman test across "
         f"nights; 'mice down' = negative per-mouse linear slope. Visit = ≥{args.min_stay} s in the toy area.")

    # ---- H2 去掉个体均值后的逐晚变化（被试内）
    panels = [("S-maze", "S-maze"), ("Toys", "Novel objects (toy area)"), ("Food", "Food zone (reference)")]
    fig, axs = plt.subplots(1, len(panels), figsize=(15, 5.4), sharey=False)
    xs = np.arange(len(full)) + 1
    labels = [f"N{j}\n{n['label']}" for j, n in zip(xs, full)]
    for ax, (key, title) in zip(axs, panels):
        X = tab[key][has]
        ok = np.isfinite(X).all(axis=1)
        X = X[ok]
        mice_k = [d.mice[i] for i, o in zip(has, ok) if o]
        C = X - X.mean(axis=1, keepdims=True)           # 每只鼠减去自己 4 晚的均值
        J = C.shape[1]
        se = C.std(axis=0, ddof=1) / np.sqrt(len(C)) * np.sqrt(J / (J - 1))   # Morey (2008) 被试内校正
        ci = stats.t.ppf(0.975, len(C) - 1) * se
        mu = C.mean(axis=0)
        ax.axhline(0, color=AXISC, lw=1.0, zorder=1)
        for row, m in zip(C, mice_k):
            ax.plot(xs, row, color=d.mcol[m], lw=1.1, alpha=0.5, marker="o", ms=3.5, zorder=2)
        ax.fill_between(xs, mu - ci, mu + ci, color=INK, alpha=0.12, lw=0, zorder=3)
        ax.plot(xs, mu, color=INK, lw=3.2, marker="o", ms=7, zorder=4)
        r = stats_row(X)
        ptxt = "p < 0.001" if r["friedman_p"] < 0.001 else f"p = {r['friedman_p']:.3f}"
        col = "#c0392b" if r["friedman_p"] < 0.05 and r["change_pct"] < 0 else INK2
        ax.text(0.0, 1.03, f"{r['change_pct']:+.0f}% night 1→{len(full)} · {r['n_down']}/{r['n']} mice down · Friedman {ptxt}",
                transform=ax.transAxes, fontsize=8.3, color=col, fontweight="bold", va="bottom")
        for xx, mm, cc in zip(xs, mu, ci):
            ax.annotate(f"{mm:+.2f}", (xx, mm + cc), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8,
                        color=INK, path_effects=[pe.withStroke(linewidth=3, foreground=BG)], zorder=6)
        ax.set_xticks(xs, labels, fontsize=8)
        ax.set_xlim(0.7, len(full) + 0.3)
        ax.grid(axis="y", color=GRIDC, lw=0.5)
        ax.set_title(title, fontsize=11.5, pad=22)
        lim = np.nanmax(np.abs(C)) * 1.12
        ax.set_ylim(-lim, lim)
    axs[0].set_ylabel("change vs the mouse's own 4-night mean\n(percentage points of tracked time)")
    fig.tight_layout(w_pad=3)
    headline(fig, "Each mouse relative to itself: novelty fades night by night",
             f"Individual mean removed · {len(has)} mice (thin lines, own colour) · thick = mean with 95% within-subject CI · whole dark phases")
    save(fig, "H2_habituation_within_mouse",
         "Each mouse's value on each night minus its own average over the four nights, so differences in baseline between mice are removed and "
         "only the change over nights is left. CI: Morey (2008) correction for repeated measures. Numbers above the mean = mean deviation (pp). "
         "Food zone shown as a reference with no habituation expected.")

    # ---- H3 四个区域放在同一把尺子上：每只鼠除以自己 4 晚的均值（= 100）
    lines = [("S-maze", "S-maze", "#257de0", "o"), ("Toys", "Novel objects", "#f47230", "s"),
             ("Food", "Food zone (reference)", "#5a5a5a", "D"), ("__open", "Open field (reference)", "#a8a8a8", "^")]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.axhline(100, color=AXISC, lw=1.0, zorder=1)
    xs = np.arange(len(full)) + 1
    ends = []
    h3 = {}
    for k_, (key, name, col, mk) in enumerate(lines):
        X = tab[key][has]
        X = X[np.isfinite(X).all(axis=1)]
        R = X / X.mean(axis=1, keepdims=True) * 100            # 相对自己均值的百分比
        J = R.shape[1]
        C = R - R.mean(axis=1, keepdims=True)
        se = C.std(axis=0, ddof=1) / np.sqrt(len(R)) * np.sqrt(J / (J - 1))
        ci = stats.t.ppf(0.975, len(R) - 1) * se
        mu = R.mean(axis=0)
        off = (k_ - 1.5) * 0.04                                 # 轻微错开，避免误差带完全重叠
        ax.fill_between(xs + off, mu - ci, mu + ci, color=col, alpha=0.16, lw=0, zorder=2)
        ax.plot(xs + off, mu, color=col, lw=2.6 if k_ < 2 else 2.0, marker=mk, ms=7, mec=BG, mew=1.2, zorder=4, label=name)
        fp = stats.friedmanchisquare(*R.T).pvalue
        h3[name] = {"index": mu.round(1).tolist(), "friedman_p": float(fp)}
        ends.append((mu[-1], f"{name}  {mu[-1]:.0f}  (" + ("p < 0.001" if fp < 0.001 else f"p = {fp:.2f}") + ")", col))
    end_labels(ax, xs[-1] + 0.06, np.array([e[0] for e in ends]), [e[1] for e in ends], [e[2] for e in ends], fs=8.5, dx_pt=10)
    ax.set_xticks(xs, [f"N{j}  {n['label']}" for j, n in zip(xs, full)], fontsize=8.5)
    ax.set_xlim(0.8, len(full) + 0.25)
    ax.set_ylabel("% of the mouse's own\n4-night mean")
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    ax.spines["right"].set_visible(False)
    headline(fig, "Interest in the maze and novel objects drops by ~40%; feeding and open-field use change little",
             f"Each mouse divided by its own 4-night mean (100 = its usual level), then averaged over {len(has)} mice · band = 95% within-subject CI")
    save(fig, "H3_habituation_relative", "Whole dark phases. Line-end numbers = night-4 level and Friedman test across the four nights. "
         "Normalising by each mouse's own mean puts small zones (maze, toys: a few % of time) and large zones (food, open field: 20–30%) on one scale.")
    res["relative_index"] = h3
    return res


# ================================================================ B1
def fig_B1(d: Data, save: Saver) -> None:
    M = len(d.mice)
    fig = plt.figure(figsize=(15, 0.29 * M + 2.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[M, 0.9], width_ratios=[40, 2.4, 0.5], hspace=0.08, wspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(d.cov_hour, aspect="auto", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest", extent=(0, d.nH, M - 0.5, -0.5))
    mouse_yticks(ax, np.arange(M), d.mice, d)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    axr = fig.add_subplot(gs[0, 1], sharey=ax)
    axr.set_xlim(0, 1)
    for i in range(M):
        axr.text(0.08, i, fmt_pct(d.coverage_mouse[i]), va="center", fontsize=7.5, color=INK)
    axr.axis("off")
    axr.text(0.08, -0.9, "overall", fontsize=7.5, color=INK2)
    axs = fig.add_subplot(gs[1, 0], sharex=ax)
    axs.imshow(d.hour_is_dark[None, :].astype(float), aspect="auto", cmap=mcolors.ListedColormap([BG, "#8f8f8f"]), vmin=0, vmax=1,
               extent=(0, d.nH, 1, 0), interpolation="nearest")
    axs.set_yticks([0.5], ["dark"])
    axs.tick_params(axis="y", length=0, pad=13)
    for s in axs.spines.values():
        s.set_visible(False)
    time_axis(axs, d)
    ax.tick_params(axis="x", which="both", labelbottom=False, length=0)  # 共享 x 轴：只在暗期条下面标时间
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("fraction of the hour tracked", fontsize=8)
    cb.outline.set_visible(False)
    headline(fig, "Tracking coverage", f"Share of each hour with an identified position (tracks_1hz) · mean {fmt_pct(d.coverage_all)}", y=1.0)
    save(fig, "B1_tracking_coverage", "valid = false, or no row for the mouse in tracks_1hz, counts as not tracked.")


# ================================================================ B2
def untracked_split(d: Data, occluder_re: str):
    occl = np.array([bool(re.search(occluder_re, r["name"], re.I)) and not re.search(RE_MATERIAL, r["name"], re.I)
                     for r in d.regions] + [False])
    ar = np.arange(len(d.grid))
    cls = np.full(d.valid.shape, -1, np.int8)  # 0 巢内遮挡 1 真丢失 2 无先前位置；-1 = 有效
    for i in range(len(d.mice)):
        last = np.maximum.accumulate(np.where(d.valid[i], ar, -1))
        un, has = ~d.valid[i], last >= 0
        in_occ = occl[np.where(has, d.region_idx[i][np.maximum(last, 0)], -1)]
        cls[i][un & has & in_occ] = 0
        cls[i][un & has & ~in_occ] = 1
        cls[i][un & ~has] = 2
    return cls


def fig_B2(d: Data, save: Saver, args) -> dict:
    cls = untracked_split(d, args.occluder_regex)
    M = len(d.mice)
    hourly = np.stack([np.bincount(d.hb, weights=(cls == k).sum(axis=0), minlength=d.nH) for k in range(3)])
    hourly_frac = hourly / np.maximum(d.sec_per_hour * M, 1)
    per_mouse = np.stack([(cls == k).mean(axis=1) for k in range(3)], axis=1)
    pd.DataFrame({"mouse": d.labels, **{B2_CLASSES[k]: per_mouse[:, k] for k in range(3)}, "tracked": d.coverage_mouse}) \
        .to_csv(save.out / "B2_untracked_split.csv", index=False, encoding="utf-8-sig")
    cls2 = untracked_split(d, args.occluder_regex + r"|躲避|shelter|hide")

    fig = plt.figure(figsize=(15, 4.0 + 0.28 * M))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 0.28 * M + 0.6], hspace=0.32)
    ax = fig.add_subplot(gs[0])
    shade_dark(ax, d)
    x = np.arange(d.nH) + 0.5
    ax.stackplot(x, hourly_frac * 100, colors=[B2_COLORS[c] for c in B2_CLASSES], edgecolor=BG, linewidth=0.5, zorder=2)
    ax.set_ylim(0, 100)
    pct_fmt(ax, "y")
    ax.set_ylabel("share of all mouse-time")
    time_axis(ax, d)
    ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=1)
    ax.set_title("Per hour, all mice pooled (white = tracked; grey band = dark phase)")
    dot_legend(ax, [(c, B2_COLORS[c]) for c in B2_CLASSES], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3)

    ax2 = fig.add_subplot(gs[1])
    left = np.zeros(M)
    for k, c in enumerate(B2_CLASSES):
        ax2.barh(np.arange(M), per_mouse[:, k] * 100, left=left, color=B2_COLORS[c], height=0.74, edgecolor=BG, linewidth=0.9)
        left += per_mouse[:, k] * 100
    mouse_yticks(ax2, np.arange(M), d.mice, d)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    pct_fmt(ax2)
    ax2.spines["left"].set_visible(False)
    ax2.set_title("Per mouse: share of the whole record (remainder = tracked)")
    headline(fig, "Why is a mouse not tracked?", "Untracked time split by where the mouse was last seen", y=1.0)
    save(fig, "B2_untracked_split",
         f"Rule: for each untracked second, if the last valid position was inside a {'Nest' if args.occluder_regex == r'巢穴|nest' else 'matching'} region → likely "
         "occluded in nest; otherwise → truly lost; no valid position earlier in the record → no prior position.")
    gnames = [r["group"] for r in d.regions] + ["Open field"]
    ar = np.arange(len(d.grid))
    lost_by = {}
    for i in range(M):
        last = np.maximum.accumulate(np.where(d.valid[i], ar, -1))
        sel = cls[i] == 1
        if sel.any():
            lr = d.region_idx[i][last[sel]]
            for g, c in zip(*np.unique(np.array(gnames, dtype=object)[lr], return_counts=True)):
                lost_by[g] = lost_by.get(g, 0) + int(c)
    n_lost = max(sum(lost_by.values()), 1)
    lost_by = {k: round(v / n_lost, 4) for k, v in sorted(lost_by.items(), key=lambda kv: -kv[1])}
    log(f"  region group of the last valid position before 'truly lost' time: {lost_by}")
    tot = (cls >= 0).sum()
    return {"lost_last_seen_in": lost_by, "occluded": float((cls == 0).sum() / max(tot, 1)), "lost": float((cls == 1).sum() / max(tot, 1)),
            "no_prior": float((cls == 2).sum() / max(tot, 1)), "untracked_share": float(tot / cls.size),
            "occluded_incl_shelter": float((cls2 == 0).sum() / max(tot, 1))}


# ================================================================ B3
def _fmt_params(p: dict) -> str:
    parts = []
    for k, v in p.items():
        if isinstance(v, (list, dict)) and not v:
            continue
        if isinstance(v, dict):
            v = ", ".join(f"{a}={b}" for a, b in v.items())
        if isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) >= 10000:
            v = f"{v:,}"
        parts.append(f"{k}={v}")
    s = "  ".join(parts)
    return s if len(s) <= 95 else s[:93] + "…"


def fig_B3(d: Data, save: Saver) -> dict:
    acc = d.acceptance["acceptance"]
    items = acc["items"]
    n = len(items)
    fig, ax = plt.subplots(figsize=(14.5, 0.34 * n + 1.0))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(n, -0.45)
    ax.axis("off")
    for x, t in ((0.0, "status"), (1.25, "check"), (4.35, "what it checks"), (8.75, "key parameters")):
        ax.text(x + 0.05, -0.05, t, fontsize=8.5, color=INK2, va="bottom", fontweight="bold")
    for k, it in enumerate(items):
        bg, fg, lab = STATUS.get(it["status"], ("#c2c2c2", INK, it["status"]))
        y = k + 0.5
        if k % 2 == 0:
            ax.add_patch(Rectangle((0, k + 0.04), 14.6, 0.92, color="#f1efeb", lw=0, zorder=0))
        ax.add_patch(matplotlib.patches.FancyBboxPatch((0.07, k + 0.16), 1.0, 0.68, boxstyle="round,pad=0,rounding_size=0.18",
                                                       mutation_aspect=1 / 3, color=bg, lw=0, zorder=1))
        ax.text(0.57, y, lab, ha="center", va="center", fontsize=8, color=fg, zorder=2, fontweight="bold")
        ax.text(1.3, y, it["id"], va="center", fontsize=8, color=INK, family="monospace")
        ax.text(4.4, y, ACCEPTANCE_EN.get(it["id"], ""), va="center", fontsize=8.5, color=INK)
        ax.text(8.8, y, _fmt_params(it.get("params") or {}), va="center", fontsize=7.5, color=INK2)
    cnt = pd.Series([i["status"] for i in items]).value_counts().to_dict()
    verdict = acc.get("verdict")
    headline(fig, f"Acquisition acceptance: {str(verdict).upper()}",
             " · ".join(f"{cnt.get(s, 0)} {s}" for s in ("pass", "warn", "fail", "skip")), y=1.0)
    save(fig, "B3_acceptance", f"acceptance.json, checked {pd.to_datetime(acc.get('checked_at'), unit='s', utc=True).tz_convert(d.tz):%Y-%m-%d %H:%M} "
         f"({d.tz}), basis={acc.get('basis')}, frames={acc.get('frames'):,}. Acceptance checks that capture and processing completed; "
         "it does not check identity quality.")
    return {"verdict": verdict, "counts": cnt, "not_passed": [i["id"] for i in items if i["status"] in ("warn", "fail")]}


# ================================================================ B4
def fig_B4(d: Data, save: Saver) -> dict:
    f = d.features
    r = f[(f["subject_type"] == "run") & (f["window_type"] == "hour")]
    p = r.pivot_table(index="window_start", columns="feature_id", values="value")
    h = hour_index(d, p.index.to_numpy()) + 0.5
    idr = p["identified_ratio"].to_numpy() if "identified_ratio" in p else np.full(len(p), np.nan)
    unid = (p["unidentified_rows"] / p["captured_frames"]).to_numpy() if "unidentified_rows" in p else np.full(len(p), np.nan)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 5.6), sharex=True)
    for ax in (a1, a2):
        shade_dark(ax, d)
        ax.grid(axis="y", color=GRIDC, lw=0.6)
    a1.plot(h, idr * 100, color="#257de0", lw=2, marker="o", ms=2.5)
    a1.set_ylabel("identity confirmed (%)")
    a1.set_ylim(0, 105)
    a1.set_title("Share of identity rows with a confirmed mouse (RFID lock or identity model ≥ threshold), per hour")
    if np.isfinite(idr).any() and 0 < np.nanmax(idr) < 0.2:
        k = int(np.nanargmax(idr))
        a1.annotate(f"max {idr[k] * 100:.2f}%", (h[k], idr[k] * 100), xytext=(-8, -4), textcoords="offset points", ha="right", va="top", fontsize=8)
    a2.plot(h, unid, color="#f47230", lw=2)
    a2.set_ylabel("unconfirmed rows / frame")
    a2.set_ylim(bottom=0)
    a2.set_title("Unconfirmed track rows per frame (≈ mice seen but not identified)")
    time_axis(a2, d)
    fig.tight_layout()
    run = f[(f["subject_type"] == "run") & (f["window_type"] == "run") & (f["feature_id"] == "identified_ratio")]
    overall = float(run["value"].iloc[0]) if len(run) else None
    headline(fig, "Identity confirmation by hour", f"Whole record: {fmt_pct(overall)} of identity rows confirmed · grey = dark phase", y=1.0)
    save(fig, "B4_identity_by_hour", "Source: features.csv (subject_type = run, window_type = hour).")
    return {"identified_ratio_run": overall, "hours_identified_gt0": int(np.nansum(idr > 0)), "unid_per_frame_mean": float(np.nanmean(unid))}


# ================================================================ C  RFID
def fig_C(d: Data, save: Saver) -> dict:
    """RFID spatial exploration: readers_visited (number of distinct readers visited per hour). reader_transitions is not used: jitter between adjacent antennas would count as transitions."""
    mat = mouse_hour_feature(d, "readers_visited")
    reads = mouse_hour_feature(d, "reader_reads")
    tr = mouse_hour_feature(d, "reader_transitions")
    M = len(d.mice)
    silent = [i for i in range(M) if np.nansum(reads[i]) == 0]
    labels = [f"{d.labels[i]} (no reads)" if i in silent else d.labels[i] for i in range(M)]
    n_readers = int(np.nanmax(mat)) if np.isfinite(mat).any() else 1
    fig = plt.figure(figsize=(15, 0.29 * M + 2.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[M, 0.9], width_ratios=[40, 0.5], hspace=0.08, wspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(mat, aspect="auto", cmap=SEQ, vmin=0, vmax=n_readers, interpolation="nearest", extent=(0, d.nH, M - 0.5, -0.5))
    mouse_yticks(ax, np.arange(M), d.mice, d, labels=labels)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    axs = fig.add_subplot(gs[1, 0], sharex=ax)
    axs.imshow(d.hour_is_dark[None, :].astype(float), aspect="auto", cmap=mcolors.ListedColormap([BG, "#8f8f8f"]), vmin=0, vmax=1,
               extent=(0, d.nH, 1, 0), interpolation="nearest")
    axs.set_yticks([0.5], ["dark"])
    axs.tick_params(axis="y", length=0, pad=13)
    for s in axs.spines.values():
        s.set_visible(False)
    time_axis(axs, d)
    ax.tick_params(axis="x", which="both", labelbottom=False, length=0)  # 共享 x 轴：只在暗期条下面标时间
    cax = fig.add_subplot(gs[0, 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("readers visited in the hour", fontsize=8)
    cb.outline.set_visible(False)
    headline(fig, "RFID exploration", f"Distinct RFID readers visited per hour (grid of {n_readers} readers); independent of video identity", y=1.0)
    save(fig, "C1_rfid_readers_visited", "Source: features.csv (mouse × hour: readers_visited). First and last hours are partial.")

    hod = np.array([h.hour for h in d.hour_starts])
    full = d.sec_per_hour >= 3000
    keep = [i for i in range(M) if i not in silent]
    pm = np.full((len(keep), 24), np.nan)
    for hh in range(24):
        sel = (hod == hh) & full
        if sel.any():
            pm[:, hh] = np.nanmean(mat[keep][:, sel], axis=1)
    n = np.isfinite(pm).sum(axis=0)
    mu = np.nanmean(pm, axis=0)
    sem = np.nanstd(pm, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axvspan(0, _hh(d.lights_on), color=DARKBG, lw=0, zorder=0)
    ax.axvspan(_hh(d.lights_off), 24, color=DARKBG, lw=0, zorder=0)
    x = np.arange(24) + 0.5
    for i, row in zip(keep, pm):
        ax.plot(x, row, color=d.mcol[d.mice[i]], lw=0.8, alpha=0.45, zorder=1)
    ax.fill_between(x, mu - sem, mu + sem, color=INK, alpha=0.12, lw=0, zorder=2)
    ax.plot(x, mu, color=INK, lw=2.6, zorder=3)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_ylim(0, n_readers * 1.05)
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    ax.set_ylabel("readers visited per hour")
    headline(fig, "24-hour rhythm of RFID exploration", f"Group mean ± SEM (black) and each of {len(keep)} mice (own colour); grey = dark phase", y=1.0)
    save(fig, "C2_rfid_readers_visited_24h", "Each mouse is first averaged over days at the same clock hour; hours under 50 min are excluded.")
    lm = (hod >= _hh(d.lights_on)) & (hod < _hh(d.lights_off))
    ok_r = np.nansum(reads[keep], axis=1) > 0
    ratio = np.nanmedian((tr[keep] / np.where(reads[keep] > 0, reads[keep], np.nan))[ok_r])
    return {"silent_mice": [d.labels[i] for i in silent],
            "readers_visited_light": float(np.nanmean(mat[keep][:, lm & full])),
            "readers_visited_dark": float(np.nanmean(mat[keep][:, ~lm & full])),
            "n_readers_max": n_readers, "transitions_per_read_median": float(ratio)}


# ================================================================ 主流程
def main(argv=None):
    global FORMATS, MIN_WIDTH_PX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", required=True, help="name of the device that holds the record (checked against record.json; printed in the figure footers)")
    ap.add_argument("--record-id", required=True, help="record id (checked against record.json)")
    ap.add_argument("--data-dir", required=True, help="directory with the result files of the record (see Inputs above)")
    ap.add_argument("--out-dir", required=True, help="directory for figures, tables, metrics.json and summary_auto.md")
    ap.add_argument("--formats", type=parse_formats, default=("png", "pdf"), help="comma-separated output formats: png, pdf, svg (default: png,pdf)")
    ap.add_argument("--min-width-px", type=int, default=0,
                    help="raise the PNG dpi of each figure so that it is at least this many pixels wide (never below 200 dpi; default 0 = off)")
    ap.add_argument("--fetch-links", nargs="*", type=Path, help="JSON files saved from list_files(with_links=true); download them into --data-dir first, then draw")
    ap.add_argument("--fetch-only", action="store_true", help="download only, draw nothing")
    ap.add_argument("--min-coverage", type=float, default=0.05,
                    help="skip the figures that need per-mouse positions when the tracking coverage of the whole record is below this (default 5%%)")
    ap.add_argument("--force", action="store_true", help="draw them even when the coverage is too low")
    ap.add_argument("--occluder-regex", default=r"巢穴|nest", help="B2: regex of the region names that count as 'occluded in nest' (matched on the original region names)")
    ap.add_argument("--exclude", nargs="*", default=[], help="mice to exclude (alias or card id)")
    ap.add_argument("--keep-absent", action="store_true", help="keep the mice never seen by camera or RFID in the whole record (excluded by default)")
    ap.add_argument("--min-stay", type=int, default=2, help="A4: shortest stay (seconds)")
    ap.add_argument("--merge-gap", type=int, default=2, help="A4: longest tracking gap allowed inside a stay (seconds)")
    ap.add_argument("--max-transition-gap", type=int, default=300, help="A4: two stays further apart than this (seconds) do not count as a transition")
    args = ap.parse_args(argv)
    FORMATS, MIN_WIDTH_PX = args.formats, args.min_width_px

    data_dir, out = Path(args.data_dir), Path(args.out_dir)
    if args.fetch_links:
        fetch(args.fetch_links, data_dir)
        if args.fetch_only:
            return
    out.mkdir(parents=True, exist_ok=True)
    log(f"font: {setup_fonts()}")
    d = load(args)
    build_grid(d)
    M = len(d.mice)
    acc = d.acceptance["acceptance"] if d.acceptance else {}
    loc = lambda t: pd.to_datetime(t, unit="s", utc=True).tz_convert(d.tz)  # noqa: E731
    footer = (f"Record {args.record_id} · device {args.device} · {loc(d.grid[0]):%Y-%m-%d %H:%M} → {loc(d.grid[-1]):%Y-%m-%d %H:%M} ({d.tz}) · "
              f"{M} mice" + (f" ({', '.join(d.excluded)} excluded: never seen by camera or RFID)" if d.excluded else "")
              + f" · acceptance = {acc.get('verdict', 'none')}"
              + (" (video chunk / frame-count checks failed; not handled in these figures)" if acc.get("verdict") == "fail" else ""))
    save = Saver(out, footer)
    metrics = {"device": args.device, "record_id": args.record_id, "tz": d.tz, "n_mice": M,
               "start_local": f"{loc(d.grid[0]):%Y-%m-%d %H:%M:%S}", "end_local": f"{loc(d.grid[-1]):%Y-%m-%d %H:%M:%S}",
               "hours": d.nH, "coverage_all": d.coverage_all, "coverage_mouse": dict(zip(d.labels, map(float, d.coverage_mouse))),
               "mouse_colors": {d.alias[m]: d.mcol[m] for m in d.mice}, "excluded_mice": d.excluded, "skipped": {}}

    tl = check_timeline(d)
    metrics["timeline"] = tl
    log("\n== timeline.csv check ==")
    log(f"{tl['rows']} rows, {len(tl['mice'])}/{M} mice covered, {tl['span_ratio']:.4%} of the record duration")
    for c in tl.get("compare", []):
        log(f"  {c}")
    log("verdict: " + ("complete → region figures use the timeline" if tl["complete"] else "incomplete → region figures are computed from tracks_1hz + regions.json"))
    set_region_source(d, tl["complete"])
    metrics.update(region_source=d.a_source, timeline_overlapping_segments=d.tl_overlaps,
                   a_coverage_mouse=dict(zip(d.labels, map(float, d.a_cov_mouse))),
                   mice_without_data=[d.labels[i] for i in range(M) if not d.a_has[i]])

    log("\n== A1 ==")
    t = fig_A1(d, save)["table"]
    log("sum of the region shares per mouse and window (should be ≈ 1, error < 1%):")
    log(t.pivot(index="mouse", columns="window", values="sum").reindex(d.labels).to_string(float_format=lambda v: f"{v:.6f}"))
    metrics["share_sum_check"] = {"max_abs_err": float((t["sum"] - 1).abs().max()), "n_bad": int(((t["sum"] - 1).abs() >= 0.01).sum())}
    has = t[t["has_data"]]
    for w in ("light", "dark"):
        sub = has[has["window"] == w]
        tracked = 1 - sub["Not tracked"]
        for c in CATS:
            metrics[f"share_{w}_{c}"] = float(sub[c].mean())
        for c in CATS[:-1]:
            metrics[f"share_of_tracked_{w}_{c}"] = float((sub[c] / tracked.where(tracked > 0)).mean())

    log("\n== comparison with features.csv ==")
    fc = check_features(d)
    reg = pd.DataFrame(fc["region"])
    metrics["features_check"] = {"coverage_hour": fc["coverage_hour"], "region": {}}
    if len(reg):
        reg.to_csv(out / "check_region_share_vs_features.csv", index=False, encoding="utf-8-sig")
        log(reg.groupby(["source", "window", "cat"])["diff_pp"].agg(["mean", "min", "max"]).round(2).to_string())
        for src, g in reg.groupby("source"):
            metrics["features_check"]["region"][src] = {"max_abs_diff_pp": float(g["diff_pp"].abs().max()),
                                                        "n_absdiff_gt_2pp": int((g["diff_pp"].abs() > 2).sum()), "n": int(len(g)),
                                                        "mean_diff_pp_by_cat": g.groupby("cat")["diff_pp"].mean().round(2).to_dict()}
    log(json.dumps(metrics["features_check"], ensure_ascii=False))

    ori = heatmap_orientation(d)
    metrics["heatmap_orientation"] = ori
    if ori:
        a = np.array([v["as_is"] for v in ori.values()])
        fl = np.array([v["flipud"] for v in ori.values()])
        log(f"\n== heatmaps.json orientation: correlation as is {np.nanmin(a):.2f}–{np.nanmax(a):.2f}, flipped vertically {np.nanmin(fl):.2f}–{np.nanmax(fl):.2f}")
    ec = edge_check(d)
    metrics["edge_check"] = ec
    for k, v in ec.items():
        log(f"  inside the box vs inner band {k}: {v['inside_s']:,} / {v['inner_band_s']:,} = {v['inside_over_band']}")

    gate = d.coverage_all >= args.min_coverage or args.force
    if gate:
        log("\n== T / A / S ==")
        metrics["T1"] = fig_T1(d, save, args)
        metrics["T1b"] = fig_T1b(d, save)
        a2 = fig_A2(d, save)
        metrics["food_24h_profile"] = list(map(float, a2["profile"]["Food"]))
        metrics["water_24h_profile"] = list(map(float, a2["profile"]["Water"]))
        metrics["A3"] = fig_A3(d, save)
        a4 = fig_A4(d, save, args)
        metrics["transitions"] = a4["transitions"]
        metrics["food_visits"] = a4["visits"].drop(columns=["card_id"]).to_dict("records")
        s = fig_S(d, save)
        metrics["stability"] = {"nights": s.get("nights"), "stats": s.get("stats")}
        log("\n== metric screen (stability × trend) ==")
        tab, wins, pair_tabs = screen_table(d, args)
        tab.to_csv(out / "S_screen_values.csv", index=False, encoding="utf-8-sig")
        sst = screen_stats(tab)
        sst.to_csv(out / "S_screen_stats.csv", index=False, encoding="utf-8-sig")
        log(sst[["phase", "metric", "icc", "kendall_w", "q_w", "trend_pct_per_day", "q_trend"]].round(3).to_string(index=False))
        fig_S3(d, save, sst)
        metrics["S4"] = fig_S4(d, save, tab, sst, wins)
        metrics["S5"] = fig_S5(d, save, pair_tabs, wins)
        log("\n== within-mouse correlations between metrics ==")
        metrics["R"] = fig_R(d, save, args)
        metrics["R_rhythm_removed"] = fig_R(d, save, args, adjust=True, names=(
            "R4_correlation_per_mouse_rhythm_removed", "R5_correlation_consistency_rhythm_removed", "R6_correlation_average_rhythm_removed"))
        log("\n== behavioural fingerprint ==")
        metrics["F"] = fig_F(d, save, args)
        log(json.dumps({k: v for k, v in metrics["F"].items() if k != "self_match"}, ensure_ascii=False, default=str))
        log("\n== measurement stability ==")
        metrics["P"] = fig_P(d, save, args)
        metrics["P4"] = fig_P4(d, save, args)
        metrics["H"] = fig_H(d, save, args)
        log(pd.DataFrame(metrics["H"]).T.to_string())
        log(pd.DataFrame(metrics["P4"]).T.round(2).to_string())
        log(json.dumps({k: v for k, v in metrics["P"].items() if k != "reliability_median"}, ensure_ascii=False, default=str))
        log("\n== metric distributions ==")
        metrics["D"] = fig_D(d, save, args)
        log(pd.DataFrame(metrics["D"]["summary"]).to_string(index=False))
        log(json.dumps(metrics["D"]["extremes"], ensure_ascii=False))
        log(json.dumps({k: v for k, v in metrics["R"].items() if k != "typicality"}, ensure_ascii=False, default=str)[:3000])
        for k, v in (s.get("stats") or {}).items():
            log(f"  stability {k}: ICC {v['icc']:.2f} [{v['icc_lo']:.2f}, {v['icc_hi']:.2f}], Kendall's W {v['kendall_w']:.2f} (p={v['p']:.2g}), n={v['n_mice']}")
    else:
        reason = f"tracking coverage of the whole record {d.coverage_all:.4%} < threshold {args.min_coverage:.0%}"
        for k in ("T1", "T1b", "A2", "A3", "A4", "S1", "S2"):
            metrics["skipped"][k] = reason
        log(f"\n⚠️ skipping T/A2–A4/S: {reason} (use --force to draw them anyway)")

    log("\n== B / C ==")
    fig_B1(d, save)
    pd.DataFrame(d.cov_hour, index=d.labels, columns=[h.strftime("%m-%d %H") for h in d.hour_starts]) \
        .to_csv(out / "B1_coverage_by_hour.csv", encoding="utf-8-sig")
    metrics["B2"] = fig_B2(d, save, args)
    if d.acceptance:
        metrics["B3"] = fig_B3(d, save)
    if d.features is not None:
        metrics["B4"] = fig_B4(d, save)
        metrics["C"] = fig_C(d, save)

    metrics["figures"] = save.saved
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_auto_summary(out, metrics)
    log(f"\ndone: {len(save.saved)} figures → {out}")


def write_auto_summary(out: Path, m: dict) -> None:
    """Write summary_auto.md: the key numbers of the run as a short Markdown list."""
    L = [f"# Automatic summary: {m['record_id']} ({m['device']})", "",
         f"- Time {m['start_local']} → {m['end_local']} ({m['tz']}), {m['hours']} hours, {m['n_mice']} mice; no tracking data: {m.get('mice_without_data') or 'none'}",
         f"- Tracking coverage of all mice (tracks_1hz) {m['coverage_all']:.2%}" + (" (⚠️ too low)" if m["coverage_all"] < 0.05 else ""),
         f"- timeline.csv: {m['timeline']['rows']} rows, {len(m['timeline']['mice'])} mice covered, {m['timeline']['span_ratio']:.4%} of the record → "
         + ("complete" if m["timeline"]["complete"] else "incomplete"),
         f"- Source of the region figures: {m.get('region_source')}",
         f"- Self-check, sum of region shares: largest error {m['share_sum_check']['max_abs_err']:.1e}, {m['share_sum_check']['n_bad']} above 1%",
         f"- Food zone, share of all time (mean of the mice with data), light / dark: {m['share_light_Food']:.2%} / {m['share_dark_Food']:.2%}; "
         f"share of tracked time: {m['share_of_tracked_light_Food']:.2%} / {m['share_of_tracked_dark_Food']:.2%}",
         f"- Untracked time: occluded in nest {m['B2']['occluded']:.2%}, truly lost {m['B2']['lost']:.2%}, no prior position {m['B2']['no_prior']:.2%}"
         f" (occluded incl. shelters {m['B2']['occluded_incl_shelter']:.2%}); last position before truly lost {m['B2'].get('lost_last_seen_in')}",
         ]
    for src, v in (m.get("features_check", {}).get("region") or {}).items():
        L.append(f"- Region shares vs features ({src}): largest difference {v['max_abs_diff_pp']:.2f} pp, |difference| > 2 pp in {v['n_absdiff_gt_2pp']}/{v['n']}; "
                 f"mean by category {v['mean_diff_pp_by_cat']}")
    for k, v in ((m.get("stability") or {}).get("stats") or {}).items():
        L.append(f"- Stability {k}: ICC {v['icc']:.2f} [{v['icc_lo']:.2f}, {v['icc_hi']:.2f}], Kendall's W {v['kendall_w']:.2f} (p={v['p']:.2g}, n={v['n_mice']})")
    if m.get("edge_check"):
        L.append(f"- Food / water, inside the box vs inner band: { {k: v['inside_over_band'] for k, v in m['edge_check'].items()} }")
    if "B3" in m:
        L.append(f"- acceptance: {m['B3']['verdict']}, not passed: {', '.join(m['B3']['not_passed'])}")
    if "B4" in m:
        L.append(f"- Identity confirmed (run): {fmt_pct(m['B4']['identified_ratio_run'] or 0)}")
    if "C" in m:
        L.append(f"- RFID: no reads for {m['C']['silent_mice'] or 'none'}; readers visited per hour, light {m['C']['readers_visited_light']:.1f} / dark {m['C']['readers_visited_dark']:.1f}")
    for k, v in m["skipped"].items():
        L.append(f"- **{k} not drawn**: {v}")
    L += ["", "Figures: " + ", ".join(m["figures"])]
    (out / "summary_auto.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
