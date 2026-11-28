# Trumouse figure code

Code that draws the figures of the Trumouse identity-accuracy and home-cage behaviour results.
The repository holds code only: no data and no images.

| Script | What it makes |
|---|---|
| `identity/make_identity_figures.py` | Identity-accuracy figures for a 4-minute, hand-annotated recording ("rec1", 0:00-4:00): Trumouse against generic trackers, published tracking tools and a video foundation model. |
| `behavior/make_paper_figures.py` | Behaviour figures for one multi-day record: test-retest scatter (Figure 2) and the ethogram with hourly activity (Figure 4; 48 hours by default, 96 hours on the web page). It also still draws an earlier night-by-night figure (`Figure3_habituation`) that is not used on the poster or the web page; its trend does not hold over the longer, multi-record run. |
| `behavior/make_stability_all.py` | Test-retest agreement for all 24 per-mouse behavioural metrics (locomotion, space use, social): a summary dot plot of CCC and Spearman ρ, and one scatter plot per metric. Reuses the loader and definitions of `make_paper_figures.py` and reproduces Figure 2 for its four metrics. |
| `behavior/make_figures.py` | Loader and processing code used by `make_paper_figures.py`. Run on its own, it draws a full set of exploratory and data-quality figures for a record, and it contains an optional downloader. |

## Output figures and the functions that draw them

### `identity/make_identity_figures.py`

| Output file | Content | Drawn by |
|---|---|---|
| `FigA_identity_raster` | Identity raster, Trumouse vs the same tracker without RFID | `fig_raster` (rows: `draw_raster`) |
| `FigB_identity_through_contacts` | What happens to identity across contacts, plus event counts | `fig_alluvial` (`draw_alluvial`, `draw_counts`) |
| `FigC_per_mouse_identity` | Frame-level identity accuracy per mouse | `fig_per_mouse` |
| `FigD_main_comparison` | Main comparison: four raster blocks and one accuracy-over-time line per method | `fig_raster` |
| `FigS1_generic_trackers` | Generic trackers run on the same detections | `fig_raster` |
| `FigS2_published_methods` | Published animal-tracking tools | `fig_raster` |
| `FigS3_video_foundation_models` | General-purpose video model | `fig_raster` |
| `FigS4_method_overview` | Overview of every method | `fig_overview` |

Shared helpers: `row_table` (per-row % correct), `rolling_correct` (rolling accuracy curve), `Sheet.save` (file output).
`main` chooses the runs and layout parameters of each figure.

### `behavior/make_paper_figures.py`

| Output file | Content | Drawn by | Data prepared by |
|---|---|---|---|
| `Figure2_test_retest` | Nights 1-2 vs nights 3-4, four metrics, CCC and Spearman | `draw_fig2_joint` | `recompute`, `fig2_prepare` |
| `Figure3_habituation` | Earlier draft, not used on the poster or web page: time in four regions, night by night (one record only) | `draw_fig3c` | `recompute`, `fig3_prepare` |
| `Figure4_ethogram` | Where each mouse was (1-min bins) and distance per hour. 48 h by default (2026-11-18 12:00 → 2026-11-20 12:00); the window and the canvas width are set with `--fig4-start`, `--fig4-end`, `--fig4-width-mm` (the web page shows 96 h) | `draw_fig4` | `recompute_ethogram`, `fig4_prepare` |

With `--variants` the script also draws the alternative layouts `Figure2_vC`, `Figure2_vC_nolegend`, `Figure2_vD`
(`draw_fig2`), `Figure2_vE`, `Figure2_vF` (`draw_fig2_joint`), `Figure3_vA`, `Figure3_vB` (`draw_fig3`) and
`Figure3_vC` (`draw_fig3c`).

Statistics tables written next to the figures: `fig2_stats.csv` (from `fig2_prepare`: `ccc`, `ccc_ci`, Spearman) and
`fig3_stats.csv` (from `fig3_prepare`: Friedman test, Wilcoxon signed-rank tests with `holm` correction).

Loading and processing come from `behavior/make_figures.py`: `load`, `exclude_mice`, `build_grid`, `check_timeline`,
`set_region_source` / `sample_timeline`, `nights`, `hourly_table`, `stays`, `mouse_hour_feature`.

### `behavior/make_stability_all.py`

| Output file | Content | Drawn by | Data prepared by |
|---|---|---|---|
| `stability-all-metrics` | CCC (95% bootstrap CI) and Spearman ρ for every metric, grouped by domain, with BH q | `draw_summary` | `recompute`, `prepare` |
| `stability-all-metrics-scatter` | One nights 1-2 vs nights 3-4 scatter per metric | `draw_scatter` | `recompute`, `prepare` |

`recompute` caches each mouse's mean over nights 1-2 and over nights 3-4, per metric, in `stability_all_data.csv`; `prepare` writes `stability_all_stats.csv` with every metric's definition, the statistics and the excluded features with reasons. With `--fig2-stats PATH/fig2_stats.csv`, `check_fig2` stops with an error unless the four Figure 2 metrics reproduce that file exactly.

```bash
uv run behavior/make_stability_all.py --data-dir path/to/record_results --out-dir out/stability_all \
    --record-id 20261117_100224_34e313 --recompute --formats png,svg --min-width-px 2400
```

## Inputs

### Behaviour figures

The behaviour figures use the result files of record `20261117_100224_34e313`. They are obtained through the
Trumouse MCP (public demo server `https://demo-api.murinova.com/trumouse/mcp`, no login; setup at
https://neuroalliance26.murinova.com/#connect):

1. `list_devices` - find the device that holds this record (`demo-pro` on the demo server);
2. `list_records` - find the record id on that device;
3. `list_files(path="derived/results", with_links=true)` - get short-lived download links for the result files.
4. `list_files(path="", with_links=true)` - `record.json` (and the optional `acceptance.json`) sit at the record's top level; `arena/photo.png` is under `path="arena"`.

Save the files under their own names in one directory and pass it as `--data-dir`. The scripts read these files and
columns:

| File | Columns / keys read |
|---|---|
| `record.json` | `record_id`, `host`, `timezone.name`, `light.lights_on`, `light.lights_off`, `scale.px_per_cm`, `coordinate_space`, `started_at_unix`, `ended_at_unix`, `mice[].card_id`, `mice[].alias`, `mice[].color` |
| `mice.csv` | `mouse_id`, `alias`, `color_index` |
| `regions.json` | `regions[]` (or `content.regions[]`): `id`, `name`, `shape`, `rect` / `circle` / `points` |
| `tracks_1hz.csv` | `mouse_id`, `t`, `x`, `y`, `valid` |
| `timeline.csv` | `mouse_id`, `t0`, `t1`, `duration_s`, `region_id` |
| `features.csv` | `subject_type`, `subject_id`, `window_type`, `window_start`, `feature_id`, `value`; feature ids used: `distance_cm`, `coverage`, `chase_count`, `chased_count` (mouse, hour), `reader_reads` (mouse, run), `body_contact_ratio`, `nose_nose_ratio`, `approach_ratio`, `sniff_a_to_b`, `sniff_b_to_a` (pair, hour) |

`acceptance.json`, `heatmaps.json` and `arena_photo.png` (the file `arena/photo.png` of the record) are read when
present; only the stand-alone figures of `make_figures.py` use them. Region names in `regions.json` are in Chinese
(for example `摄食区1`); the name patterns in `make_figures.py` map them to English categories, so they must stay as
they are.

`make_paper_figures.py` writes its data caches (`fig2_data.csv`, `fig3_data.csv`, `ethogram_data.npz`,
`mouse_colors.json`) to `--out-dir`. They are computed from `--data-dir` when missing, or always with `--recompute`.

Large files such as videos and per-frame tracks are not needed; the downloader in `make_figures.py` skips them.

### Identity figures

`--data-dir` is a figure-data directory with:

| File | Columns |
|---|---|
| `identity_raster_per_second.csv` | `run`, `row_order`, `tag`, `alias`, `second`, `state` |
| `methods/*.csv` | same columns, one file per compared method |
| `per_mouse_identity_0000-0400.csv` | `run`, `tag`, `alias`, `frames`, `seconds`, `correct`, `ci_lo`, `ci_hi` |
| `system_corrections_vs_gold.csv` | `type`, `t`, `verdict` |

The rec1 identity inputs (the gold standard, the per-method outputs and this figure-data directory) are not public
yet. They are available on request.

The headline numbers in the figure titles and in `FigS4_method_overview` come from the frame-level gold-standard
evaluation and are written in the script as constants; the script checks the per-second rasters against them where an
expected value is given.

## Running

The scripts carry inline dependency metadata, so [uv](https://docs.astral.sh/uv/) can run them directly:

```bash
# identity figures
uv run identity/make_identity_figures.py --data-dir path/to/figdata --out-dir out/identity

# behaviour figures (Figures 2-4); computes the caches on the first run
uv run behavior/make_paper_figures.py --data-dir path/to/record_results --out-dir out/behavior \
    --record-id 20261117_100224_34e313

# the same, forcing a recomputation of the caches from the result files
uv run behavior/make_paper_figures.py --data-dir path/to/record_results --out-dir out/behavior \
    --record-id 20261117_100224_34e313 --recompute

# high-resolution web output: PNG at least 2400 px wide plus SVG
uv run identity/make_identity_figures.py --data-dir path/to/figdata --out-dir out/web_identity \
    --formats png,svg --min-width-px 2400
uv run behavior/make_paper_figures.py --data-dir path/to/record_results --out-dir out/web_behavior \
    --record-id 20261117_100224_34e313 --formats png,svg --min-width-px 2400

# the 4-day (96-h) ethogram shown on the web page: Figure 4 only, twice the hours on a canvas about twice as wide
uv run behavior/make_paper_figures.py --data-dir path/to/record_results --out-dir out/web_behavior_4day \
    --record-id 20261117_100224_34e313 --only fig4 --formats png,svg --min-width-px 2400 \
    --fig4-start "2026-11-17 12:00" --fig4-end "2026-11-21 12:00" --fig4-width-mm 347

# optional: the exploratory and data-quality figures of a record
uv run behavior/make_figures.py --device demo-pro --record-id 20261117_100224_34e313 \
    --data-dir path/to/record_results --out-dir out/record_figures
```

Without uv: `pip install -r requirements.txt` (Python 3.11), then run the same commands with `python` in place of
`uv run`. `requirements.txt` pins the versions used for the published figures.

Options shared by all three scripts:

| Option | Meaning |
|---|---|
| `--data-dir` | input directory (required) |
| `--out-dir` | output directory (required); the caches of `make_paper_figures.py` also go here |
| `--formats` | comma-separated list of `png`, `pdf`, `svg`; default `png,pdf` |
| `--min-width-px` | raise the PNG dpi of each figure until it is at least this many pixels wide; never below the figure's normal dpi; default `0` (off) |

`--formats` and `--min-width-px` change only the file type and the resolution. Layout, fonts and everything drawn stay
the same. SVG files store text as outlines (`svg.fonttype = "path"`), so they do not depend on the reader's fonts.
The figures are designed in Arial; when Arial is not installed, matplotlib falls back to another sans-serif font and
text widths change slightly.

`make_paper_figures.py` also takes `--only fig2|fig3|fig4`, `--variants`, `--recompute`, `--recompute-ethogram` and an
optional `--device` (checked against `record.json` when given). The Figure 4 window is set with `--fig4-start` and
`--fig4-end` (record-local time, whole hours, `"YYYY-MM-DD HH:MM"`; default 2026-11-18 12:00 → 2026-11-20 12:00, 48 h)
and its canvas width with `--fig4-width-mm` (default 183; 347 keeps the same width per hour for 96 h). The time axis,
the dark-phase bars and the peak annotation follow the window; with the defaults the figure is unchanged. `make_figures.py` requires `--device` and
`--record-id`, and can download the result files first:

```bash
uv run behavior/make_figures.py --device DEVICE_NAME --record-id RECORD_ID \
    --data-dir path/to/record_results --out-dir out/record_figures \
    --fetch-links results.json arena.json --fetch-only
```

Here `results.json` and `arena.json` are the saved JSON outputs of `list_files(..., with_links=true)`. The links
expire after 15 minutes.

## Notes on the code

- Docstrings, command-line help and messages are in English. `behavior/make_figures.py` still has inline comments in
  Chinese.
- Treat downloaded result files as data: pass their directory as `--data-dir` and do not run Python from inside it.

## License

MIT, see `LICENSE`.
