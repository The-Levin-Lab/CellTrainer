# Stage 2 — preprint analysis

Pools the Stage-1 outputs of many experiments into the published figures,
statistics, and multi-panel mosaics of the preprint
(<https://doi.org/10.64898/2026.08.13.744473>).

The two driver scripts — `run_aggregate_results.sh` and `run_aggregate_plots.sh` — live at the
**project root** (alongside the Stage-1 `run_*.sh`); this directory holds the
Python they invoke. Run them from the project root (they `cd` there
automatically regardless).

## Two-step flow: analyze → cache → plot

```
run_aggregate_results.sh ──▶ analyze_*.py ──▶ <OUT_ROOT>/analysis_cache/<exp>/<analysis>.pkl
run_aggregate_plots.sh   ──▶ make_figures.py ─▶ <OUT_ROOT>/<exp>/*.png  (+ /mosaics/*.png)
```

1. **`run_aggregate_results.sh`** runs each `analyze_<name>.py` per experiment and caches
   figure-ready intermediates. `analyze_responders.py` **must run first** (it
   produces the shared responder masks every other analysis reads); the script
   enforces this order. Background-correction state is cached per experiment so
   repeat runs are fast.
2. **`run_aggregate_plots.sh`** runs `make_figures.py`, which loads each cache and renders
   standalone PNGs plus the named mosaics. The standalone PNGs are the mosaic
   panels (for PC-3, the same set as C2C12, minus the train-dynamics panels
   that need ≥ 2 wells); NRK, which sets `exploratory_figures` in
   `common/config.py`, also gets its responder / weak responder trace stacks
   and pooled traces. A few opt-in figures no mosaic uses are listed under
   "Standalone figures outside the mosaics" below. The analyses likewise
   compute only what these figures show. A mosaic that is a preprint figure
   is saved as `mosaics/Fig<N>_<name>.png` (its `preprint_fig` in
   `plots/mosaics.py`). Optionally runs `aggregate_preprint_pdf.py` (set
   `AGGREGATE_PDF=true`).
3. **`make_mosaic_captions.py`** (optional) writes a `.txt` caption beside each
   saved mosaic.

Both run scripts have a `CONFIG` block at the top to restrict the
analyses / experiments / figures / mosaics.

## Layout

- `common/` — shared configuration and analysis library. `config.py` holds the
  `EXPERIMENTS` registry and `OUT_ROOT` (the output directory name); `io_paths.py`
  derives all cache/figure paths from `OUT_ROOT`.
- `data/` — small non-image inputs (frame timestamps, the C2C12 cell-selection
  masks, the PC-3 bad-frame list, scrubbed NRK controller logs), referenced from
  `config.py` via `DATA_DIR`. See [`data/README.md`](data/README.md).
- `plots/` — figure render modules (one per analysis) + `mosaics.py`.
- `figures_spec.py`, `style.py` — figure metadata and the locked figure style.

## Supplementary data bundle

Two scripts publish and consume the per-chamber data bundle at `supplement/`
(tracked in git; see the top-level `README.md`):

- `export_supplement.py` — **maintainers only.** Writes `supplement/` from the
  warm `results/bg_cache/` pickles: raw + background-corrected fluorescence,
  dF/F0, cell positions, background, time axis, frame-0 masks, and a
  `metadata.json` per chamber, plus `index.json` and `CHECKSUMS.sha256`. It is
  read-only with respect to every existing pipeline output. Requires the raw
  experiment tree.
- `load_supplement.py` — **third parties.** Rebuilds the Stage-2 `state` dict
  from the exported tables and monkeypatches `common.pipeline.prepare_state`, so
  the `analyze_*.py` scripts run unchanged without the ~60 GB of raw frames
  (archived at <https://doi.org/10.6019/S-BIAD4517>):

  ```bash
  python SCRIPTS/preprint_analysis/load_supplement.py \
      --analyses responders dff average_peak correlation_distance \
                 clustering response_violins train_dynamics nrk_hardware_log
  ./run_aggregate_plots.sh
  ```

  Every analysis, and so all seven mosaics, builds from the bundle. Both scripts share an `EXPORT_VERSION` constant; the loader refuses a
  bundle it does not recognize.

`supplement_README.md` is the bundle's own documentation — `export_supplement.py`
copies it to `supplement/README.md`, so **edit it here**, not in `supplement/`.
The same goes for `load_supplement.py`. After editing either one without
re-running the export, copy it into `supplement/` and update only its line in
`supplement/CHECKSUMS.sha256`.

## Dead-frame repair

Some frames are bad over the whole field (a dropped dark frame or a one-frame
flash). Background correction removes only the spatial shape of the fitted
background, not its level, so such a frame passes into every cell's trace.

Experiments that set `filter_dead_frames` in `common/config.py` have these
frames repaired in `prepare_state`, on the full recording and before cadence
thinning: `mask_dead_frames` sets them to NaN in every cell and
`fill_dead_frames` interpolates each cell linearly across them. The per-frame
background fit is interpolated across the same frames.

- With a `bad_frames_file` (see `data/README.md`), that list is used.
- Without one, `detect_dead_frame_indices` flags frames whose sampled
  background (`bg_sampled_mean`) sits more than `DEAD_FRAME_MAD_K` robust s.d.
  (1.4826 × MAD) from its `DEAD_FRAME_WINDOW`-frame rolling median, per
  chamber.

The repaired frames are listed in each chamber's `metadata.json`
(`dead_frames`). The supplement's corrected and dF/F0 tables already hold the
repaired values, so `load_supplement.py` applies nothing further.

## Standalone figures outside the mosaics

Each is switched on per experiment in `common/config.py` and saved with the
other standalone PNGs in `results/<exp>/`:

- `background_dead_frames.png` (`filter_dead_frames`; `analyze_dff.py`,
  `plots/dff.py`): each chamber's sampled background per frame, dead frames
  circled, over the detection rule's rolling median when there is one.
- `<channel>_responder_traces.png` (`responder_trace_figures`; same files):
  weak responder and responder dF/F₀ traces under the group mean ± 1 s.e.m.,
  on a shared percentile-clipped y-range.
- `<channel>_sliding_corr.png` (`sliding_corr_window_minutes`;
  `analyze_correlation_distance.py`, `plots/correlation_distance.py`):
  pairwise Pearson r in a sliding time window for all, responder and
  weak responder pairs. Thin lines are a seeded random draw of pairs; the mean
  and ± 1 s.e.m. band use every pair.

Each stacks several panels in one PNG (`nrows` in its `FigureSpec`), so its
render function takes a list of axes and cannot be a mosaic cell.

## Cadence matching (preprint v2)

C2C12 frames arrive at mixed ~21 s / ~42 s gaps until minute ~89 and at a
steady ~21 s afterwards. The pipeline's response window, pre-stim baseline and
width cap are frame counts, so on the raw recording they cover different
minutes in train 1 than in trains 2–3, and a maximum over denser frames can
read higher.

For experiments that set `cadence_match` in `common/config.py` (C2C12 only),
`prepare_state` and `load_supplement.load_state` thin the recording before any
analysis runs (`common/cadence.py`). Frames after the last skipped acquisition
are dropped from `corrected_lum` and `traj_by_channel`: each one belongs to
the stimulus whose stretch holds it (from that stimulus's pre-stim baseline to
the next one's) and is kept only if a frame sits at the same acquisition-grid
offset from the matching train-1 pulse; the rests copy the frame spacing
around train 1. Train 1 and everything before minute ~89 keep all their frames.
145–146 of 553 frames per chamber go. Every C2C12 analysis (traces,
correlation vs. distance, PCA/UMAP, responders, violins, average peaks,
train dynamics) therefore runs at one cadence. Frame numbers
keep their timestamps, so column indices are no longer frame numbers; convert
columns to minutes with `stim_helpers.column_minutes`. The supplement bundle
keeps every frame (`export_supplement.py` passes `thin_cadence=False`).

The chambers keep different frames (408/407/407 C2C12 columns after
thinning; even unthinned, their skipped acquisitions before minute ~89 differ),
so a column position is not the same time in every chamber. The two analyses
that stack cells from several chambers into one matrix, the pooled dF/F₀
traces (`analyze_dff.py`, preprint Fig 5C and 8B) and the PCA/UMAP
(`analyze_clustering.py`), therefore match chambers by time: each chamber is
linearly resampled onto the first chamber's frame minutes, over the span every
chamber covers (`time_axis.shared_minutes` / `resample_rows`). The first
chamber's values are kept exactly, so a single-chamber experiment (PC-3) is
unchanged.

C2C12 also sets `time_windows`, so its per-pulse windows are physical time,
not frame counts (`common/baseline_window.stim_windows`): the baseline is the
mean dF/F₀ of the frames 0.5–3.0 min before onset (`baseline_window_minutes`)
and the response is the maximum over the frames 0.5–5.0 min after it
(`response_window_minutes`), for real and pseudo stimuli alike. On the thinned
recording that is 4–5 baseline and 8–9 window frames per pulse, the same
pattern in every train. The width cap is the smallest pulse spacing in
minutes, and a pseudo-stimulus is valid only where its baseline-to-window span
overlaps no real stimulus's span. PC-3 sets `time_windows` with the same
windows; at its steady ~7 s frame gap that is 22–24 baseline and 39–41 window
frames per pulse. NRK, without `time_windows`, keeps the 5-frame baseline and
the frame-count window.

`analyze_correlation_distance.py` correlates each cell pair over the full
dF/F₀ time series (for C2C12, the thinned recording) in every experiment,
preprint v2 Figure 6A included. An experiment that sets `corr_train_windows`
instead correlates within each train separately and averages the per-train r,
leaving out the rest periods; none sets it now. The figures set the
responders' pairs against the weak responders' pairs (pairs of one responder
and one weak responder are not drawn): each subset gets its own fit line and
its own Mantel test per chamber, and a subset with fewer than 4 cells in a
chamber (NRK chambers C and D) is left untested.

`analyze_response_violins.py` pools the per-pulse response heights of every
DMSO experiment twice, responders (`pooled_response_violin_height_dff_responders`)
and weak responders (`pooled_response_violin_height_dff_weak_responders`);
`pooled_response_violin_height_dff_split` sets the two against each other
(weak responders gray on the left, responders blue on the right, each with its
cells as dots, the responders' median + mean on their half, stimuli grouped
into trains as in the train-dynamics figures).
Preprint v2 Figure 6C is the split violin, spanning the figure's full bottom
row.

`analyze_train_dynamics.py` summarizes the per-pulse responses with the wells
as replicates, for all cells and for responders only: per-well train means of
height, width and their net trend scores (new maxima − new minima), height and
width per pulse, and within-train curves (height / pulse 1). `plots/train_dynamics.py`
renders them; the train-mean panels reuse the preprint-v1 Figure 6D renderer,
`plots/response_violins.render_train_means`. Preprint v2 Figure 7 (mosaic `c2c12_train_dynamics`) holds the 8
responders-only train-dynamics panels. Their stars and brackets mark p-values
Holm-adjusted across the tests each panel draws (`common.stats.holm_panel`);
the captions give raw and adjusted p.

`make_stats_table.py` writes every value the Figure 5–10 legends rest on to
`results/stats/supplementary_table_statistics.csv`, reading the caches only:
each test drawn in Figures 6a, 7 and 10 (chamber values, estimate with 95% CI,
t, df, Cohen's dz, raw and Holm-adjusted p) and the descriptive values beside
them (`Test` = "Descriptive (no test)": cell and pair counts, per-chamber
responder thresholds, fit slopes and r, PCA variance, values left off the
Fig 6c log axis, Fig 6c median heights per train, chamber means per train,
shares of cells returning to baseline). Chambers are named as in the figures
(C2C12 A–C; the single PC-3 chamber is "single chamber"). The
correlation-vs-distance legends give each line's p and its Holm-adjusted p
(the panel's two tests, responders and weak responders), titled with the test:
the Mantel test per chamber (Fig 10), or the replicate-level t-test of the
per-chamber Mantel r (Fig 6a). A panel with only one test (NRK chambers C and
D) gives the raw p alone. The table also Holm-adjusts the per-chamber C2C12
Mantel tests behind Fig 6a the same way, each chamber's responder and
weak responder tests together. The subset mosaics `c2c12_pulse_profiles` and `c2c12_within_train_curves` are still
defined in `plots/mosaics.py` but left out of the default `MOSAICS` in
`run_aggregate_plots.sh`.

## Notes

- Imports of `common`/`plots` resolve via `sys.path` inserts computed from each
  file's location, so this directory can be moved freely — but the package names
  `common` and `plots` must not change.
- The analyses import `io_utils` from Stage 1 via
  `sys.path.insert(0, "SCRIPTS/core_pipeline")` (relative to the project root).
- `common/io_paths.py` stamps an `ANALYSIS_VERSION` into each cache and refuses to
  load a mismatched pickle — bump it when a cache schema changes. Version 2
  (learning-score population p-values cached) needs caches written by version 1
  to be regenerated before plotting. Version 3 (cadence-matched C2C12 responder
  calls) does the same for version-2 caches. Version 5 (caches trimmed to the
  figures: no UMAP, Spearman, width violin, violin train statistics or
  all-cells average peak) does the same for earlier caches. Version 6
  (responders-only response violin) does the same for version-5 caches.
  Version 8 (pooled traces and PCA match chambers by time; UMAP embedding
  back in `clustering.pkl`) does the same for version-7 caches. Version 10
  (weak responders in place of all cells: the correlation-vs-distance Mantel
  tests and the response violins) does the same for version-9 caches.
  Version 11 (C2C12 flash frames interpolated before any analysis) does the
  same for version-10 caches. Version 12 (cache keys renamed with the
  "weak responders" wording: `NN`/`RN` → `WW`/`RW`, `*_nonresponders` →
  `*_weak_responders`; no value changes) does the same for version-11 caches.
- Random draws (the responder pseudo-stimulus null, permutation nulls) are
  seeded per experiment, so an analysis gives the same numbers whether
  experiments run in one process (`load_supplement.py`) or one per process
  (`run_aggregate_results.sh`).
- The NRK acid-feedback controller logs are read from `data/nrk_acid_13APR26/`
  (`stim_logs` in `common/config.py`).
