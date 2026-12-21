# Supplementary data — per-chamber single-cell fluorescence

Processed single-cell time series, Cellpose segmentation masks, and the
metadata needed to reproduce the secondary analyses in the accompanying
manuscript, for each of the 8 CellASIC chambers featured in the paper.

Manuscript: Erickson, Hazel, Martinez, *et al.* "A platform for automated
training of mammalian cell physiology," bioRxiv (2026),
<https://doi.org/10.64898/2026.08.13.744473>.

This bundle ships inside the analysis repository, at `supplement/`, so it
arrives with the code that produced it — no separate download, and the version
of the data always matches the version of the analysis scripts beside it.

The raw microscope frames (~60 GB) are archived separately in the BioImage
Archive, accession S-BIAD4517, <https://doi.org/10.6019/S-BIAD4517>, together
with a copy of the tables and masks in this bundle. The archived data is
released under CC0. **Everything in the manuscript downstream of segmentation
can be reproduced from this bundle without the raw frames** — see
[Reproducing the analyses](#reproducing-the-analyses).

---

## Chambers

| Directory | Cell line | Stimulus | Cells tracked | Cells analyzed | Frames analyzed |
|---|---|---|---|---|---|
| `C2C12_A` | C2C12 | DMSO pulse (2 min) x15 | 417 | 185 | 553 |
| `C2C12_B` | C2C12 | DMSO pulse (2 min) x15 | 364 | 276 | 553 |
| `C2C12_C` | C2C12 | DMSO pulse (2 min) x15 | 245 | 232 | 553 |
| `PC3` | PC-3 | DMSO pulse (2 min) x15 | 338 | 338 | 1952 |
| `NRK_A` | NRK | Acid pulse (30 s), closed loop | 64 | 64 | 94 |
| `NRK_B` | NRK | Acid pulse (30 s), closed loop | 76 | 76 | 94 |
| `NRK_C` | NRK | Acid pulse (30 s), closed loop | 59 | 59 | 93 |
| `NRK_D` | NRK | Acid pulse (30 s), closed loop | 42 | 42 | 93 |

C2C12 and PC-3 report a calcium indicator; NRK reports a genetically encoded
pH/voltage reporter. NRK chambers are analyzed over the first 30 min only, so
`n_frames_analyzed` is shorter than the full recording (`n_frames_total`).

**Tracked vs analyzed.** *Cells tracked* is every cell segmentation + tracking
produced, and is the row count of `*_fluorescence_raw.csv`; *cells analyzed* is
the row count of `*_fluorescence_bgcorrected.csv` and `*_dff.csv`. The two
differ only for C2C12, where a manually drawn selection mask
(`*_mask_analyzed_cells.npz`) restricts the analysis to the usable field of
view, excluding the chamber periphery, out-of-focus regions, and debris: a cell
is kept iff its frame-0 centroid lies on a non-zero pixel of that mask. No
other chamber applies a cell filter, so their two counts are equal. See
production step 4 below.

## Files per chamber

Every file is prefixed with the chamber name (e.g. `C2C12_A_dff.csv`).

| File | Contents |
|---|---|
| `*_fluorescence_raw.csv` | **Raw** per-cell mean ROI intensity. All segmented+tracked cells x all frames. No background correction, no normalization. |
| `*_fluorescence_bgcorrected.csv` | Background-subtracted fluorescence. Analyzed cells x analyzed frames. **This is the table the published analyses consume.** |
| `*_dff.csv` | Normalized (F − F₀)/F₀ of the table above. |
| `*_cell_positions.csv` | Tidy `cell_id, frame, x, y` tracks (pixels) for the analyzed cells. Needed for the correlation-vs-distance / Mantel analysis. |
| `*_background.csv` | Per-frame fitted-background scalars (`bg_sampled_mean`, `bg_fit_min`). |
| `*_time_axis.csv` | Per-frame `minutes` since perfusion start, stimulus-onset flag, and whether the frame is inside the analysis window. |
| `*_mask.npz`, `*_mask.png` | Frame-0 Cellpose label mask (`uint16`; label *L* = cell *L*, 0 = background). NPZ key `masks`; the PNG is a lossless 16-bit copy. **These look black in an image viewer — see [Viewing the masks](#viewing-the-masks).** |
| `*_mask_preview.png` | Color rendering of the mask, one color per cell. For eyeballing the segmentation only — never use it as analysis input. |
| `*_mask_analyzed_cells.npz/.png`, `*_mask_analyzed_cells_preview.png` | *C2C12 only* — the circle+area selection mask defining which segmented cells entered the analysis. |
| `*_hardware_feedback_log.json` | *NRK only* — closed-loop controller record: per-frame mean luminosity, active setpoint, and the delivered decision. |
| `*_metadata.json` | Stimulus frames/minutes, F₀ window, response window and direction, dead frames, analyzed cell IDs, mask provenance, and the frame→minutes interpolation knots. |

### Table layout

`*_fluorescence_*.csv` and `*_dff.csv` are wide matrices: one row per cell, a
leading `cell_id` column, then one column per frame named `f0, f1, …`. Empty
cells are missing values (`NaN`). Column `fN` corresponds to row `frame == N`
in `*_time_axis.csv`.

```python
import pandas as pd
dff = pd.read_csv("C2C12_A/C2C12_A_dff.csv", index_col="cell_id")
t   = pd.read_csv("C2C12_A/C2C12_A_time_axis.csv")
minutes = t.loc[t.in_analysis_window, "minutes"].values   # x-axis for dff
```

> **Exact reload:** the tables are written with Python's shortest round-trip
> float repr. pandas' default CSV reader is fast but not correctly rounded and
> loses ~1 unit in the last place. Pass `float_precision="round_trip"` to
> `pd.read_csv` to recover the exact `float64` values. This matters only for
> bit-exact reproduction, not for any scientific conclusion.

### Viewing the masks

`*_mask.png` / `*_mask.npz` are **label images, not pictures**: each pixel holds
the integer ID of the cell covering it, and 0 is background. The IDs run 1…N
with N ≈ 40–550 per chamber, stored in a 16-bit container, so the brightest
cell sits below 1 % of full scale and the file appears uniformly black in any
viewer that does not auto-scale. The pixel data is intact — only the display is
misleading.

To see the cells, either open `*_mask_preview.png` (already colorized), or
auto-scale the label image:

- **ImageJ / Fiji** — open `*_mask.png`, then Image ▸ Adjust ▸
  Brightness/Contrast ▸ Auto (Image ▸ Lookup Tables ▸ Glasbey gives one color
  per cell).
- **Python**

  ```python
  import numpy as np, matplotlib.pyplot as plt
  masks = np.load("C2C12_A/C2C12_A_mask.npz")["masks"]     # uint16 labels
  plt.imshow(np.ma.masked_equal(masks, 0), cmap="nipy_spectral", interpolation="nearest")
  ```

Use the NPZ (or the 16-bit PNG) for anything quantitative — the preview is
lossy by construction, since it maps many cell IDs onto a repeating palette.

## How the columns were produced

1. **Segmentation** — Cellpose label masks per frame.
2. **Tracking** — cells linked across frames; per-cell mean ROI intensity →
   `*_fluorescence_raw.csv`.
3. **Background correction** — for every frame, a 2-D polynomial is fitted to
   cell-free background sample points and evaluated at each cell's (x, y), then
   subtracted → `*_fluorescence_bgcorrected.csv`.
4. **Cell selection** *(C2C12 only)* — cells whose frame-0 centroid falls
   outside `*_mask_analyzed_cells` are dropped (417→185, 364→276, 245→232 for
   chambers A/B/C). This is the only reason the raw and corrected tables differ
   in cell count; PC-3 and NRK apply no cell filter.
5. **Dead-frame repair** *(C2C12, PC-3)* — frames that are bad over the whole
   field are masked in every cell and filled by linear interpolation between
   the cell's nearest good frames; they are listed in
   `metadata.json → dead_frames`. For PC-3 they are 24 dropped or flashed
   camera frames listed by hand. For C2C12 they are one-frame flashes
   (background and cells brighten together) found automatically in each
   chamber: frames whose `bg_sampled_mean` sits more than 6 robust s.d. from
   its 21-frame rolling median (4, 6 and 5 frames in chambers A, B and C).
   `bg_sampled_mean` in `*_background.csv` keeps the measured value on those
   frames; `bg_fit_min` is interpolated across them. `*_fluorescence_raw.csv`
   is untouched.
6. **Time clipping** *(NRK)* — analysis restricted to the first 30 min.
7. **Normalization** — F₀ is each cell's mean background-corrected
   fluorescence over the frames before the first stimulus
   (`metadata.json → f0_baseline_frames`); `dF/F0 = (F − F₀)/F₀` → `*_dff.csv`.

Step 3 is the reason this bundle ships corrected values rather than only raw
ones: reproducing it requires the raw frames, which are too large to host in
this repository (see <https://doi.org/10.6019/S-BIAD4517>).

## Reproducing the analyses

`load_supplement.py` rebuilds the analysis pipeline's internal state from these
tables, so the repository's analysis scripts run unchanged without the raw
frames. The loader imports the analysis code from `SCRIPTS/preprint_analysis/`,
so it needs the repository checkout and is run from the repository root; the
copy in this directory is for reference and cannot run on its own.
`supplement/` is the default location, so from the repository root, after
installing the environment (see the top-level `README.md`):

```bash
python SCRIPTS/preprint_analysis/load_supplement.py \
    --analyses responders dff average_peak correlation_distance \
               clustering response_violins train_dynamics \
               nrk_hardware_log

./run_aggregate_plots.sh        # render the figures
```

Pass `--root <path>` only if you moved the bundle elsewhere. Analyses write
their caches to `results/analysis_cache/`; add `--analysis-cache-dir <path>` to
write them somewhere else instead (useful for a side-by-side comparison against
a run made from the raw frames).

This reproduces the responder classification, dF/F0 traces, per-stimulus peak
analysis, PCA/UMAP embeddings, correlation-vs-distance and Mantel tests,
response violins, the cadence-matched train dynamics (including the within-train
curves), and the NRK hardware-feedback log figure. Each experiment's random
draws are seeded per experiment, so running all experiments in one call (as
above) gives the same numbers as running them one at a time.

The C2C12 tables hold every acquired frame. C2C12 frames came at mixed
~21 s / ~42 s intervals until minute ~89 and every ~21 s afterwards, so the
loader drops frames after minute ~89 to copy the frame pattern around the
matching train-1 pulse before any analysis runs (145–146 of 553 frames per
chamber); see `common/cadence.py`. Pass `thin_cadence=False` to `load_state`
for the full recording.

**Not reproducible from this bundle:** segmentation, tracking and background
correction, which require the raw frames from the BioImage Archive.

## Notes

- Cell IDs are per chamber and are **not** comparable across chambers. A cell's
  ID matches its label in that chamber's frame-0 mask only where the two were
  produced together; use `*_cell_positions.csv` (frame 0) to locate a cell on
  the mask.
- `*_fluorescence_raw.csv` contains *all* segmented+tracked cells, at full
  recording length. The corrected and dF/F0 tables contain only the analyzed
  subset over the analyzed window — see `n_cells_raw` vs `n_cells_analyzed` and
  `analyzed_cell_ids` in `metadata.json`.
- Positions are in pixels; the imaging calibration is 0.555 μm/pixel.
- **NRK stimuli and the responder null.** An NRK stimulus frame
  (`metadata.json → stim_frames`) is the frame whose image made the controller
  decide to add acidic medium; repeat decisions within 10 frames are merged
  into one. Within the 30 min analysis window chamber A received 4 acid pulses
  and chambers B, C and D received 2 each. A cell's responder statistic is its
  mean response over all of a chamber's stimuli, and the null is the same mean
  over as many randomly placed pseudo-stimuli, so for NRK it is a mean of 4
  (chamber A) or 2 (B, C, D) pseudo-stimuli, against 15 for C2C12 and PC-3.
- **Train-dynamics tests use chambers as replicates, not cells.** Each
  measure (height, width, their net trend scores, returns to baseline,
  anticipation) is first averaged over a chamber's cells, and the tests run on
  those per-chamber means: a two-sided one-sample t-test across the three
  C2C12 chambers of the last − first train difference, and, for the net trend
  scores and anticipation, of each train's mean against 0. Each figure
  panel's p-values are Holm-adjusted across the tests it draws; a panel with
  a single test is uncorrected. PC-3 is a single chamber, so its train
  dynamics carry no p-values. Version 1 of this bundle described per-cell
  learning scores (habituation, sensitization, anticipation) tested against a
  cell-level permutation null; that analysis has been removed.
- `CHECKSUMS.sha256` covers every file in the bundle:
  `sha256sum -c CHECKSUMS.sha256`.
