#!/usr/bin/env python3
"""Correlation-vs-distance analysis (no plotting) →
analysis_cache/<exp>/correlation_distance.pkl.

Pairwise Pearson correlation vs spatial distance over the dF/F0-normalized time series:
the full recording, or, for experiments that set ``corr_train_windows``, each
stimulus train separately with the per-train r averaged over trains (the rests
are left out). Per experiment, per channel this caches the figure-ready
triangle VECTORS (not the NxN matrices):

  * ``pw_dist``            — upper-triangle pairwise distance (μm via
                             ``PIXELS_PER_UM``)
  * ``pw_corr``            — upper-triangle Pearson r vector (full series or
                             train-averaged)
  * ``pair_classes``       — {"RR","WW","RW"} 1-D bool masks aligned to the same
                             triu order (None when no responder threshold)
  * ``n_responders``       — responders among the channel's ``n_cells``
  * ``mantel``             — {"RR": result|None, "WW": result|None} Mantel
                             permutation tests (n_perm=999, rng_seed=42) over
                             the responders' and the weak responders' pairs;
                             None below 4 cells (or no responder threshold)

Plus the pooled-across-channels replicate-level Mantel p-values per subset,
and the precomputed ``inferential_caveat`` strings. The descriptive least-squares fit
line is NOT computed here — it is a deterministic render-side concern recomputed
from the cached vectors in ``plots/correlation_distance.py``.

Experiments that set ``sliding_corr_window_minutes`` also get ``sliding``, the
per-channel sliding-window correlation (``_sliding_corr``).
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_responders import get_responder_masks
from common.cli import parse_args
from common.config import LEARNING_STIMS_PER_TRAIN, PIXELS_PER_UM, cell_line_label
from common.io_paths import save_analysis_cache
from common.pipeline import prepare_state
from common.stats import inferential_caveat, mantel_test, one_sample_t_dz
from common.stim_helpers import (
    build_signal_matrix,
    column_minutes,
    compute_f0_baseline,
    stim_spans_min,
    train_column_windows,
)
from common.time_axis import sliding_windows

sys.path.insert(0, "SCRIPTS/core_pipeline")
from io_utils import lum_dict_to_df   


MIN_FRAMES_FOR_CORR = 5
WINDOW_LABEL = "full ΔF/F₀ time series"

# Sliding-window correlation (experiments that set
# ``sliding_corr_window_minutes``)
SLIDING_STEP_DIV = 6            # the window slides by its width / this
SLIDING_MAX_DRAWN_PAIRS = 500   # pair lines cached per subset for drawing
SLIDING_RNG_SEED = 42           # seeds the draw of those pairs, per channel


def window_label(cfg):
    """Axis/caption label for what the correlation runs over."""
    if not cfg.get("corr_train_windows"):
        return WINDOW_LABEL
    n_trains = len(cfg["stim_minutes"]) // LEARNING_STIMS_PER_TRAIN
    return f"each train, mean of {n_trains}"


def mean_cell_positions(traj, n_frames):
    """Return ``{cell_id_str: (mean_x, mean_y)}`` averaged over valid frames."""
    positions = {}
    for cid, coords in traj.items():
        xs, ys = [], []
        for i in range(n_frames):
            x = coords.get(f"x{i}")
            y = coords.get(f"y{i}")
            if x is None or y is None:
                continue
            try:
                xs.append(float(x))
                ys.append(float(y))
            except (TypeError, ValueError):
                continue
        if xs:
            positions[cid] = (float(np.mean(xs)), float(np.mean(ys)))
    return positions


def _classify_pair_classes(responder_mask):
    """Return a dict of pair-class → 1-D boolean mask aligned to triu_indices(k=1).

    For ``n`` cells, the upper-triangle iu has ``n*(n-1)/2`` entries. Each
    pair (i, j) is classified as RR (both True), WW (both False), or RW (mix).
    """
    n = len(responder_mask)
    if n < 2:
        return {"RR": np.array([], dtype=bool), "WW": np.array([], dtype=bool), "RW": np.array([], dtype=bool)}
    iu = np.triu_indices(n, k=1)
    a = responder_mask[iu[0]]
    b = responder_mask[iu[1]]
    return {
        "RR": a & b,
        "WW": (~a) & (~b),
        "RW": a ^ b,
    }


def _combined_mantel_pvalue(per_channel_pairs, key):
    """Replicate-level Mantel result for one subset (``key`` = "RR" or "WW").

    Combines each channel's cell-level Mantel r for ``key`` via a one-sample
    t-test of the per-channel r against 0 — the biological-replicate test that
    underlies the pooled fit line (the ordinary regression p over the pooled
    pairs is invalid; the pairs are not independent). Returns
    ``{"p_value", "mean_r", "n"}`` (``p_value`` is NaN when only one channel was
    testable) or ``None`` when no channel had enough cells.
    """
    r_per_channel = []
    for entry in per_channel_pairs:
        res = entry.get("mantel", {}).get(key)
        if res and not res.get("insufficient"):
            r_per_channel.append(res["r_obs"])
    if not r_per_channel:
        return None
    if len(r_per_channel) < 2:
        return {"p_value": np.nan, "mean_r": float(r_per_channel[0]), "n": 1}
    combined = one_sample_t_dz(r_per_channel)
    return {
        "p_value": combined["p_value"],
        "mean_r": combined["mean"],
        "n": combined["n"],
    }


def _channel_context(state, exp_name, ch, cfg, responder_masks):
    """Build the per-channel triangle vectors + NxN matrices needed for Mantel.

    Returns ``None`` when there are fewer than 2 positioned cells (the panel is
    "insufficient data" in the source). dF/F0 math + position alignment are
    verbatim from the original ``correlation_distance.py``.
    """
    df = lum_dict_to_df(state["corrected_lum"][exp_name][ch]).set_index("CellID")
    frame_cols = sorted(
        [c for c in df.columns if str(c).startswith("f")],
        key=lambda c: int(str(c).lstrip("f")),
    )
    mat = df[frame_cols].values
    # Normalize each cell to its own pre-stim baseline so the correlation is computed on dF/F0 (consistent with the rest of the pipeline)
    F0, _, _ = compute_f0_baseline(state, exp_name, ch, cfg)
    F0_safe = np.where(F0 == 0, np.nan, F0)
    mat = (mat - F0) / F0_safe
    cell_ids_int = list(df.index)

    positions = mean_cell_positions(
        state["traj_by_channel"][exp_name][ch],
        state["frame_counts"][exp_name][ch],
    )
    keep_rows, pos_xy = [], []
    for r, cid_int in enumerate(cell_ids_int):
        for key in (str(cid_int), cid_int):
            if key in positions:
                keep_rows.append(r)
                pos_xy.append(positions[key])
                break
    pos_xy = np.array(pos_xy, dtype=float)

    if len(pos_xy) < 2:
        return None

    mat_k = mat[keep_rows]
    dist_mat = squareform(pdist(pos_xy, metric="euclidean"))
    dist_sq = dist_mat / PIXELS_PER_UM
    iu = np.triu_indices(len(pos_xy), k=1)
    pw_dist = dist_sq[iu]

    train_cols = (train_column_windows(state, exp_name, ch, cfg, frame_cols)
                  if cfg.get("corr_train_windows") else None)

    pair_classes = None
    row_mask = None
    # ``responder_masks`` rows follow the corrected-lum CellID order, i.e. the same order as ``cell_ids_int``
    full_mask = responder_masks.get((exp_name, ch))
    if full_mask is not None:
        row_mask = np.array(
            [bool(full_mask[r]) for r in keep_rows],
            dtype=bool,
        )
        pair_classes = _classify_pair_classes(row_mask)

    return {
        "mat_k": mat_k,
        "pw_dist": pw_dist,
        "dist_sq": dist_sq,
        "iu": iu,
        "n_cells": len(keep_rows),
        "pair_classes": pair_classes,
        "row_mask": row_mask,
        "train_cols": train_cols,
    }


def _channel_correlations_and_mantel(ctx):
    """Pearson triangle vector and the Mantel result dict.

    The correlation runs over the full series, or with ``ctx["train_cols"]``
    over each train separately, averaged over trains. Returns
    ``(pw_corr, mantel)`` or ``None`` when the channel (or any train) has too
    few frames (the source draws an "insufficient samples" placeholder). The
    Mantel seeds match the source (n_perm=999, rng_seed=42 via the mantel_test
    default).
    """
    mat_k = ctx["mat_k"]
    segments = ctx["train_cols"] or [np.arange(mat_k.shape[1])]
    if min(len(s) for s in segments) < MIN_FRAMES_FOR_CORR:
        return None

    cmat = np.mean(
        [pd.DataFrame(mat_k[:, s]).T.corr(method="pearson").values
         for s in segments],
        axis=0,
    )

    # One test over the responders' pairs, one over the weak responders';
    # permuting cell labels makes the *cell* (not the pair) the unit of
    # exchangeability
    dist_sq = ctx["dist_sq"]
    row_mask = ctx["row_mask"]
    mantel = {"RR": None, "WW": None}
    if row_mask is not None:
        for key, cells in (("RR", row_mask), ("WW", ~row_mask)):
            if int(cells.sum()) < 4:
                continue
            idx = np.where(cells)[0]
            mantel[key] = mantel_test(
                dist_sq[np.ix_(idx, idx)], cmat[np.ix_(idx, idx)], n_perm=999,
            )

    return cmat[ctx["iu"]], mantel


def _sliding_corr(state, exp_name, ch, cfg, responder_mask):
    """Pairwise Pearson r of the dF/F0 traces in a sliding time window.

    The window is ``cfg["sliding_corr_window_minutes"]`` wide and steps by a
    ``SLIDING_STEP_DIV``-th of that; windows with fewer than
    ``MIN_FRAMES_FOR_CORR`` frames get NaN. For each pair set (``all``,
    ``RR``, ``WW``): the mean and s.e.m. of r over its pairs, and the r of up
    to ``SLIDING_MAX_DRAWN_PAIRS`` randomly drawn pairs for drawing.
    """
    # Rows follow the corrected-lum CellID order of the responder masks
    mat, _, frame_cols, _ = build_signal_matrix(state, exp_name, ch, cfg,
                                                signal="dff")
    col_min = column_minutes(state, exp_name, ch, frame_cols)
    window_min = float(cfg["sliding_corr_window_minutes"])
    step_min = window_min / SLIDING_STEP_DIV
    centers, cols = sliding_windows(col_min, window_min, step_min)

    iu = np.triu_indices(mat.shape[0], k=1)
    if responder_mask is None:
        responder_mask = np.zeros(mat.shape[0], dtype=bool)
    a, b = responder_mask[iu[0]], responder_mask[iu[1]]
    cells = {"all": mat.shape[0], "RR": int(responder_mask.sum()),
             "WW": int((~responder_mask).sum())}
    pair_idx = {"all": np.arange(iu[0].size), "RR": np.flatnonzero(a & b),
                "WW": np.flatnonzero(~a & ~b)}
    rng = np.random.default_rng(SLIDING_RNG_SEED)
    drawn = {
        key: (idx if idx.size <= SLIDING_MAX_DRAWN_PAIRS else
              np.sort(rng.choice(idx, SLIDING_MAX_DRAWN_PAIRS, replace=False)))
        for key, idx in pair_idx.items()
    }

    n_win = centers.size
    subsets = {
        key: {"n_cells": cells[key], "n_pairs": int(idx.size),
              "mean": np.full(n_win, np.nan), "sem": np.full(n_win, np.nan),
              "lines": np.full((drawn[key].size, n_win), np.nan, dtype=np.float32)}
        for key, idx in pair_idx.items()
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, f in enumerate(cols):
            if f.size < MIN_FRAMES_FOR_CORR:
                continue
            r = np.corrcoef(mat[:, f])[iu]
            for key, idx in pair_idx.items():
                sub = subsets[key]
                sub["lines"][:, k] = r[drawn[key]]
                v = r[idx]
                v = v[np.isfinite(v)]
                if v.size:
                    sub["mean"][k] = v.mean()
                if v.size > 1:
                    sub["sem"][k] = v.std(ddof=1) / np.sqrt(v.size)

    spans, stim_label = stim_spans_min(state, exp_name, ch, cfg)
    n_frames = np.array([f.size for f in cols])
    print(f"  {exp_name} / {ch}: sliding correlation, {window_min:g}-min window, "
          f"{step_min:.3g}-min step, {n_win} windows of "
          f"{n_frames.min()}-{n_frames.max()} frames; time-averaged mean r "
          + ", ".join(f"{key} {np.nanmean(sub['mean']):.3f} ({sub['n_pairs']} pairs)"
                      for key, sub in subsets.items()))
    return {
        "centers": centers,
        "frames_per_window": n_frames,
        "xlim": (float(col_min[0]), float(col_min[-1])),
        "subsets": subsets,
        "spans": spans,
        "stim_label": stim_label,
        "window_min": window_min,
        "step_min": step_min,
    }


def analyze(experiments, state):
    """Cache the triangle vectors + pair classes + Mantel dicts per experiment.

    Per channel writes the figure-ready vectors; per experiment writes the
    pooled-across-channels replicate-level Mantel p-values and the precomputed
    inferential-caveat strings.
    """
    responder_masks = get_responder_masks(experiments, state)

    for exp_name, cfg in experiments.items():
        channels = cfg["channels"]
        cell_line = cell_line_label(exp_name)

        # Per-channel entries, in channel order
        per_channel = []
        per_channel_pairs = []  # only the channels that produced real data
        for ch in channels:
            ctx = _channel_context(state, exp_name, ch, cfg, responder_masks)
            if ctx is None:
                per_channel.append({"ch": ch, "status": "insufficient_data"})
                continue
            corr_mantel = _channel_correlations_and_mantel(ctx)
            if corr_mantel is None:
                per_channel.append({"ch": ch, "status": "insufficient_samples"})
                continue
            pw_corr, mantel = corr_mantel

            # NRK encodes the chamber as a trailing letter ("channel 1 A");
            # C2C12/PC3 channels end in a digit
            chamber = ch.split()[-1]
            is_chamber = bool(chamber.isalpha())

            entry = {
                "ch": ch,
                "status": "ok",
                "n_cells": ctx["n_cells"],
                "n_responders": (None if ctx["row_mask"] is None
                                 else int(ctx["row_mask"].sum())),
                "pw_dist": np.asarray(ctx["pw_dist"], dtype=float),
                "pw_corr": np.asarray(pw_corr, dtype=float),
                "pair_classes": ctx["pair_classes"],
                "mantel": mantel,
                "chamber": chamber,
                "is_chamber": is_chamber,
            }
            per_channel.append(entry)
            per_channel_pairs.append(entry)

        # Pooled-across-channels replicate-level p-values
        combined = {
            "p_rr": _combined_mantel_pvalue(per_channel_pairs, "RR"),
            "p_ww": _combined_mantel_pvalue(per_channel_pairs, "WW"),
        }

        n_channels = len(channels)
        caveat_per_channel = inferential_caveat(
            exp_name, n_channels, unit="cell pair",
            extra="Significance: Mantel permutation test (per channel); "
                  "slope/r are descriptive.",
        )
        # The combined figure passes n_channels = len(per_channel_pairs) in the source (the count of channels that produced data)
        n_combined = len(per_channel_pairs)
        caveat_combined = inferential_caveat(
            exp_name, n_combined, unit="cell pair",
            extra="Pooled line is descriptive; significance = per-channel "
                  "Mantel test combined across replicates by a one-sample "
                  "t-test of the per-channel Mantel r against 0.",
        )

        data = {
            "per_channel": per_channel,
            "combined": combined,
            "window_label": window_label(cfg),
        }
        if cfg.get("sliding_corr_window_minutes"):
            data["sliding"] = {
                ch: _sliding_corr(state, exp_name, ch, cfg,
                                  responder_masks.get((exp_name, ch)))
                for ch in channels
            }
        meta = {
            "cell_line": cell_line,
            "exp_name": exp_name,
            "window_label": window_label(cfg),
            "n_channels": int(n_channels),
            "n_channels_with_data": int(n_combined),
            "caveat_per_channel": caveat_per_channel,
            "caveat_combined": caveat_combined,
        }
        save_analysis_cache(data, exp_name, "correlation_distance", meta=meta)
        print(
            f"  cached correlation_distance.pkl for {exp_name} "
            f"({n_combined}/{n_channels} channels with data)"
        )


def main():
    experiments, recompute_bg = parse_args()
    state = prepare_state(experiments, recompute_bg=recompute_bg)
    analyze(experiments, state)


if __name__ == "__main__":
    main()
