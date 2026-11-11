#!/usr/bin/env python3
"""Per-stimulus response-violin analysis (no plotting) → analysis_cache/<exp>/response_violins.pkl.

Computes the figure-ready intermediates the response-height violins display,
for each DMSO experiment (signal "dff"), once for the responders and once for
the weak responders. ``per_stim_cell_responses`` also
measures response width, which ``analyze_train_dynamics.py`` uses.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_responders import get_responder_masks
from common.baseline_window import (
    per_cell_response_delta_with_baseline,
    prestim_baseline_values,
    stim_windows,
)
from common.cli import parse_args
from common.config import PEAK_OFFSET, cell_line_label
from common.io_paths import save_analysis_cache
from common.pipeline import prepare_state
from common.stim_helpers import build_signal_matrix, column_minutes, compute_stim_caps
from common.time_axis import frames_to_min, response_window_frames


# =============================================================================
# Per-channel response arrays
# =============================================================================
def width_caps(cfg, col_min, stim_cols, n_cols):
    """Width-search cap column of every stimulus: the smallest stimulus
    spacing after it, in minutes with ``cfg["time_windows"]``, else in
    columns (to the recording end when there is a single stimulus)."""
    if cfg.get("time_windows") and len(stim_cols) >= 2:
        min_isi = float(np.min(np.diff(col_min[stim_cols])))
        return [
            int(np.searchsorted(col_min, col_min[c] + min_isi + 1e-6, side="right")) - 1
            for c in stim_cols
        ]
    if len(stim_cols) >= 2:
        uniform_cap = int(np.min(np.diff(stim_cols)))
    else:
        uniform_cap = max(0, n_cols - 1 - stim_cols[0])
    return compute_stim_caps(stim_cols, n_cols, uniform_cap_cols=uniform_cap)


def per_stim_cell_responses(state, exp_name, ch, cfg, *, metric, signal="lum"):
    """``(n_stims, n_cells)`` per-cell response to every stimulus of one channel.

    Height is the response-window extremum minus the pre-stim baseline; width
    runs from the stimulus to the return to baseline, capped at the smallest
    stimulus spacing so widths compare across pulses with uneven spacing. The
    windows come from ``stim_windows``; with ``cfg["time_windows"]`` the width
    cap is the smallest spacing in minutes, else in columns. A stimulus
    outside the recording leaves an all-NaN row.
    """
    direction = cfg.get("response_direction", "increase")
    window = response_window_frames(state, exp_name, ch, cfg)
    stim_frames = cfg["stim_frames"][ch]
    values, _, frame_cols, frame_to_col = build_signal_matrix(
        state, exp_name, ch, cfg, signal=signal,
    )
    n_cells, n_cols = values.shape

    valid_stim_cols = [frame_to_col[p] for p in stim_frames if p in frame_to_col]
    col_min = column_minutes(state, exp_name, ch, frame_cols)
    if metric == "width" and valid_stim_cols:
        caps = width_caps(cfg, col_min, valid_stim_cols, n_cols)
    else:
        caps = []
    cap_for_col = dict(zip(valid_stim_cols, caps))

    def _c2m(cols):
        return col_min[np.asarray(cols, dtype=int)]

    per_stim = np.full((len(stim_frames), n_cells), np.nan)
    for i, p in enumerate(stim_frames):
        if p not in frame_to_col:
            continue
        col = frame_to_col[p]
        base, win = stim_windows(cfg, col_min, col, window)
        baseline = prestim_baseline_values(values, col, cols=base)
        win_off = (win[0] - col, win[1] - col)
        if metric == "width":
            _, per_stim[i] = per_cell_response_delta_with_baseline(
                values, col, direction, win_off, baseline,
                return_width=True, cap_col=cap_for_col[col],
                frame_to_min_fn=_c2m,
            )
        else:
            per_stim[i] = per_cell_response_delta_with_baseline(
                values, col, direction, win_off, baseline,
            )
    return per_stim


def _per_channel_stim_response_arrays(state, exp_name, ch, cfg, *, signal, mask):
    """Return ``(violin_data_responders, violin_data_weak_responders, base_min,
    n_cells)`` for one (exp, channel).

    ``violin_data_responders`` holds, per stimulus, the NaN-dropped response
    heights of the cells in the responder ``mask`` (``None`` = no responders);
    ``violin_data_weak_responders`` the same for the other cells; ``base_min``
    the stimulus onsets in minutes.
    """
    stim_frames = cfg["stim_frames"][ch]
    per_stim = per_stim_cell_responses(
        state, exp_name, ch, cfg, metric="height", signal=signal,
    )
    n_cells = per_stim.shape[1]
    mask = np.zeros(n_cells, bool) if mask is None else np.asarray(mask, bool)
    if mask.size != n_cells:
        raise RuntimeError(f"{exp_name} / {ch}: responder mask has "
                           f"{mask.size} cells, signal has {n_cells}")
    violin_data_responders = [row[~np.isnan(row)] for row in per_stim[:, mask]]
    violin_data_weak_responders = [row[~np.isnan(row)] for row in per_stim[:, ~mask]]
    base_min = list(frames_to_min(state, exp_name, ch, stim_frames)) if stim_frames else []
    return violin_data_responders, violin_data_weak_responders, base_min, n_cells


# =============================================================================
# Per-experiment assembly
# =============================================================================
def _height_bundle(state, exp_name, cfg, *, signal, responder_masks):
    """Compute the response-height cache bundle for one experiment.

    Returns ``None`` when the experiment's channels have differing stim counts
    (or no stims), matching the source ``continue`` skip.
    """
    signal_label = "ΔF/F₀" if signal == "dff" else "Δ fluorescence"
    direction = cfg.get("response_direction", "increase")
    extremum_label = "max" if direction == "increase" else "min"
    win_min = cfg.get("response_window_minutes")
    if win_min is not None:
        window_str = f"{win_min[0]:g}–{win_min[1]:g} min post-stim"
    else:
        wf = cfg.get("response_window", (PEAK_OFFSET, PEAK_OFFSET + 1))
        window_str = f"stim+{wf[0]}…stim+{wf[1] - 1} frames"
    y_label = f"{signal_label}  ({extremum_label} − baseline)"

    channels = cfg["channels"]
    stim_counts = [len(cfg["stim_frames"][ch]) for ch in channels]
    if not channels or len(set(stim_counts)) != 1 or stim_counts[0] == 0:
        print(
            f"{exp_name}: pooled response violin — channels have differing "
            f"stim counts {stim_counts} or no stims; skipping."
        )
        return None
    n_stims = stim_counts[0]
    pooled_resp = [[] for _ in range(n_stims)]
    pooled_weak_resp = [[] for _ in range(n_stims)]
    ref_base_min = None
    total_cells = 0
    total_responders = 0
    for ch in channels:
        ch_mask = responder_masks.get((exp_name, ch))
        vd_resp, vd_weak_resp, base_min, n_cells = _per_channel_stim_response_arrays(
            state, exp_name, ch, cfg, signal=signal, mask=ch_mask,
        )
        if ref_base_min is None:
            ref_base_min = base_min
        total_cells += n_cells
        if ch_mask is not None:
            total_responders += int(np.asarray(ch_mask, dtype=bool).sum())
        for pooled, vd in ((pooled_resp, vd_resp), (pooled_weak_resp, vd_weak_resp)):
            for i, arr in enumerate(vd):
                if arr.size:
                    pooled[i].append(arr)
    violin_data_responders = [
        np.concatenate(p) if p else np.array([]) for p in pooled_resp
    ]
    violin_data_weak_responders = [
        np.concatenate(p) if p else np.array([]) for p in pooled_weak_resp
    ]
    x_labels = [f"{bm:.1f}" for bm in (ref_base_min or [])]
    n_complete = sum(len(r) + len(n) > 0 for r, n in
                     zip(violin_data_responders, violin_data_weak_responders))
    print(
        f"{exp_name}: pooled response violin (height) — "
        f"{n_complete}/{n_stims} stims have data, {total_cells} cells "
        f"({total_responders} responders) across {len(channels)} channels."
    )

    title_core = (
        f"{extremum_label} over {window_str} − baseline; "
        f"{total_cells} cells, {len(channels)} channels"
    )
    title_core_responders = (
        f"{extremum_label} over {window_str} − baseline; responders-only, "
        f"{total_responders} of {total_cells} cells, {len(channels)} channels"
    )
    title_core_weak_responders = (
        f"{extremum_label} over {window_str} − baseline; weak responders, "
        f"{total_cells - total_responders} of {total_cells} cells, "
        f"{len(channels)} channels"
    )

    return {
        "x_labels": x_labels,
        "n_total_cells": int(total_cells),
        "n_channels": int(len(channels)),
        "n_total_responders": int(total_responders),
        "y_label": y_label,
        "title_core": title_core,
        "violin_data_responders": violin_data_responders,
        "title_core_responders": title_core_responders,
        "violin_data_weak_responders": violin_data_weak_responders,
        "title_core_weak_responders": title_core_weak_responders,
    }


def analyze(experiments, state, *, signal="dff"):
    """Compute + cache one ``response_violins`` bundle per experiment."""
    responder_masks = get_responder_masks(experiments, state)
    for exp_name, cfg in experiments.items():
        data = _height_bundle(
            state, exp_name, cfg, signal=signal,
            responder_masks=responder_masks,
        )
        if data is None:
            print(f"  {exp_name}: no response-violin data — skipping cache")
            continue
        meta = {"exp_name": exp_name, "cell_line": cell_line_label(exp_name)}
        save_analysis_cache(data, exp_name, "response_violins", meta=meta)
        print(f"  cached response_violins.pkl for {exp_name}")


def main():
    experiments, recompute_bg = parse_args()
    state = prepare_state(experiments, recompute_bg=recompute_bg)
    analyze(experiments, state)


if __name__ == "__main__":
    main()
