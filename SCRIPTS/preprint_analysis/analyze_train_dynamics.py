#!/usr/bin/env python3
"""Cadence-matched train dynamics (no plotting) → analysis_cache/<exp>/train_dynamics.pkl.

Each pulse of trains 2+ is measured at train 1's frame pattern
(``common/cadence.py``), so the response window, pre-stim baseline and width
cap cover the same minutes in every train. The responses are then summarised
with the wells (channels) as the replicates, once for all cells and once for
responders only:

  * train means, per measure: each well's mean ± SEM over its cells per train,
    and a one-sample t-test of the per-well last − first train difference.
    The measures are height, width, and the net trend score of each (new
    running maxima − new running minima within a train), whose per-well
    train means are also tested against 0 (no trend);
  * per-pulse height: each well's mean ± SEM over its cells, and the mean ±
    SEM across wells;
  * within-train curves: each well's mean height per pulse divided by its
    train's pulse 1, averaged across wells, and a curve-shape index (mean log
    ratio over pulses 2..K, 0 for a flat curve) tested against 0 across wells.

Runs on DMSO experiments whose channels share one pulse count that divides into
at least two whole trains. Train 1 keeps all its frames, so its per-cell train
means must equal ``analyze_response_violins.per_train_cell_means``; the
analysis stops if they don't.
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_responders import get_responder_masks
from analyze_response_violins import per_train_cell_means
from common.cadence import cadence_matched_responses
from common.cli import parse_args
from common.config import LEARNING_STIMS_PER_TRAIN, cell_line_label
from common.io_paths import save_analysis_cache
from common.pipeline import prepare_state
from common.stats import one_sample_t_dz, sem
from common.stim_helpers import build_signal_matrix, score_running_extremum
from common.time_axis import frames_to_min, response_window_frames

CELL_SETS = ("all", "responders")
METRICS = ("height", "width")
# Net trend score (new maxima − new minima per train) → the metric it counts
NET_SOURCE = {"net_height": "height", "net_width": "width"}
MEASURES = METRICS + tuple(NET_SOURCE)
CHANCE_NET = 0.0   # no trend: new maxima and new minima equally likely


# =============================================================================
# Per-well measurement
# =============================================================================
def _eligible(cfg):
    """DMSO experiment whose channels share a pulse count of >= 2 whole trains."""
    if cfg.get("response_direction") != "increase":
        return False
    counts = {len(cfg["stim_frames"][ch]) for ch in cfg["channels"]}
    if len(counts) != 1:
        return False
    n_stims = counts.pop()
    k = LEARNING_STIMS_PER_TRAIN
    return n_stims > 0 and n_stims % k == 0 and n_stims // k >= 2


def _measure_well(state, exp_name, ch, cfg):
    """Cadence-matched per-pulse height/width for every cell of one well.

    Returns ``(per_stim, spans)`` from ``cadence_matched_responses``, after
    checking that train 1 reproduces the pipeline's per-cell train means.
    """
    values, _, _, frame_to_col = build_signal_matrix(
        state, exp_name, ch, cfg, signal="dff",
    )
    mins = np.asarray(
        frames_to_min(state, exp_name, ch, np.arange(values.shape[1])), float,
    )
    stim_cols = [frame_to_col[p] for p in cfg["stim_frames"][ch]]
    # Same uniform width cap as analyze_response_violins
    cap_cols = int(np.min(np.diff(stim_cols)))
    per_stim, spans = cadence_matched_responses(
        values, mins, stim_cols, response_window_frames(state, exp_name, ch, cfg),
        cap_cols, direction=cfg.get("response_direction", "increase"),
    )
    for metric in METRICS:
        pipeline, _ = per_train_cell_means(
            state, exp_name, ch, cfg, metric=metric, signal="dff",
        )
        if not np.allclose(pipeline[:, 0], cell_train_values(metric, per_stim)[:, 0],
                           equal_nan=True):
            raise RuntimeError(
                f"{exp_name} / {ch} ({metric}): cadence-matched train 1 differs "
                "from the pipeline's measurement"
            )
    return per_stim, spans


# =============================================================================
# Summaries, wells as replicates
# =============================================================================
def cell_train_values(key, per_stim):
    """``(n_cells, n_trains)`` per-cell value of measure ``key``.

    Height and width are the mean over the train's pulses; a net trend score
    is the train's count of new running maxima minus new running minima.
    """
    k = LEARNING_STIMS_PER_TRAIN
    if key in METRICS:
        n_stims, n_cells = per_stim[key].shape
        return np.nanmean(per_stim[key].reshape(n_stims // k, k, n_cells), axis=1).T
    src = per_stim[NET_SOURCE[key]]
    n_max = score_running_extremum(src, mode="max")[1]
    n_min = score_running_extremum(src, mode="min")[1]
    return (n_max - n_min).T.astype(float)


def _train_summary(key, per_well):
    """Per-well train means ± SEM over cells and the replicate-level tests."""
    vals = [cell_train_values(key, ps) for ps in per_well]
    means = np.vstack([np.nanmean(a, axis=0) for a in vals])   # (n_wells, n_trains)
    sems = np.vstack([[sem(a[:, t]) for t in range(a.shape[1])] for a in vals])
    diffs = means[:, -1] - means[:, 0]
    is_net = key in NET_SOURCE
    # Net trend scores: each train's per-well means against the no-trend level
    p_chance = (np.array([one_sample_t_dz(means[:, t] - CHANCE_NET)["p_value"]
                          for t in range(means.shape[1])]) if is_net else None)
    return {
        "means": means, "sems": sems, "diffs": diffs,
        "p_diff": one_sample_t_dz(diffs)["p_value"],
        "chance": CHANCE_NET if is_net else None, "p_chance": p_chance,
    }


def _pulse_summary(per_well):
    """Per-pulse height: per-well mean ± SEM over cells, then mean ± SEM across wells."""
    heights = [ps["height"] for ps in per_well]   # each (n_stims, n_cells)
    well_means = np.vstack([np.nanmean(h, axis=1) for h in heights])   # (n_wells, n_pulses)
    well_sems = np.vstack([[sem(row) for row in h] for h in heights])
    n_wells = well_means.shape[0]
    return {
        "well_means": well_means, "well_sems": well_sems,
        "mean": well_means.mean(axis=0),
        "sem": well_means.std(axis=0, ddof=1) / np.sqrt(n_wells),
    }


def _within_train_summary(well_means, n_trains):
    """Height / pulse 1 of the train per well, and the curve-shape test per train."""
    k = LEARNING_STIMS_PER_TRAIN
    ratio = well_means.reshape(-1, n_trains, k)
    ratio = ratio / ratio[:, :, :1]                     # (n_wells, n_trains, K)
    # Curve shape per well and train: mean log ratio over pulses 2..K, 0 for a flat curve
    shape = np.log(ratio[:, :, 1:]).mean(axis=2)        # (n_wells, n_trains)
    n_wells = ratio.shape[0]
    return {
        "ratio_mean": ratio.mean(axis=0),
        "ratio_sem": ratio.std(axis=0, ddof=1) / np.sqrt(n_wells),
        "shape_index": shape,
        "shape_mean": shape.mean(axis=0),
        "shape_p": np.array([one_sample_t_dz(shape[:, t])["p_value"]
                             for t in range(n_trains)]),
    }


def _cell_set_bundle(per_stim_all, masks, n_trains, cells):
    """All summaries for one cell set (``"all"`` or ``"responders"``)."""
    per_well = []
    for per_stim, mask in zip(per_stim_all, masks):
        cols = slice(None) if cells == "all" else np.flatnonzero(mask)
        per_well.append({m: per_stim[m][:, cols] for m in METRICS})
    pulses = _pulse_summary(per_well)
    return {
        "n_cells": [int(ps["height"].shape[1]) for ps in per_well],
        "per_stim": per_well,
        "train_means": {key: _train_summary(key, per_well) for key in MEASURES},
        "pulses": pulses,
        "within_train": _within_train_summary(pulses["well_means"], n_trains),
    }


# =============================================================================
# Per-experiment assembly
# =============================================================================
def _print_summary(exp_name, data):
    print(f"  {exp_name}: minutes covered, mean over the train's pulses "
          "(response window / baseline / width cap):")
    k = data["n_per_train"]
    for ch, spans in zip(data["channels"], data["spans"]):
        print(f"    {ch}: " + "   ".join(
            f"T{t + 1} " + " / ".join(f"{s:.2f}" for s in spans[t * k:(t + 1) * k].mean(axis=0))
            for t in range(data["n_trains"])))
    for cells in CELL_SETS:
        b = data[cells]
        print(f"  {exp_name} [{cells}, n = {b['n_cells']}]")
        for key in MEASURES:
            s = b["train_means"][key]
            line = f"    {key:11s} T{data['n_trains']}−T1 p {s['p_diff']:.3f}"
            if s["p_chance"] is not None:
                line += "   vs 0: " + ", ".join(
                    f"T{t + 1} {m:+.2f} p={p:.3f}"
                    for t, (m, p) in enumerate(zip(s["means"].mean(axis=0), s["p_chance"])))
            print(line)
        w = b["within_train"]
        print("    curve shape, mean log(height / pulse 1) vs 0: " + ", ".join(
            f"T{t + 1} {m:+.3f} p={p:.3f}"
            for t, (m, p) in enumerate(zip(w["shape_mean"], w["shape_p"]))))


def analyze(experiments, state):
    """Compute + cache one ``train_dynamics`` bundle per eligible DMSO experiment.

    The cached ``data`` holds the channel list, ``n_per_train``, ``n_trains``,
    the per-well ``spans`` (minutes covered per pulse) and one bundle per cell
    set under ``["all"]`` / ``["responders"]``.
    """
    responder_masks = get_responder_masks(experiments, state)
    for exp_name, cfg in experiments.items():
        if not _eligible(cfg):
            print(f"  {exp_name}: no whole DMSO stimulus trains — skipping train_dynamics")
            continue
        channels = cfg["channels"]
        n_trains = len(cfg["stim_frames"][channels[0]]) // LEARNING_STIMS_PER_TRAIN
        with warnings.catch_warnings():
            # All-NaN cells / trains, and n = 1 well (PC-3) for the across-well spread
            warnings.simplefilter("ignore", category=RuntimeWarning)
            measured = [_measure_well(state, exp_name, ch, cfg) for ch in channels]
            per_stim_all = [ps for ps, _ in measured]
            masks = []
            for ch, ps in zip(channels, per_stim_all):
                mask = responder_masks.get((exp_name, ch))
                n_cells = ps["height"].shape[1]
                mask = np.zeros(n_cells, bool) if mask is None else np.asarray(mask, bool)
                if mask.size != n_cells:
                    raise RuntimeError(f"{exp_name} / {ch}: responder mask has "
                                       f"{mask.size} cells, signal has {n_cells}")
                masks.append(mask)
            data = {
                "channels": list(channels),
                "n_per_train": LEARNING_STIMS_PER_TRAIN,
                "n_trains": n_trains,
                "spans": [spans for _, spans in measured],
            }
            for cells in CELL_SETS:
                data[cells] = _cell_set_bundle(per_stim_all, masks, n_trains, cells)
        meta = {
            "exp_name": exp_name,
            "cell_line": cell_line_label(exp_name),
            "n_channels": len(channels),
        }
        save_analysis_cache(data, exp_name, "train_dynamics", meta=meta)
        _print_summary(exp_name, data)
        print(f"  cached train_dynamics.pkl for {exp_name}")


def main():
    experiments, recompute_bg = parse_args()
    state = prepare_state(experiments, recompute_bg=recompute_bg)
    analyze(experiments, state)


if __name__ == "__main__":
    main()
