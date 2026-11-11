#!/usr/bin/env python3
"""dF/F0 analysis (no plotting) → analysis_cache/<exp>/dff.pkl.

Computes the figure-ready intermediates the dF/F0 figures display:
  * per (experiment, channel): corrected-fluorescence matrix, dF/F0 matrix,
    time axis, F0 note, stim spans
  * per experiment: the pooled-across-channels responder dF/F0 mean ± SEM and
    each channel's cell count, the channels matched by time (each resampled
    onto the first channel's frame minutes)

Experiments that set ``exploratory_figures`` also get each channel's responder
mask and the pooled all-cells dF/F0 matrix + mean. Cadence-thinned experiments
also get the pooled responder mean ± SEM over every frame (``pooled_unthinned``).

Opt-in standalone figures also get ``responder_traces``
(``responder_trace_figures``: each channel's dF/F0 matrix and responder mask)
and ``background`` (``filter_dead_frames``: each channel's sampled background
and dead frames).

The matplotlib rendering lives in ``plots/dff.py``; this script writes only
numbers. dF/F0 math is the verbatim ``(mat - F0) / F0_safe`` with F0 from
``compute_f0_baseline`` — identical to the original ``dff.py``.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_responders import get_responder_masks
from common.cli import parse_args
from common.config import EXPERIMENTS, cell_line_label
from common.io_paths import save_analysis_cache
from common.pipeline import (
    DEAD_FRAME_MAD_K,
    DEAD_FRAME_WINDOW,
    prepare_state,
    resolve_dead_frame_indices,
    rolling_median,
)
from common.stim_helpers import (
    compute_f0_baseline,
    stim_spans_min,
    stim_timing_aligned_across_channels,
)
from common.time_axis import frames_to_min, resample_rows, shared_minutes

sys.path.insert(0, "SCRIPTS/core_pipeline")
from io_utils import lum_dict_to_df   


def _frame_cols(df):
    """Sorted frame columns ('f0','f1',...) and their integer indices."""
    cols = sorted(
        [c for c in df.columns if str(c).startswith("f")],
        key=lambda c: int(str(c).lstrip("f")),
    )
    nums = np.array([int(str(c).lstrip("f")) for c in cols])
    return cols, nums


def _channel_dff(state, exp_name, ch, cfg):
    """Return the per-channel dict the dff figures need."""
    df = lum_dict_to_df(state["corrected_lum"][exp_name][ch]).set_index("CellID")
    frame_cols, frame_nums = _frame_cols(df)
    frame_min = frames_to_min(state, exp_name, ch, frame_nums)
    mat = df[frame_cols].values

    F0, _, first_stim = compute_f0_baseline(state, exp_name, ch, cfg)
    F0_safe = np.where(F0 == 0, np.nan, F0)
    dff_mat = (mat - F0) / F0_safe

    spans, stim_label = stim_spans_min(state, exp_name, ch, cfg)
    f0_note = (
        f"F₀ = mean of baseline (frames 0–{first_stim - 1})"
        if first_stim > 1
        else "F₀ = frame 0"
    )
    return {
        "frame_min": np.asarray(frame_min, dtype=float),
        "raw_mat": np.asarray(mat, dtype=float),
        "dff_mat": np.asarray(dff_mat, dtype=float),
        "f0_note": f0_note,
        "spans": spans,
        "stim_label": stim_label,
        "n_stims": int(len(cfg["stim_frames"][ch])),
        "n_all": int(mat.shape[0]),
    }


def _pooled(state, exp_name, cfg, responder_masks, *, all_cells,
            lum_key="corrected_lum"):
    """Pool dF/F0 across channels: responders (mean ± SEM), plus all cells
    (matrix + mean) when ``all_cells``. Channels are matched by time, not
    frame position: each channel's dF/F0 is resampled onto the first
    channel's frame minutes (``time_axis.resample_rows``). ``lum_key`` picks
    the state's fluorescence (``corrected_lum_unthinned`` keeps every frame)."""
    channels = cfg["channels"]
    per_ch = {}
    for ch in channels:
        df = lum_dict_to_df(state[lum_key][exp_name][ch]).set_index("CellID")
        cols, nums = _frame_cols(df)
        per_ch[ch] = (df, cols, frames_to_min(state, exp_name, ch, nums))
    if any(not cols for _, cols, _ in per_ch.values()):
        return None

    ref_ch = channels[0]
    frame_min = shared_minutes([per_ch[ch][2] for ch in channels])

    all_rows, resp_rows, counts = [], [], []
    for ch in channels:
        df, cols, mins = per_ch[ch]
        mat = df[cols].values
        F0, _, _ = compute_f0_baseline(state, exp_name, ch, cfg)
        F0_safe = np.where(F0 == 0, np.nan, F0)
        dff_mat = resample_rows((mat - F0) / F0_safe, mins, frame_min)
        all_rows.append(dff_mat)
        counts.append((ch, int(mat.shape[0])))
        mask = responder_masks.get((exp_name, ch))
        if mask is not None and np.asarray(mask, dtype=bool).any():
            resp_rows.append(dff_mat[np.asarray(mask, dtype=bool)])

    out = {
        "frame_min": np.asarray(frame_min, dtype=float),
        "per_channel_counts": counts,
        "stim_aligned": bool(
            stim_timing_aligned_across_channels(cfg, state, exp_name)
        ),
        "spans": stim_spans_min(state, exp_name, ref_ch, cfg)[0],
        "stim_label": stim_spans_min(state, exp_name, ref_ch, cfg)[1],
    }
    if all_cells:
        pooled_all = np.vstack(all_rows)
        out["pooled_dff_all"] = pooled_all
        out["mean_all"] = np.nanmean(pooled_all, axis=0)
    if resp_rows:
        pooled_resp = np.vstack(resp_rows)
        n_per_col = np.sum(~np.isnan(pooled_resp), axis=0).astype(float)
        out["mean_responders"] = np.nanmean(pooled_resp, axis=0)
        out["sem_responders"] = (
            np.nanstd(pooled_resp, axis=0) / np.sqrt(np.maximum(n_per_col, 1))
        )
        out["n_total_responders"] = int(pooled_resp.shape[0])
    else:
        out["mean_responders"] = None
        out["sem_responders"] = None
        out["n_total_responders"] = 0
    return out


def _background(state, exp_name, cfg):
    """Per channel: the sampled background, its dead frames
    (``resolve_dead_frame_indices``), the detection rule's rolling median (None
    with a ``bad_frames_file``) and the stimulus spans in frame positions."""
    listed = bool(cfg.get("bad_frames_file"))
    per_channel = {}
    for ch in cfg["channels"]:
        bg = np.asarray(state["bg_trace"][exp_name][ch], dtype=float)
        frames = np.arange(bg.size, dtype=float)
        frame_min = frames_to_min(state, exp_name, ch, frames)
        spans, stim_label = stim_spans_min(state, exp_name, ch, cfg)
        per_channel[ch] = {
            "bg": bg,
            "median": None if listed else rolling_median(bg),
            "dead_frames": np.asarray(resolve_dead_frame_indices(cfg, bg), dtype=int),
            "stim_spans": [tuple(np.interp(span, frame_min, frames)) for span in spans],
            "stim_label": stim_label,
        }
    return {"per_channel": per_channel, "listed": listed,
            "mad_k": DEAD_FRAME_MAD_K, "window": DEAD_FRAME_WINDOW}


def analyze(experiments, state):
    responder_masks = get_responder_masks(experiments, state)
    for exp_name, cfg in experiments.items():
        exploratory = bool(EXPERIMENTS.get(exp_name, {}).get("exploratory_figures"))
        per_channel = {}
        responder_traces = {}
        for ch in cfg["channels"]:
            d = _channel_dff(state, exp_name, ch, cfg)
            mask = responder_masks.get((exp_name, ch))
            mask = (np.zeros(d["n_all"], dtype=bool) if mask is None
                    else np.asarray(mask, dtype=bool))
            if exploratory:
                d["mask"] = mask
            if cfg.get("responder_trace_figures"):
                # The channel's own matrix (same arrays, stored once) + mask
                responder_traces[ch] = {
                    "frame_min": d["frame_min"], "dff_mat": d["dff_mat"],
                    "mask": mask, "spans": d["spans"],
                    "stim_label": d["stim_label"],
                }
            per_channel[ch] = d
        data = {"per_channel": per_channel,
                "pooled": _pooled(state, exp_name, cfg, responder_masks,
                                  all_cells=exploratory)}
        if responder_traces:
            data["responder_traces"] = responder_traces
        if cfg.get("filter_dead_frames"):
            data["background"] = _background(state, exp_name, cfg)
        # Cadence-thinned experiments: the responder mean at every frame too
        # (Fig 8 trace, display only)
        if exp_name in state.get("corrected_lum_unthinned", {}):
            data["pooled_unthinned"] = _pooled(
                state, exp_name, cfg, responder_masks, all_cells=False,
                lum_key="corrected_lum_unthinned")
        meta = {"cell_line": cell_line_label(exp_name), "exp_name": exp_name}
        save_analysis_cache(data, exp_name, "dff", meta=meta)
        print(f"  cached dff.pkl for {exp_name} ({len(per_channel)} channels)")


def main():
    experiments, recompute_bg = parse_args()
    state = prepare_state(experiments, recompute_bg=recompute_bg)
    analyze(experiments, state)


if __name__ == "__main__":
    main()
