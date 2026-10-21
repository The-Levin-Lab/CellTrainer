#!/usr/bin/env python3
"""Average-peak analysis (no plotting) → analysis_cache/<exp>/average_peak.pkl.

DMSO experiments only. For each DMSO experiment the responder cells' response
segment to stimulus #STIM8_INDEX — the dF/F0 trace from the stimulus onset to
``SEGMENT_MINUTES`` (10 min) later, the DMSO inter-stimulus interval — is
pooled across channels and resampled onto a common 0-10 min grid. This step
writes only the RAW stacked segments the average-peak figure displays
(``stim8_stacked``, plus ``stim8_stacked_unthinned`` over every frame for
cadence-thinned experiments); the coverage clip and mean ± SEM are render-side.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_responders import get_responder_masks
from common.cli import parse_args
from common.config import cell_line_label
from common.io_paths import save_analysis_cache
from common.pipeline import prepare_state
from common.stim_helpers import compute_f0_baseline
from common.time_axis import frames_to_min

sys.path.insert(0, "SCRIPTS/core_pipeline")
from io_utils import lum_dict_to_df   


# Window grabbed after each stimulus onset — the DMSO inter-stimulus interval
# (stims within a train are 10 min apart, so this is "until the next peak").
SEGMENT_MINUTES = 10.0
GRID_POINTS = 100
STIM8_INDEX = 8


def _channel_peak_segments(state, exp_name, ch, cfg, grid, *,
                           responder_mask, stim_indices,
                           lum_key="corrected_lum"):
    """Resampled dF/F0 peak segments for one channel.

    Returns a list with one ``(n_cells, GRID_POINTS)`` array per stimulus —
    every cell's dF/F0 from the stim onset to ``SEGMENT_MINUTES`` later,
    resampled onto ``grid`` (relative minutes since onset). Grid points beyond
    a segment's actual extent (e.g. the final stim near the experiment end)
    are left NaN so they drop out of the mean.

    ``responder_mask`` (aligned to the corrected-lum ``CellID`` order) filters
    the segments to responder cells; ``stim_indices`` (0-based stimulus
    indices) restricts the result to those stimuli. ``lum_key`` picks the
    state's fluorescence (``corrected_lum_unthinned`` keeps every frame).
    """
    stim_frames = cfg["stim_frames"][ch]
    df = lum_dict_to_df(state[lum_key][exp_name][ch]).set_index("CellID")
    frame_cols = sorted(
        [c for c in df.columns if str(c).startswith("f")],
        key=lambda c: int(str(c).lstrip("f")),
    )
    if not frame_cols:
        return []
    frame_nums = np.array([int(str(c).lstrip("f")) for c in frame_cols])
    frame_to_col = {int(f): i for i, f in enumerate(frame_nums)}
    mat = df[frame_cols].values

    F0, _, _ = compute_f0_baseline(state, exp_name, ch, cfg)
    F0_safe = np.where(F0 == 0, np.nan, F0)
    dff = (mat - F0) / F0_safe
    dff = dff[np.asarray(responder_mask, dtype=bool)]
    minutes = frames_to_min(state, exp_name, ch, frame_nums)

    segments = []
    for si, sf in enumerate(stim_frames):
        if si not in stim_indices:
            continue
        start_col = frame_to_col.get(int(sf))
        if start_col is None:
            continue
        stim_min = minutes[start_col]
        seg_cols = np.where(
            (minutes >= stim_min) & (minutes <= stim_min + SEGMENT_MINUTES)
        )[0]
        if seg_cols.size < 2:
            continue
        rel = minutes[seg_cols] - stim_min
        seg = dff[:, seg_cols]
        resampled = np.full((seg.shape[0], grid.size), np.nan)
        for i in range(seg.shape[0]):
            resampled[i] = np.interp(
                grid, rel, seg[i], left=np.nan, right=np.nan,
            )
        segments.append(resampled)
    return segments


def _pooled_stim8_segments(state, exp_name, cfg, grid, responder_masks,
                           lum_key="corrected_lum"):
    """Responder dF/F0 segments for stimulus ``STIM8_INDEX``, pooled per channel.

    Returns a stacked ``(n_segments, GRID_POINTS)`` array — one row per
    responder cell per channel for the single stim-#8 response window — or
    ``None`` when the stimulus is absent or has no responders.
    """
    rows = []
    for ch in cfg["channels"]:
        ch_mask = responder_masks.get((exp_name, ch))
        if ch_mask is None or not np.any(ch_mask):
            continue
        rows.extend(
            _channel_peak_segments(
                state, exp_name, ch, cfg, grid,
                responder_mask=ch_mask, stim_indices=(STIM8_INDEX - 1,),
                lum_key=lum_key,
            )
        )
    if not rows:
        return None
    return np.vstack(rows)


def analyze(experiments, state):
    """Cache the RAW stacked stim-#8 responder segments per DMSO experiment.

    DMSO experiments are those with ``response_direction == "increase"``;
    everything else is a no-op (mirrors the source's skip). The segments are
    cached without the render-side coverage clip.
    """
    grid = np.linspace(0.0, SEGMENT_MINUTES, GRID_POINTS)
    responder_masks = get_responder_masks(experiments, state)

    for exp_name, cfg in experiments.items():
        if cfg.get("response_direction") != "increase":
            continue  # DMSO-only

        stim8_stacked = _pooled_stim8_segments(
            state, exp_name, cfg, grid, responder_masks
        )
        if stim8_stacked is None:
            print(
                f"{exp_name}: no stim-#{STIM8_INDEX} responder segments — "
                "skipping average-peak cache."
            )
            continue

        data = {
            "grid": grid,
            "stim8_stacked": stim8_stacked,
            "n_channels": int(len(cfg["channels"])),
        }
        # Cadence-thinned experiments: the same segments at every frame too
        # (Fig 8 trace, display only)
        if exp_name in state.get("corrected_lum_unthinned", {}):
            data["stim8_stacked_unthinned"] = _pooled_stim8_segments(
                state, exp_name, cfg, grid, responder_masks,
                lum_key="corrected_lum_unthinned")
        meta = {
            "cell_line": cell_line_label(exp_name),
            "exp_name": exp_name,
            "n_seg_stim8": int(stim8_stacked.shape[0]),
        }
        save_analysis_cache(data, exp_name, "average_peak", meta=meta)
        print(
            f"  cached average_peak.pkl for {exp_name} "
            f"({meta['n_seg_stim8']} stim-#{STIM8_INDEX} responder segments)"
        )


def main():
    experiments, recompute_bg = parse_args()
    state = prepare_state(experiments, recompute_bg=recompute_bg)
    analyze(experiments, state)


if __name__ == "__main__":
    main()
