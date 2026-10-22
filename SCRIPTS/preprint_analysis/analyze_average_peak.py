#!/usr/bin/env python3
"""Average-peak analysis (no plotting) → analysis_cache/<exp>/average_peak.pkl.

DMSO experiments only. For each DMSO experiment the responder cells' response
segment to stimulus #STIM8_INDEX — the dF/F0 trace from the stimulus onset to
``SEGMENT_MINUTES`` (10 min) later, the DMSO inter-stimulus interval — is
pooled across channels by frame position after onset (no resampling), or
matched by time when the channels' frames do not line up (cadence-thinned
C2C12). This step writes only the RAW stacked segments the average-peak
figure displays (``stim8_stacked``, plus ``stim8_stacked_unthinned`` over
every frame for cadence-thinned experiments); the coverage clip and mean ± SEM
are render-side.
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
from common.time_axis import frames_to_min, resample_rows, shared_minutes

sys.path.insert(0, "SCRIPTS/core_pipeline")
from io_utils import lum_dict_to_df   


# Window grabbed after each stimulus onset — the DMSO inter-stimulus interval
# (stims within a train are 10 min apart, so this is "until the next peak").
SEGMENT_MINUTES = 10.0
STIM8_INDEX = 8
# Channels are pooled by frame position when their frames since onset line up
# (every frame does, within ~1 s). The cadence-thinned C2C12 recording keeps
# each channel's own train-1 pattern (offsets up to ~43 s apart), so its
# channels are matched by time instead.
MAX_OFFSET_SPREAD_S = 5.0


def _channel_peak_segments(state, exp_name, ch, cfg, *,
                           responder_mask, stim_indices,
                           lum_key="corrected_lum"):
    """dF/F0 peak segments for one channel, at the acquired frames.

    Returns a list with one ``(segment, offset_min)`` pair per stimulus:
    ``segment`` is every responder cell's dF/F0 at the frames from the stim
    onset to ``SEGMENT_MINUTES`` later, ``(n_cells, n_frames)``, and
    ``offset_min`` is each of those frames' minutes since onset.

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
        segments.append((dff[:, seg_cols], minutes[seg_cols] - stim_min))
    return segments


def _pooled_stim8_segments(state, exp_name, cfg, responder_masks,
                           lum_key="corrected_lum"):
    """Responder dF/F0 segments for stimulus ``STIM8_INDEX``, pooled per channel.

    Channels are stacked by frame position after onset, not resampled: column
    k is each segment's k-th frame since onset, NaN past a segment's end.
    When those offsets spread by more than ``MAX_OFFSET_SPREAD_S``, the
    channels are matched by time instead, as the pooled dF/F0 traces are: each
    segment is linearly resampled onto the first one's minutes since onset,
    over the span every segment covers.
    Returns ``(stacked, offset_min, spread_s)`` — the ``(n_segments,
    n_frames)`` array, each column's minutes since onset (the median across
    segments, or the shared time axis), and the largest across-segment spread
    of a column's offset in seconds — or ``None`` when the stimulus is absent
    or has no responders.
    """
    segs = []
    for ch in cfg["channels"]:
        ch_mask = responder_masks.get((exp_name, ch))
        if ch_mask is None or not np.any(ch_mask):
            continue
        segs.extend(
            _channel_peak_segments(
                state, exp_name, ch, cfg,
                responder_mask=ch_mask, stim_indices=(STIM8_INDEX - 1,),
                lum_key=lum_key,
            )
        )
    if not segs:
        return None
    n_cols = max(seg.shape[1] for seg, _ in segs)
    stacked, offsets = [], []
    for seg, off in segs:
        pad = n_cols - seg.shape[1]
        stacked.append(np.pad(seg, ((0, 0), (0, pad)), constant_values=np.nan))
        offsets.append(np.pad(off, (0, pad), constant_values=np.nan))
    offsets = np.vstack(offsets)
    spread_s = float(np.nanmax(np.nanmax(offsets, 0) - np.nanmin(offsets, 0))) * 60
    if spread_s > MAX_OFFSET_SPREAD_S:
        grid = shared_minutes([off for _, off in segs])
        stacked = [resample_rows(seg, off, grid) for seg, off in segs]
        return np.vstack(stacked), grid, spread_s
    return np.vstack(stacked), np.nanmedian(offsets, axis=0), spread_s


def analyze(experiments, state):
    """Cache the RAW stacked stim-#8 responder segments per DMSO experiment.

    DMSO experiments are those with ``response_direction == "increase"``;
    everything else is a no-op (mirrors the source's skip). The segments are
    cached without the render-side coverage clip.
    """
    responder_masks = get_responder_masks(experiments, state)

    for exp_name, cfg in experiments.items():
        if cfg.get("response_direction") != "increase":
            continue  # DMSO-only

        pooled = _pooled_stim8_segments(state, exp_name, cfg, responder_masks)
        if pooled is None:
            print(
                f"{exp_name}: no stim-#{STIM8_INDEX} responder segments — "
                "skipping average-peak cache."
            )
            continue
        stim8_stacked, offset_min, spread_s = pooled
        print(f"  {exp_name}: frame offsets since onset differ by "
              f"≤ {spread_s:.1f} s across channels")
        if spread_s > MAX_OFFSET_SPREAD_S:
            print(f"  {exp_name}: frames do not line up across channels — "
                  "matched by time")

        data = {
            "offset_min": offset_min,
            "stim8_stacked": stim8_stacked,
            "n_channels": int(len(cfg["channels"])),
        }
        # Cadence-thinned experiments: the same segments at every frame too
        # (Fig 8 trace, display only)
        if exp_name in state.get("corrected_lum_unthinned", {}):
            unthinned = _pooled_stim8_segments(
                state, exp_name, cfg, responder_masks,
                lum_key="corrected_lum_unthinned")
            print(f"  {exp_name} (every frame): frame offsets since onset "
                  f"differ by ≤ {unthinned[2]:.1f} s across channels")
            if unthinned[2] > MAX_OFFSET_SPREAD_S:
                raise RuntimeError(
                    f"{exp_name}: every-frame segments do not line up across "
                    "channels")
            data["stim8_stacked_unthinned"] = unthinned[0]
            data["offset_min_unthinned"] = unthinned[1]
        n_seg = next(d.shape[0] for d in (stim8_stacked,
                     data.get("stim8_stacked_unthinned")) if d is not None)
        meta = {
            "cell_line": cell_line_label(exp_name),
            "exp_name": exp_name,
            "n_seg_stim8": int(n_seg),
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
