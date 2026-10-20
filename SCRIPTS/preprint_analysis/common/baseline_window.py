"""Pre-stimulus baseline for response amplitude/width.

The default ``per_cell_response_delta`` uses the value at the stim frame as
both the delta reference and the width-crossing threshold. The
**prestim_window** baseline used here is the mean of N frames immediately
before the stim, which is more robust to instantaneous noise at the stim frame.
"""

import numpy as np

from common.config import PRESTIM_BASELINE_FRAMES

# Slack (minutes) so a frame exactly on a time-window edge counts as inside
_EDGE_MIN = 1e-6


def stim_windows(cfg, col_min, stim_col, frame_window, *,
                 n_pre=PRESTIM_BASELINE_FRAMES):
    """Baseline and response-window columns of the stimulus at ``stim_col``.

    Returns ``(base, win)``, two half-open ``(lo, hi)`` column ranges: the
    baseline is the mean over ``base``, the response extremum is searched over
    ``win``. With ``cfg["time_windows"]`` both are physical time around the
    stimulus column's minute (``col_min``, minute of every column, ascending):
    ``base`` holds every column ``baseline_window_minutes`` = (near, far)
    minutes before it, ``win`` every column ``response_window_minutes`` =
    (lo, hi) minutes after it, edges included. Otherwise ``base`` is the
    ``n_pre`` columns before the stimulus and ``win`` the ``frame_window``
    offsets after it (``common.time_axis.response_window_frames``).
    """
    sc = int(stim_col)
    if not cfg.get("time_windows"):
        lo, hi = frame_window
        return (max(0, sc - n_pre), sc), (sc + lo, sc + hi)
    t = col_min[sc]
    near, far = cfg["baseline_window_minutes"]
    lo_min, hi_min = cfg["response_window_minutes"]
    base = (int(np.searchsorted(col_min, t - far - _EDGE_MIN, side="left")),
            int(np.searchsorted(col_min, t - near + _EDGE_MIN, side="right")))
    win = (int(np.searchsorted(col_min, t + lo_min - _EDGE_MIN, side="left")),
           int(np.searchsorted(col_min, t + hi_min + _EDGE_MIN, side="right")))
    return base, win


def prestim_baseline_values(values_by_col, stim_col, *, n_pre=5, cols=None):
    """Per-cell mean over the columns ``cols = (lo, hi)``, by default
    ``[stim_col - n_pre, stim_col)``.

    Falls back to the stim-frame value when the pre-stim window is empty
    (e.g. ``stim_col == 0``).
    """
    n_cells, n_cols = values_by_col.shape
    if cols is None:
        cols = (int(stim_col) - int(n_pre), int(stim_col))
    lo, hi = max(0, int(cols[0])), min(n_cols, int(cols[1]))
    if lo >= hi:
        return values_by_col[:, max(0, int(stim_col))].astype(float)
    return np.nanmean(values_by_col[:, lo:hi], axis=1)


def per_cell_response_delta_with_baseline(
    values_by_col, stim_col, direction, window, baseline,
    *, return_width=False, cap_col=None, frame_to_min_fn=None,
):
    """Variant of ``stim_helpers.per_cell_response_delta`` with an explicit baseline.

    ``baseline`` may be a scalar (broadcast to all cells) or a per-cell array
    of shape ``(n_cells,)``. Both delta and width crossings use this baseline.
    """
    n_cells, n_cols = values_by_col.shape
    lo, hi = window
    if stim_col < 0 or stim_col >= n_cols:
        empty = np.full(n_cells, np.nan)
        return (empty, empty.copy()) if return_width else empty
    base = np.broadcast_to(np.asarray(baseline, dtype=float), (n_cells,)).astype(float)
    win_lo = max(0, stim_col + lo)
    win_hi = min(n_cols, stim_col + hi)
    if win_lo >= win_hi:
        empty = np.full(n_cells, np.nan)
        return (empty, empty.copy()) if return_width else empty
    win = values_by_col[:, win_lo:win_hi]
    if direction == "decrease":
        extremum = np.nanmin(win, axis=1)
        peak_offsets = np.nanargmin(
            np.where(np.isnan(win), np.inf, win), axis=1,
        )
    else:
        extremum = np.nanmax(win, axis=1)
        peak_offsets = np.nanargmax(
            np.where(np.isnan(win), -np.inf, win), axis=1,
        )
    deltas = extremum - base

    if not return_width:
        return deltas

    if cap_col is None or frame_to_min_fn is None:
        raise ValueError(
            "per_cell_response_delta_with_baseline(return_width=True) requires "
            "both `cap_col` and `frame_to_min_fn`."
        )
    cap_col = int(min(max(cap_col, win_lo), n_cols - 1))
    base_min = float(frame_to_min_fn([stim_col])[0])
    cap_min = float(frame_to_min_fn([cap_col])[0])

    widths = np.full(n_cells, np.nan, dtype=np.float64)
    peak_cols = win_lo + peak_offsets
    for i in range(n_cells):
        b = base[i]
        if np.isnan(deltas[i]) or np.isnan(b):
            continue
        pc = int(peak_cols[i])
        scan_lo = pc + 1
        scan_hi = cap_col + 1
        if scan_lo >= scan_hi:
            widths[i] = max(0.0, cap_min - base_min)
            continue
        seg = values_by_col[i, scan_lo:scan_hi]
        if direction == "decrease":
            crossings = np.where(seg >= b)[0]
        else:
            crossings = np.where(seg <= b)[0]
        if crossings.size:
            cross_col = scan_lo + int(crossings[0])
            cross_min = float(frame_to_min_fn([cross_col])[0])
            widths[i] = max(0.0, cross_min - base_min)
        else:
            widths[i] = max(0.0, cap_min - base_min)

    return deltas, widths
