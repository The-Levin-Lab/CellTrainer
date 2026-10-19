"""Cadence matching: measure every stimulus train at train 1's frame pattern.

C2C12 frames arrive at mixed ~21 s / ~42 s gaps until minute ~89 and at a
steady ~21 s afterwards, so train 1 is sampled more sparsely than trains 2-3.
The pipeline's response window, pre-stim baseline and width cap are frame
counts, so they cover different minutes in each train, and a maximum taken
over denser frames reads higher.

Here each pulse keeps only the frames whose acquisition-grid offset from its
stimulus matches a frame offset around the same pulse of train 1 (pulse k of
every train copies train-1 pulse k). The pipeline's frame-count measurement
then runs on that thinned matrix. Train 1 keeps all its frames, so its values
equal the pipeline's.

Responder calls (``common/responders.py``) use the same thinning for
experiments that set ``cadence_match``, real pulses and pseudo-stimulus null
alike: a stimulus whose baseline and response window lie in the fast-sampled
stretch (``fast_sampled``) is measured on the matching train-1 frame pattern,
and one in the slow stretch keeps its own frames, as train 1 does.
"""

import numpy as np

from common.baseline_window import (
    per_cell_response_delta_with_baseline,
    prestim_baseline_values,
)
from common.config import (
    CADENCE_MATCH,
    LEARNING_STIMS_PER_TRAIN,
    PRESTIM_BASELINE_FRAMES,
)


def acquisition_grid(mins, *, fast_frame_s=CADENCE_MATCH["fast_frame_s"]):
    """Integer acquisition-grid index of every frame.

    The grid step is the median inter-frame gap shorter than ``fast_frame_s``
    seconds (~21 s for C2C12). Every gap is rounded to a whole number of
    steps, so a skipped acquisition shows up as a jump of 2.
    """
    gaps_s = 60 * np.diff(mins)
    step_s = np.median(gaps_s[gaps_s < fast_frame_s])
    return np.concatenate([[0], np.cumsum(np.round(gaps_s / step_s))]).astype(int)


def train1_matched_columns(grid, mins, stim_cols, i, *,
                           n_per_train=LEARNING_STIMS_PER_TRAIN,
                           span_min=CADENCE_MATCH["template_span_min"]):
    """Columns kept for pulse ``i``, copied from its train-1 counterpart.

    The template is the set of grid offsets of the frames within ``span_min``
    minutes of train-1 pulse ``i % n_per_train``. Pulse ``i`` keeps the frames
    at those same grid offsets from its own stimulus column.
    """
    template = train1_template(grid, mins, stim_cols[i % n_per_train], span_min=span_min)
    return matched_columns(grid, stim_cols[i], template)


def train1_template(grid, mins, sc1, *, span_min=CADENCE_MATCH["template_span_min"]):
    """Grid offsets from stimulus column ``sc1`` of the frames within
    ``span_min`` minutes of it."""
    return grid[np.abs(mins - mins[sc1]) <= span_min] - grid[sc1]


def matched_columns(grid, col, template):
    """Columns whose grid offset from column ``col`` is in ``template``."""
    return np.flatnonzero(np.isin(grid - grid[col], template))


def fast_sampled(grid, col, window, *, n_pre=PRESTIM_BASELINE_FRAMES):
    """True when the pre-stim baseline and response window of a stimulus at
    column ``col`` were acquired at every grid step (no skipped frames)."""
    return bool(np.all(np.diff(grid[max(0, col - n_pre):col + window[1]]) == 1))


def delta_on_columns(values, keep, col, direction, window, *,
                     n_pre=PRESTIM_BASELINE_FRAMES):
    """Per-cell response height at stimulus column ``col``, measured on the
    columns ``keep`` alone (``col`` must be one of them)."""
    j = int(np.searchsorted(keep, col))
    sub = values[:, keep]
    base = prestim_baseline_values(sub, j, n_pre=n_pre)
    return per_cell_response_delta_with_baseline(sub, j, direction, window, base)


def cadence_matched_responses(values, mins, stim_cols, window, cap_cols, *,
                              direction="increase",
                              n_pre=PRESTIM_BASELINE_FRAMES,
                              n_per_train=LEARNING_STIMS_PER_TRAIN,
                              params=CADENCE_MATCH):
    """Per-pulse response height and width, measured at train 1's cadence.

    ``values`` is the ``(n_cells, n_cols)`` signal and ``mins`` the minute of
    each column. ``stim_cols`` are the stimulus columns, ``window`` the
    pipeline's ``(lo, hi)`` response-window frame offsets and ``cap_cols`` its
    uniform width cap in frames; all three are applied to the thinned matrix.

    Returns ``(per_stim, spans)``. ``per_stim`` maps ``"height"`` and
    ``"width"`` to ``(n_stims, n_cells)`` arrays. ``spans`` is
    ``(n_stims, 3)``: the minutes covered by the response window, the pre-stim
    baseline and the width cap at each pulse.
    """
    lo, hi = window
    grid = acquisition_grid(mins, fast_frame_s=params["fast_frame_s"])
    n_stims, n_cells = len(stim_cols), values.shape[0]
    per_stim = {m: np.full((n_stims, n_cells), np.nan) for m in ("height", "width")}
    spans = np.full((n_stims, 3), np.nan)
    for i, sc in enumerate(stim_cols):
        keep = train1_matched_columns(
            grid, mins, stim_cols, i,
            n_per_train=n_per_train, span_min=params["template_span_min"],
        )
        j = int(np.searchsorted(keep, sc))
        sub, sub_min = values[:, keep], mins[keep]
        cap = min(j + cap_cols, keep.size - 1)
        base = prestim_baseline_values(sub, j, n_pre=n_pre)
        per_stim["height"][i], per_stim["width"][i] = per_cell_response_delta_with_baseline(
            sub, j, direction, (lo, hi), base,
            return_width=True, cap_col=cap,
            frame_to_min_fn=lambda f: sub_min[np.asarray(f)],
        )
        m0 = sub_min[j]
        spans[i] = (sub_min[j + hi - 1] - m0, m0 - sub_min[j - n_pre], sub_min[cap] - m0)
    return per_stim, spans
