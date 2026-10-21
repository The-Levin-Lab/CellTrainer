"""Cadence matching: thin a recording to train 1's frame pattern.

C2C12 frames arrive at mixed ~21 s / ~42 s gaps until minute ~89 and at a
steady ~21 s afterwards, so train 1 is sampled more sparsely than trains 2-3.
The pipeline's response window, pre-stim baseline and width cap are frame
counts, so they would cover different minutes in each train, and a maximum
taken over denser frames can read higher.

For an experiment that sets ``cadence_match``, ``thin_to_train1_cadence``
drops frames from the fast-sampled stretch (after the last skipped
acquisition) before any analysis runs, so every analysis sees one cadence.
Each frame there belongs to the stimulus whose stretch holds it, from that
stimulus's pre-stim baseline to the next one's, and is kept only if a frame
sits at the same acquisition-grid offset from the matching train-1 pulse
(pulse k of every train copies train-1 pulse k). Every later pulse's baseline
and response window then have the frame offsets of its train-1 counterpart,
and the rests copy the frame spacing around train 1. The slow stretch, train 1
included, keeps all its frames.
"""

import numpy as np

from common.config import (
    CADENCE_MATCH,
    LEARNING_STIMS_PER_TRAIN,
    PRESTIM_BASELINE_FRAMES,
)
from common.time_axis import frames_to_min


def acquisition_grid(mins, *, fast_frame_s=CADENCE_MATCH["fast_frame_s"]):
    """Integer acquisition-grid index of every frame.

    The grid step is the median inter-frame gap shorter than ``fast_frame_s``
    seconds (~21 s for C2C12). Every gap is rounded to a whole number of
    steps, so a skipped acquisition shows up as a jump of 2.
    """
    gaps_s = 60 * np.diff(mins)
    step_s = np.median(gaps_s[gaps_s < fast_frame_s])
    return np.concatenate([[0], np.cumsum(np.round(gaps_s / step_s))]).astype(int)


def train1_cadence_keep(mins, stim_cols, *, n_pre=PRESTIM_BASELINE_FRAMES,
                        n_per_train=LEARNING_STIMS_PER_TRAIN,
                        fast_frame_s=CADENCE_MATCH["fast_frame_s"]):
    """Boolean mask over columns: the frames kept at train 1's cadence.

    ``mins`` is the minute of each column, ``stim_cols`` the stimulus columns
    in time order, train 1 first. Columns up to the last skipped acquisition
    are all kept (all True when nothing was skipped). A later column belongs
    to the last stimulus whose stretch has started, the stretch starting at
    the grid offset of the ``n_pre``-th frame before the matching train-1
    pulse. It is kept when a slow-stretch frame sits at the same grid offset
    from that train-1 pulse; where that template does not reach (past the
    slow stretch), the next stimulus's template decides. Raises
    ``ValueError`` for a column no template reaches, e.g. a tail after the
    last train longer than the slow stretch after train 1.
    """
    mins = np.asarray(mins, dtype=float)
    grid = acquisition_grid(mins, fast_frame_s=fast_frame_s)
    keep = np.ones(grid.size, dtype=bool)
    skips = np.flatnonzero(np.diff(grid) > 1)
    if skips.size == 0:
        return keep
    slow_end = skips[-1] + 1        # last column of the slow stretch
    stim_cols = np.asarray(stim_cols, dtype=int)
    train1 = stim_cols[:n_per_train]
    if train1.size < n_per_train or np.any(train1 > slow_end) or np.any(train1 < n_pre):
        raise ValueError("train 1 must lie in the slow-sampled stretch, after "
                         f"{n_pre} baseline frames")

    # Grid offset of every slow-stretch frame from each train-1 pulse (ascending)
    templates = [grid[:slow_end + 1] - grid[sc] for sc in train1]
    leads = [grid[sc] - grid[sc - n_pre] for sc in train1]
    starts = np.array([grid[sc] - leads[i % n_per_train]
                       for i, sc in enumerate(stim_cols)])
    for c in range(slow_end + 1, grid.size):
        i = max(int(np.searchsorted(starts, grid[c], side="right")) - 1, 0)
        for j in range(i, min(i + 2, stim_cols.size)):
            tmpl = templates[j % n_per_train]
            off = grid[c] - grid[stim_cols[j]]
            if tmpl[0] <= off <= tmpl[-1]:
                keep[c] = bool(np.any(tmpl == off))
                break
        else:
            raise ValueError(f"column {c} (minute {mins[c]:.1f}): no train-1 "
                             "frame pattern reaches it")
    return keep


def thin_to_train1_cadence(experiments, state):
    """Drop the frames ``train1_cadence_keep`` rejects, for every experiment
    that sets ``cadence_match``.

    Frames leave ``corrected_lum`` and ``traj_by_channel``. Frame numbers, and
    so the minute lookups and the response window in frames, are unchanged;
    ``bg_trace`` and ``frame_counts`` keep the full recording. Every frame is
    kept in ``corrected_lum_unthinned[exp][ch]`` for display-only traces.
    """
    for exp_name, cfg in experiments.items():
        if not cfg.get("cadence_match"):
            continue
        for ch in cfg["channels"]:
            lum = state["corrected_lum"][exp_name][ch]
            state.setdefault("corrected_lum_unthinned", {}).setdefault(
                exp_name, {})[ch] = {cid: dict(per_cell)
                                     for cid, per_cell in lum.items()}
            frames = np.array(sorted({int(k[1:]) for per_cell in lum.values()
                                      for k in per_cell}))
            mins = np.asarray(frames_to_min(state, exp_name, ch, frames), dtype=float)
            stim_cols = np.searchsorted(frames, cfg["stim_frames"][ch])
            keep = train1_cadence_keep(mins, stim_cols)
            dropped = frames[~keep]
            drop_lum = {f"f{f}" for f in dropped}
            drop_traj = {f"{a}{f}" for f in dropped for a in "xy"}
            for per_cell in lum.values():
                for k in drop_lum & per_cell.keys():
                    del per_cell[k]
            for coords in state["traj_by_channel"][exp_name][ch].values():
                for k in drop_traj & coords.keys():
                    del coords[k]
            if dropped.size:
                print(f"  {exp_name} / {ch}: thinned to train 1's cadence — dropped "
                      f"{dropped.size} of {frames.size} frames after minute "
                      f"{mins[~keep][0]:.1f}")
