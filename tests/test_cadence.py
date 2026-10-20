"""common/cadence.py on synthetic frame times: a sparse train 1, then a dense train 2."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "SCRIPTS", "preprint_analysis"))

from common.cadence import (
    acquisition_grid,
    thin_to_train1_cadence,
    train1_cadence_keep,
)

STEP_S = 20.0                                   # acquisition grid step
K = 5                                           # pulses per train
PULSE_STEPS = [60, 90, 120, 150, 180,           # train 1, minutes 20-60
               300, 330, 360, 390, 420]         # train 2, minutes 100-140
SPARSE_UNTIL = 240                              # grid step where acquisition turns dense
N_PRE = 5


def _recording(sparse_until_step=SPARSE_UNTIL, n_steps=480, skip_every=2):
    """Frame minutes, grid steps and stim columns.

    Before ``sparse_until_step`` only every ``skip_every``-th grid step is
    acquired.
    """
    steps = np.arange(n_steps)
    steps = steps[(steps >= sparse_until_step) | (steps % skip_every == 0)]
    mins = steps * STEP_S / 60
    stim_cols = [int(np.searchsorted(steps, s)) for s in PULSE_STEPS]
    return mins, steps, stim_cols


def test_grid_counts_skipped_acquisitions():
    mins, steps, _ = _recording()
    assert np.array_equal(acquisition_grid(mins), steps)


def test_uniform_cadence_keeps_everything():
    mins, _, stim_cols = _recording(sparse_until_step=0)
    assert train1_cadence_keep(mins, stim_cols, n_pre=N_PRE, n_per_train=K).all()


def test_slow_stretch_and_stimuli_are_kept():
    mins, steps, stim_cols = _recording()
    keep = train1_cadence_keep(mins, stim_cols, n_pre=N_PRE, n_per_train=K)
    assert keep[steps < SPARSE_UNTIL].all()
    assert keep[stim_cols].all()


def test_later_pulses_copy_train1_offsets():
    mins, steps, stim_cols = _recording()
    keep = train1_cadence_keep(mins, stim_cols, n_pre=N_PRE, n_per_train=K)
    kept = steps[keep]
    for i in range(K, 2 * K):
        k = i - K
        lead = PULSE_STEPS[k] - steps[stim_cols[k] - N_PRE]
        hi = (PULSE_STEPS[i + 1] - PULSE_STEPS[i]) if i + 1 < 2 * K else 60
        # Kept offsets from the stimulus, from its baseline to the next pulse's
        own = kept[(kept >= PULSE_STEPS[i] - lead) & (kept < PULSE_STEPS[i] + hi - lead)]
        ref = kept[(kept >= PULSE_STEPS[k] - lead) & (kept < PULSE_STEPS[k] + hi - lead)]
        assert np.array_equal(own - PULSE_STEPS[i], ref - PULSE_STEPS[k])
    # Train 1 is sampled every other step, so the thinned dense stretch is too
    assert set(np.diff(kept)) == {2}


def test_tail_past_train1_pattern_raises():
    """Train 1's pattern reaches 60 steps past its last pulse; a longer tail
    after the last train cannot be copied."""
    mins, _, stim_cols = _recording(n_steps=600)
    with pytest.raises(ValueError, match="no train-1 frame pattern"):
        train1_cadence_keep(mins, stim_cols, n_pre=N_PRE, n_per_train=K)


def test_irregular_slow_pattern_is_copied():
    """A 1,2,1,2,2 gap pattern (C2C12-like) is copied around each pulse."""
    pattern = np.array([1, 2, 1, 2, 2])
    slow = np.concatenate([[0], np.cumsum(np.tile(pattern, 60))])
    slow = slow[slow < SPARSE_UNTIL]
    steps = np.concatenate([slow, np.arange(SPARSE_UNTIL, 480)])
    pulse_steps = [int(slow[np.searchsorted(slow, s)]) for s in PULSE_STEPS[:K]]
    pulse_steps += PULSE_STEPS[K:]
    mins = steps * STEP_S / 60
    stim_cols = [int(np.searchsorted(steps, s)) for s in pulse_steps]
    keep = train1_cadence_keep(mins, stim_cols, n_pre=N_PRE, n_per_train=K)
    kept = steps[keep]
    for i in range(K, 2 * K):
        k = i - K
        # Baseline and the first 12 kept frames after the pulse match train 1's offsets
        j1, j = np.searchsorted(kept, pulse_steps[k]), np.searchsorted(kept, pulse_steps[i])
        assert np.array_equal(kept[j - N_PRE:j + 13] - pulse_steps[i],
                              kept[j1 - N_PRE:j1 + 13] - pulse_steps[k])
    # Gaps stay within what the slow stretch shows, apart from template seams
    gaps = np.diff(kept[kept >= SPARSE_UNTIL])
    assert np.isin(gaps, [1, 2]).mean() > 0.97


def test_thin_state_drops_frames_from_traces_and_positions():
    mins, steps, stim_cols = _recording()
    frames = np.arange(steps.size)
    exp, ch = "exp", "ch"
    lum = {str(c): {f"f{f}": float(f) for f in frames} for c in range(3)}
    traj = {str(c): {f"{a}{f}": 1.0 for f in frames for a in "xy"} for c in range(3)}
    state = {
        "corrected_lum": {exp: {ch: lum}},
        "traj_by_channel": {exp: {ch: traj}},
        "frame_minutes_src": {exp: {ch: (frames.astype(float), mins)}},
    }
    cfg = {exp: {"cadence_match": True, "channels": [ch],
                 "stim_frames": {ch: [int(frames[c]) for c in stim_cols]}}}
    keep = train1_cadence_keep(mins, stim_cols)
    thin_to_train1_cadence(cfg, state)
    for c in range(3):
        assert sorted(int(k[1:]) for k in lum[str(c)]) == frames[keep].tolist()
        assert sorted(int(k[1:]) for k in traj[str(c)] if k[0] == "x") == frames[keep].tolist()
    # Experiments without the flag are untouched
    cfg[exp]["cadence_match"] = False
    lum[str(0)]["f1"] = 1.0
    thin_to_train1_cadence(cfg, state)
    assert "f1" in lum[str(0)]
