"""common/cadence.py on synthetic frame times: a sparse train 1, then a dense train 2."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "SCRIPTS", "preprint_analysis"))

from common.baseline_window import (
    per_cell_response_delta_with_baseline,
    prestim_baseline_values,
)
from common.cadence import (
    acquisition_grid,
    cadence_matched_responses,
    delta_on_columns,
    fast_sampled,
    train1_matched_columns,
)

STEP_S = 20.0                                   # acquisition grid step
K = 5                                           # pulses per train
PULSE_STEPS = [60, 90, 120, 150, 180,           # train 1, minutes 20-60
               300, 330, 360, 390, 420]         # train 2, minutes 100-140
WINDOW = (1, 8)
N_PRE = 5


def _recording(sparse_until_step, n_steps=600, n_cells=6, seed=0):
    """Frame minutes, grid steps, stim columns and a spiky signal.

    Before ``sparse_until_step`` only every other grid step is acquired.
    """
    steps = np.arange(n_steps)
    steps = steps[(steps >= sparse_until_step) | (steps % 2 == 0)]
    mins = steps * STEP_S / 60
    stim_cols = [int(np.searchsorted(steps, s)) for s in PULSE_STEPS]
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 0.05, (n_cells, steps.size))
    for s in PULSE_STEPS:
        t = mins - s * STEP_S / 60
        amp = rng.uniform(0.5, 2.0, (n_cells, 1))
        values += np.where(t >= 0.5, amp * np.exp(-np.clip(t - 0.5, 0, None) / 1.5), 0)
    return mins, steps, stim_cols, values


def _full_matrix(values, mins, stim_cols, cap_cols):
    """The pipeline's measurement on the unthinned matrix."""
    heights, widths = [], []
    for sc in stim_cols:
        base = prestim_baseline_values(values, sc, n_pre=N_PRE)
        h, w = per_cell_response_delta_with_baseline(
            values, sc, "increase", WINDOW, base, return_width=True,
            cap_col=min(sc + cap_cols, values.shape[1] - 1),
            frame_to_min_fn=lambda f: mins[np.asarray(f)],
        )
        heights.append(h)
        widths.append(w)
    return np.array(heights), np.array(widths)


def test_grid_counts_skipped_acquisitions():
    mins, steps, _, _ = _recording(sparse_until_step=240)
    assert np.array_equal(acquisition_grid(mins), steps)


def test_later_pulses_copy_train1_offsets():
    mins, _, stim_cols, _ = _recording(sparse_until_step=240)
    grid = acquisition_grid(mins)
    for i in range(K, 2 * K):
        own = train1_matched_columns(grid, mins, stim_cols, i)
        ref = train1_matched_columns(grid, mins, stim_cols, i - K)
        offsets = grid[own] - grid[stim_cols[i]]
        assert np.array_equal(offsets, grid[ref] - grid[stim_cols[i - K]])
        # Train 1 is sparse here, so the dense train-2 pulse keeps every other step
        assert np.all(offsets % 2 == 0)


@pytest.mark.parametrize("sparse_until_step", [240, 0])
def test_train1_equals_full_matrix(sparse_until_step):
    mins, _, stim_cols, values = _recording(sparse_until_step)
    cap_cols = int(np.min(np.diff(stim_cols)))
    per_stim, _ = cadence_matched_responses(
        values, mins, stim_cols, WINDOW, cap_cols, n_pre=N_PRE, n_per_train=K,
    )
    heights, widths = _full_matrix(values, mins, stim_cols, cap_cols)
    assert np.array_equal(per_stim["height"][:K], heights[:K])
    assert np.array_equal(per_stim["width"][:K], widths[:K])
    if sparse_until_step == 0:
        # Uniform cadence: nothing is thinned, every pulse matches the pipeline
        assert np.array_equal(per_stim["height"], heights)
        assert np.array_equal(per_stim["width"], widths)


def test_fast_sampled_marks_dense_train():
    mins, _, stim_cols, _ = _recording(sparse_until_step=240)
    grid = acquisition_grid(mins)
    fast = [fast_sampled(grid, sc, WINDOW, n_pre=N_PRE) for sc in stim_cols]
    assert fast == [False] * K + [True] * K


def test_delta_on_columns_equals_cadence_heights():
    mins, _, stim_cols, values = _recording(sparse_until_step=240)
    grid = acquisition_grid(mins)
    per_stim, _ = cadence_matched_responses(
        values, mins, stim_cols, WINDOW, int(np.min(np.diff(stim_cols))),
        n_pre=N_PRE, n_per_train=K,
    )
    for i, sc in enumerate(stim_cols):
        keep = train1_matched_columns(grid, mins, stim_cols, i, n_per_train=K)
        heights = delta_on_columns(values, keep, sc, "increase", WINDOW, n_pre=N_PRE)
        assert np.array_equal(heights, per_stim["height"][i])
