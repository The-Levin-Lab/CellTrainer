"""common/time_axis.py: matching channels by time before pooling their cells,
and the sliding time windows of the correlation-over-time figure."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "SCRIPTS", "preprint_analysis"))

from common.time_axis import resample_rows, shared_minutes, sliding_windows


def test_shared_minutes_is_first_channel_inside_every_span():
    a = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    b = np.array([0.5, 1.5, 3.5])
    assert np.array_equal(shared_minutes([a, b]), [1.0, 2.0, 3.0])
    assert np.array_equal(shared_minutes([a]), a)


def test_resample_keeps_own_columns_exactly():
    rng = np.random.default_rng(0)
    mins = np.cumsum(rng.uniform(0.3, 0.8, 50))
    mat = rng.normal(size=(4, 50))
    mat[1, 10] = np.nan
    out = resample_rows(mat, mins, mins)
    assert np.array_equal(out, mat, equal_nan=True)


def test_resample_interpolates_between_frames_and_leaves_gaps_nan():
    mins = np.array([0.0, 1.0, 2.0, 3.0])
    mat = np.array([[0.0, 2.0, np.nan, 6.0]])
    out = resample_rows(mat, mins, np.array([0.5, 1.5, 2.5, 3.0, 3.5]))
    assert out[0, 0] == 1.0
    assert np.isnan(out[0, 1]) and np.isnan(out[0, 2])
    assert out[0, 3] == 6.0
    assert np.isnan(out[0, 4])


def test_sliding_windows_cover_fixed_time_on_a_uniform_cadence():
    mins = np.arange(0.0, 10.0, 0.5)      # frames at 0, 0.5, ..., 9.5
    centers, cols = sliding_windows(mins, 2.0, 1.0)
    assert np.allclose(centers, np.arange(1.0, 8.6, 1.0))
    assert all(len(c) == 4 for c in cols)
    assert list(cols[0]) == [0, 1, 2, 3]      # [0, 2): the end is left out
    assert list(cols[1]) == [2, 3, 4, 5]
    assert mins[cols[-1][-1]] < centers[-1] + 1.0 <= mins[-1]


def test_sliding_windows_hold_fewer_frames_where_they_are_sparser():
    # One frame per minute until minute 10, then four per minute
    mins = np.concatenate([np.arange(0.0, 10.0, 1.0), np.arange(10.0, 20.0, 0.25)])
    centers, cols = sliding_windows(mins, 4.0, 2.0)
    n = np.array([len(c) for c in cols])
    assert n[0] == 4 and n[-1] == 16
    for c, f in zip(centers, cols):
        assert np.all((mins[f] >= c - 2.0) & (mins[f] < c + 2.0))
        assert len(f) == np.sum((mins >= c - 2.0) & (mins < c + 2.0))
