"""common/time_axis.py: matching channels by time before pooling their cells."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "SCRIPTS", "preprint_analysis"))

from common.time_axis import resample_rows, shared_minutes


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
