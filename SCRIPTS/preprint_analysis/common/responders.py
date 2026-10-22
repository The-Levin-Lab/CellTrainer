"""Per-(experiment, channel) responder threshold + mask computation.

Responders are scored by the *mean* (default) or *median* per-stim
Δ dF/F0 across **all** of an experiment's stimuli — not the single best
pulse. Because that aggregate is one test per cell, no Bonferroni
correction over the stimulus count is applied: the null is built from
the same aggregation over randomly placed pseudo-stimuli, so averaging
N pulses tightens the null by ~sqrt(N) instead of pushing the threshold
deeper into the tail. A cell that responds consistently but modestly to
every pulse now passes; a single noisy spike no longer does.

Each per-stim Δ dF/F0 uses a multi-frame pre-stim baseline (mean of the
``baseline_n_pre`` frames immediately before the stim) instead of the
single stim-frame value. The single-frame baseline was a major source
of the heavy null tail on the noisier datasets (PC3, C2C12); averaging a
short pre-stim window removes it. An experiment that sets ``time_windows``
(C2C12, PC-3) takes the baseline and response window in minutes around the
stimulus instead (``common.baseline_window.stim_windows``), for real and
pseudo stimuli alike.

For an experiment with ``cadence_match`` set (C2C12), the recording is
already thinned to train 1's frame pattern (``common/cadence.py``), so real
and pseudo stimuli alike are measured at one cadence.
"""

import sys

import numpy as np

from common.baseline_window import (
    per_cell_response_delta_with_baseline,
    prestim_baseline_values,
    stim_windows,
)
from common.stim_helpers import compute_f0_baseline
from common.time_axis import frames_to_min, response_window_frames

sys.path.insert(0, "SCRIPTS/core_pipeline")
from io_utils import lum_dict_to_df   


def _aggregate(stacked, stat):
    """Collapse a ``(n_stim, n_cells)`` delta stack to ``(n_cells,)``."""
    if stat == "median":
        return np.nanmedian(stacked, axis=0)
    return np.nanmean(stacked, axis=0)


def _channel_dff(state, exp_name, ch, cfg):
    """Return ``(dff_mat, frame_to_col)`` for one (experiment, channel).

    ``dff_mat`` rows follow the corrected-luminosity ``CellID`` order, so
    callers can index trace matrices and responder masks interchangeably.
    """
    df_indexed = lum_dict_to_df(
        state["corrected_lum"][exp_name][ch]
    ).set_index("CellID")
    frame_cols = sorted(
        [c for c in df_indexed.columns if str(c).startswith("f")],
        key=lambda c: int(str(c).lstrip("f")),
    )
    frame_nums = [int(str(c).lstrip("f")) for c in frame_cols]
    mat = df_indexed[frame_cols].values

    F0, _, _ = compute_f0_baseline(state, exp_name, ch, cfg)
    F0_safe = np.where(F0 == 0, np.nan, F0)
    dff_mat = (mat - F0) / F0_safe
    frame_to_col = {f: i for i, f in enumerate(frame_nums)}
    return dff_mat, frame_to_col


def _column_minutes(state, exp_name, ch, frame_to_col):
    """Minute of every ``dff_mat`` column (columns follow ``frame_to_col``)."""
    frames = sorted(frame_to_col, key=frame_to_col.get)
    return np.asarray(frames_to_min(state, exp_name, ch, frames), dtype=float)


def _delta_at(dff_mat, stim_col, direction, window, baseline_n_pre):
    """Per-cell Δ dF/F0 at one stim column, vs. a pre-stim-window baseline."""
    baseline = prestim_baseline_values(dff_mat, stim_col, n_pre=baseline_n_pre)
    return per_cell_response_delta_with_baseline(
        dff_mat, stim_col, direction, window, baseline,
    )


def _stim_delta(dff_mat, col_min, cfg, stim_col, direction, window, baseline_n_pre):
    """``_delta_at`` with the windows from ``stim_windows``: physical time when
    ``cfg["time_windows"]`` is set, else the same frame counts."""
    base, win = stim_windows(cfg, col_min, stim_col, window, n_pre=baseline_n_pre)
    baseline = prestim_baseline_values(dff_mat, stim_col, cols=base)
    return per_cell_response_delta_with_baseline(
        dff_mat, stim_col, direction, (win[0] - stim_col, win[1] - stim_col), baseline,
    )


def _pseudo_stim_mask(cfg, col_min, stim_cols, window, exclusion_pad, baseline_n_pre):
    """Columns that may host a pseudo-stimulus.

    Frame mode: more than ``max(exclusion_pad, window upper edge)`` columns
    from every real stimulus, with the baseline and window inside the
    recording. Time mode (``cfg["time_windows"]``): the pseudo-stimulus's span
    from baseline start to window end overlaps no real stimulus's span, and
    lies inside the recording.
    """
    n_cols = col_min.size
    if cfg.get("time_windows"):
        far = cfg["baseline_window_minutes"][1]
        hi_min = cfg["response_window_minutes"][1]
        t_real = col_min[np.asarray(stim_cols, dtype=int)]
        clear = np.all(np.abs(col_min[:, None] - t_real[None, :]) > far + hi_min, axis=1)
        inside = (col_min - far >= col_min[0]) & (col_min + hi_min <= col_min[-1])
        return clear & inside
    win_lo, win_hi = window
    excluded = np.zeros(n_cols, dtype=bool)
    pad = max(exclusion_pad, win_hi)
    for sc in stim_cols:
        lo = max(0, sc - pad)
        hi = min(n_cols, sc + pad + 1)
        excluded[lo:hi] = True
    valid_mask = ~excluded
    valid_mask[: max(0, -win_lo)] = False
    valid_mask[max(0, n_cols - win_hi + 1):] = False
    valid_mask[:baseline_n_pre] = False
    return valid_mask


def compute_responder_thresholds(
    experiments, state,
    alpha=0.05,
    exclusion_pad=10,
    n_pseudo=999,
    baseline_n_pre=5,
    stat="mean",
    rng_seed=42,
):
    """Per-(experiment, channel) responder threshold on the aggregate statistic.

    The responder statistic for a cell is the ``stat`` ("mean" or
    "median") of its per-stim Δ dF/F0 across all ``N_real`` stimuli. The
    null distribution of that *same* statistic is built by drawing
    ``N_real`` pseudo-stimuli from stimulus-free columns, aggregating
    their per-cell deltas, and repeating ``n_pseudo`` times. The
    threshold is the ``100·(1 − alpha)``-th percentile of the null
    ``|statistic|`` — one aggregate test per cell, hence no Bonferroni
    correction over the stimulus count.

    The generator is reseeded with ``rng_seed`` for every experiment, so an
    experiment's thresholds do not depend on which other experiments are
    passed in the same call (``run_aggregate_results.sh`` runs one experiment
    per process; ``load_supplement.py`` runs them all in one).

    Returns ``{(exp_name, ch_name): threshold_magnitude}``.
    """
    thresholds = {}

    for exp_name, cfg in experiments.items():
        rng = np.random.default_rng(rng_seed)
        direction = cfg.get("response_direction", "increase")

        for ch in cfg["channels"]:
            window = response_window_frames(state, exp_name, ch, cfg)
            stim_frames = cfg["stim_frames"][ch]
            n_real = len(stim_frames)
            if n_real == 0:
                continue

            dff_mat, frame_to_col = _channel_dff(state, exp_name, ch, cfg)
            col_min = _column_minutes(state, exp_name, ch, frame_to_col)

            stim_cols = [frame_to_col[p] for p in stim_frames if p in frame_to_col]
            valid_cols = np.where(_pseudo_stim_mask(
                cfg, col_min, stim_cols, window, exclusion_pad, baseline_n_pre,
            ))[0]

            pct = 100.0 * (1.0 - alpha)

            def _fallback(reason):
                thresholds[(exp_name, ch)] = 0.10
                print(
                    f"  responder threshold ({exp_name} / {ch}): "
                    f"|{stat} Δ dF/F0| ≥ 0.1000  (fallback: {reason}; "
                    f"N_real={n_real}, α={alpha:g})"
                )

            if len(valid_cols) < 1:
                _fallback("no stimulus-free columns")
                continue

            replace = len(valid_cols) < n_real
            ch_null = []
            for _ in range(n_pseudo):
                pcs = rng.choice(valid_cols, size=n_real, replace=replace)
                per_stim = np.vstack([
                    _stim_delta(dff_mat, col_min, cfg, int(pc), direction, window,
                              baseline_n_pre)
                    for pc in pcs
                ])
                ch_null.append(_aggregate(per_stim, stat))

            ch_abs = np.abs(np.concatenate(ch_null))
            ch_abs = ch_abs[~np.isnan(ch_abs)]
            if ch_abs.size == 0:
                _fallback("empty null")
                continue

            threshold = float(np.nanpercentile(ch_abs, pct))
            thresholds[(exp_name, ch)] = threshold
            if cfg.get("time_windows"):
                near, far = cfg["baseline_window_minutes"]
                lo_min, hi_min = cfg["response_window_minutes"]
                windows_str = (f"baseline {near:g}–{far:g} min before, "
                               f"window {lo_min:g}–{hi_min:g} min after")
            else:
                windows_str = f"baseline={baseline_n_pre} frames"
            print(
                f"  responder threshold ({exp_name} / {ch}): "
                f"|{stat} Δ dF/F0| ≥ {threshold:.4f}  "
                f"({pct:.2f}th pct of {stat}-of-{n_real} pseudo-stim null, "
                f"N_real={n_real}, α={alpha:g}, {windows_str}, "
                f"{len(valid_cols)} pseudo-stim columns)"
            )

    return thresholds


def compute_responder_masks(
    experiments, state, thresholds=None, *,
    alpha=0.05, baseline_n_pre=5, stat="mean",
):
    """Per-(experiment, channel) boolean responder mask over cells.

    A cell is a responder when its aggregate per-stim Δ dF/F0 — the
    ``stat`` ("mean" or "median") across every stimulus — crosses the
    channel's threshold (signed by ``response_direction``: ``≥`` for an
    ``"increase"``, ``≤`` for a ``"decrease"``). Returns
    ``{(exp_name, ch): bool ndarray}`` with one entry per cell, aligned
    to the corrected-luminosity row order so callers can index trace
    matrices directly.

    ``thresholds`` is the dict from :func:`compute_responder_thresholds`;
    when omitted it is computed here with the same ``alpha``,
    ``baseline_n_pre`` and ``stat``.
    """
    if thresholds is None:
        thresholds = compute_responder_thresholds(
            experiments, state, alpha=alpha,
            baseline_n_pre=baseline_n_pre, stat=stat,
        )

    masks = {}
    for exp_name, cfg in experiments.items():
        direction = cfg.get("response_direction", "increase")
        sign = -1.0 if direction == "decrease" else 1.0

        for ch in cfg["channels"]:
            window = response_window_frames(state, exp_name, ch, cfg)
            stim_frames = cfg["stim_frames"][ch]
            dff_mat, frame_to_col = _channel_dff(state, exp_name, ch, cfg)
            col_min = _column_minutes(state, exp_name, ch, frame_to_col)
            n_cells = dff_mat.shape[0]

            stim_cols = [frame_to_col[p] for p in stim_frames if p in frame_to_col]
            per_stim = [
                _stim_delta(dff_mat, col_min, cfg, sc, direction, window, baseline_n_pre)
                for sc in stim_cols
            ]
            if not per_stim:
                masks[(exp_name, ch)] = np.zeros(n_cells, dtype=bool)
                continue

            per_cell_stat = _aggregate(np.vstack(per_stim), stat)
            signed_t = sign * float(thresholds.get((exp_name, ch), 0.10))
            if direction == "decrease":
                mask = per_cell_stat <= signed_t
            else:
                mask = per_cell_stat >= signed_t
            masks[(exp_name, ch)] = mask & ~np.isnan(per_cell_stat)

    return masks
