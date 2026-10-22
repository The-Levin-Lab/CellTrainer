"""Significance-test helpers shared across the preprint figures.

The figure pipeline pools many cells across several imaging channels. Channels
are separate dishes/wells, so they are the *biological replicates*; cells
within a channel are nested/technical observations and pulses within a cell
are repeated measures. These helpers let each figure report tests at the
right level:

* ``one_sample_t_dz`` — replicate-level comparisons across channels.
* ``mantel_test`` — distance-vs-correlation tests that respect the
  non-independence of cell *pairs*.
* ``holm_correction`` — multiple-comparison correction; ``holm_panel``
  applies it to the tests one train-means panel draws.
* ``inferential_caveat`` — standardized figure footnote naming the unit of
  inference.

Pure functions: numpy/scipy in, plain dict/scalar out. No plotting, no state.
"""

import numpy as np
from scipy.stats import ttest_1samp


# =============================================================================
# Multiple-comparison correction
# =============================================================================
def holm_correction(pvalues):
    """Holm step-down adjusted p-values for a small post-hoc family.

    ``pvalues`` is a 1-D array; non-finite entries (NaN) are excluded from the
    ranking and returned as NaN. Output is the same shape, clipped to ``<=1``.
    """
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    if not finite.any():
        return out
    pv = p[finite]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * (n - np.arange(n))
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(n)
    res[order] = adj
    out[finite] = res
    return out


def holm_panel(p_chance, p_diff):
    """Holm-adjust the tests one train-means panel draws, as one family: each
    train against its no-effect level (``p_chance``, or None) and the
    last − first change (``p_diff``).

    Returns ``(p_chance_adj, p_diff_adj, n_tests)``. Without ``p_chance`` the
    change is the panel's only test and keeps its p.
    """
    p = np.append([] if p_chance is None else p_chance, p_diff)
    adj = holm_correction(p)
    n_tests = int(np.isfinite(p).sum())
    return (None if p_chance is None else adj[:-1]), float(adj[-1]), n_tests


def sem(x):
    """Standard error of the mean over the finite entries of ``x`` (NaN if < 2)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else np.nan


def one_sample_t_dz(diffs):
    """One-sample t-test of per-replicate differences against 0, with Cohen's dz.

    ``diffs`` holds one value per biological replicate (e.g. each channel's
    ``train3 - train1`` mean response). NaN entries are dropped. Needs ``n>=2``;
    otherwise t / p / dz are NaN. ``cohen_dz = mean / sd``.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return {
            "n": int(n),
            "mean": float(d.mean()) if n else np.nan,
            "t_stat": np.nan, "p_value": np.nan, "cohen_dz": np.nan,
        }
    sd = d.std(ddof=1)
    res = ttest_1samp(d, 0.0)
    return {
        "n": int(n),
        "mean": float(d.mean()),
        "t_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "cohen_dz": float(d.mean() / sd) if sd > 0 else np.nan,
    }


# =============================================================================
# Mantel test: distance vs correlation without pair pseudoreplication
# =============================================================================
def _safe_pearson(x, y):
    """Pearson r that returns NaN instead of raising on a constant input."""
    if x.size < 2 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _within_group_perm(rng, groups):
    """Permutation of indices restricted to shuffle within each group label."""
    perm = np.arange(groups.size)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        perm[idx] = idx[rng.permutation(idx.size)]
    return perm


def mantel_test(dist_a, dist_b, *, n_perm=999, rng_seed=42, within_groups=None):
    """Mantel permutation test between two square symmetric matrices.

    ``dist_a`` and ``dist_b`` are ``(n_cells, n_cells)`` matrices (e.g. a
    pairwise distance matrix and a pairwise correlation matrix). The test
    correlates their off-diagonal entries, building a null by jointly
    permuting the row/column labels of ``dist_b`` — so the unit of
    exchangeability is the *cell*, not the pair, which fixes the
    pseudoreplication of treating ``n*(n-1)/2`` pairs as independent.

    Cells whose ``dist_b`` row carries non-finite entries (constant traces give
    NaN correlations) are dropped from both matrices before testing.
    ``within_groups`` (one integer label per cell) restricts permutations to
    within-group shuffles. Returns ``{"r_obs", "p_value", "n_perm", "n_cells"}``
    or ``{"insufficient": True, ...}`` when fewer than 4 usable cells remain.
    """
    A = np.asarray(dist_a, dtype=float)
    B = np.asarray(dist_b, dtype=float)
    if A.shape != B.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        return {"insufficient": True, "n_cells": 0}

    n0 = A.shape[0]
    off = ~np.eye(n0, dtype=bool)
    finite_cell = (
        np.isfinite(np.where(off, A, 0.0)).all(axis=1)
        & np.isfinite(np.where(off, B, 0.0)).all(axis=1)
    )
    if int(finite_cell.sum()) < 4:
        return {"insufficient": True, "n_cells": int(finite_cell.sum())}
    A = A[np.ix_(finite_cell, finite_cell)]
    B = B[np.ix_(finite_cell, finite_cell)]
    n = A.shape[0]
    iu = np.triu_indices(n, k=1)
    a = A[iu]

    r_obs = _safe_pearson(a, B[iu])
    if not np.isfinite(r_obs):
        return {"insufficient": True, "n_cells": int(n)}

    groups = None
    if within_groups is not None:
        groups = np.asarray(within_groups)[finite_cell]

    rng = np.random.default_rng(rng_seed)
    count = 0
    for _ in range(n_perm):
        perm = (_within_group_perm(rng, groups) if groups is not None
                else rng.permutation(n))
        r_p = _safe_pearson(a, B[np.ix_(perm, perm)][iu])
        if np.isfinite(r_p) and abs(r_p) >= abs(r_obs):
            count += 1
    return {
        "insufficient": False,
        "r_obs": float(r_obs),
        "p_value": (1.0 + count) / (1.0 + n_perm),
        "n_perm": int(n_perm),
        "n_cells": int(n),
    }


# =============================================================================
# Figure footnote
# =============================================================================
def inferential_caveat(exp_name, n_channels, *, unit, extra=""):
    """Standardized one-line caveat naming the unit of inference for a figure.

    ``unit`` is the observational unit the plotted test uses (e.g. ``"cell"``);
    ``n_channels`` is the biological-replicate count. With a single channel the
    note flags the figure as within-experiment / descriptive only.
    """
    if n_channels >= 2:
        rep = (f"channels = biological replicates (n={n_channels}); "
               f"replicate-level test is the unit of biological inference")
    else:
        rep = ("n=1 biological replicate — within-experiment / descriptive "
               "only, no biological generalization")
    msg = f"Inferential unit: {unit}.  {rep}."
    if extra:
        msg += f"  {extra}"
    return msg
