"""Render functions for the correlation-vs-distance figures
(reads analysis_cache/<exp>/correlation_distance.pkl).

Pairwise Pearson r vs. distance, as STANDALONE single-axis figures:

  * chamber experiments (NRK, channels named "channel 1 A"), one per chamber:
    ``{ch}_corr_vs_dist_pearson``
  * well experiments (C2C12, PC-3), pooled across wells:
    ``corr_vs_dist_combined_pearson``


The descriptive least-squares fit line (``scipy.linregress``) is recomputed HERE
from the cached ``pw_dist`` / ``pw_corr`` vectors — it is deterministic. The
Mantel p-values come from the cache (the analysis layer ran the permutation
tests); this layer never recomputes a significance test. Each fit line carries
its p and Holm-adjusted p (the panel's two tests, responders and all cells,
adjusted together), under a legend title naming the test: the per-chamber
Mantel test, or for the pooled panel the replicate-level t-test of the
per-channel Mantel r against 0. Label / title / caveat text lives centrally in
``figures_spec.py``; these functions pull it from the passed ``spec``.
"""
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import Patch
from scipy.stats import linregress

from common.stats import holm_correction
from plots._base import (
    PLOT_PARAMS,
    clean_axes,
    legend_text,
    title_of,
    xlabel_of,
    ylabel_of,
)

NAME = "correlation_distance"

PAIR_CLASS_COLORS = {
    "RR": PLOT_PARAMS["rr_color"],   # blue — both responders
    "NN": "#7f7f7f",                 # gray — both non-responders
}
PAIR_CLASS_LABEL = {
    "RR": "Responders-only",
    "NN": "Non-responder pairs",
}


# =============================================================================
# Small label helpers
# =============================================================================
def _fmt_p(p):
    """Compact p-value string for a legend (sci-notation below 1e-3)."""
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.2g}"


def _p_line_label(base, stat, p_adj):
    """``base`` plus the line's p and its Holm-adjusted p when available; the
    legend title (``spec.legend["test"]``) names the test."""
    if stat is None or not np.isfinite(stat.get("p_value", np.nan)):
        return base
    return f"{base} (p = {_fmt_p(stat['p_value'])}, Holm p = {_fmt_p(p_adj)})"


def _holm_pair(stat_rr, stat_all):
    """Holm-adjusted p of a panel's two tests (responders, all cells), one
    family; a missing test (None or NaN p) stays out of it and returns NaN."""
    p = [np.nan if s is None else s.get("p_value", np.nan) for s in (stat_rr, stat_all)]
    return tuple(float(a) for a in holm_correction(p))


def _comma_thousands_xaxis(ax):
    """Distance ticks with comma thousands separators (1,000), journal style."""
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "\u2212")))


def _legend_with_band(ax, spec, fill, **kwargs):
    """Legend of the labeled fit lines plus one gray swatch naming the shaded
    fit bands (``spec.legend["band"]``); the bands themselves carry no label."""
    handles, labels = ax.get_legend_handles_labels()
    band = legend_text(spec, "band", fill)
    if band:
        handles.append(Patch(facecolor=PLOT_PARAMS["corr_band_color"],
                             alpha=0.35, linewidth=0))
        labels.append(band)
    ax.legend(handles, labels, fontsize=PLOT_PARAMS["legend_fontsize"], **kwargs)


# =============================================================================
# Descriptive fit + scatter
# =============================================================================
def _fit_and_plot_subset(ax, dists, corrs, color, label_prefix, *,
                         draw_scatter=True, legend_label=None, scatter_size=8,
                         outline=False, line_zorder=3):
    """Fit a line on (dists, corrs); plot scatter + line + a band of ±1 standard
    error of the fitted line.

    With ``outline`` the line gets a white halo so it reads over its own cloud.

    The slope/r of the least-squares fit are kept as *descriptive* effect sizes
    only; significance lives in the cached Mantel p (passed via
    ``legend_label``). Returns True if a line was drawn, False otherwise. Ported
    verbatim from the source (the ``mantel`` argument was already dead there).
    """
    dists = np.asarray(dists, dtype=float)
    corrs = np.asarray(corrs, dtype=float)
    valid = ~np.isnan(dists) & ~np.isnan(corrs)
    n = int(valid.sum())
    if n < 3:
        if n > 0 and draw_scatter:
            ax.scatter(
                dists[valid], corrs[valid],
                color=color, alpha=0.35, s=scatter_size, edgecolors="none",
                label=f"{label_prefix} (n={n})",
                zorder=1, rasterized=True,
            )
        return False
    xv, yv = dists[valid], corrs[valid]
    res = linregress(xv, yv)
    x_line = np.linspace(xv.min(), xv.max(), 100)
    y_line = res.slope * x_line + res.intercept

    if draw_scatter:
        ax.scatter(
            xv, yv,
            color=color, alpha=0.30, s=scatter_size, edgecolors="none",
            zorder=1, rasterized=True,
        )

    dof = len(xv) - 2
    rss = np.sum((yv - (res.slope * xv + res.intercept)) ** 2)
    rse = np.sqrt(rss / dof) if dof > 0 else np.nan
    mean_x = np.mean(xv)
    ssx = np.sum((xv - mean_x) ** 2)
    if ssx > 0 and not np.isnan(rse):
        y_err = rse * np.sqrt(1 / len(xv) + (x_line - mean_x) ** 2 / ssx)
        ax.fill_between(
            x_line, y_line - y_err, y_line + y_err,
            color=color, alpha=0.10, zorder=1.5,
        )

    ax.plot(
        x_line, y_line,
        color=color,
        linewidth=PLOT_PARAMS["mean_lw"],
        path_effects=([pe.Stroke(linewidth=PLOT_PARAMS["mean_lw"] + 2.4,
                                 foreground="white"), pe.Normal()]
                      if outline else None),
        label=(
            legend_label if legend_label is not None else
            f"{label_prefix} (n={n} pairs)\n"
            f"slope={res.slope:.2e}  r={res.rvalue:.3f}  (descriptive)\n"
            "descriptive fit only (no Mantel test)"
        ),
        zorder=line_zorder,
    )
    return True


def _scatter_corr_vs_dist(ax, pw_dist, pw_corr, *, pair_classes=None,
                          p_all=None, p_rr=None, p_all_holm=None, p_rr_holm=None):
    """Scatter pairwise (distance, correlation), optionally split by pair class.

    When ``pair_classes`` is None or all-empty, falls back to a single fit.
    The scatter clouds carry no legend entries; the two fit lines are labeled
    "Responders-only (p = …, Holm p = …)" / "All cells (p = …, Holm p = …)"
    from this channel's cached per-cell Mantel results. Returns True if
    anything was drawn (the caller adds the legend).
    """
    drew_any = False
    if pair_classes and any(np.asarray(m).any() for m in pair_classes.values()):
        # Every pair (RR + NN + RN): gray scatter only, no fit line
        # (same styling as the pooled panel)
        valid = ~np.isnan(pw_dist) & ~np.isnan(pw_corr)
        if valid.any():
            ax.scatter(
                pw_dist[valid], pw_corr[valid],
                color=PAIR_CLASS_COLORS["NN"], alpha=0.20, s=2,  # = split-violin dots
                edgecolors="none", zorder=1, rasterized=True,
            )
            drew_any = True
        # Responder × responder (RR) pairs: blue scatter + fit line + band,
        # points the same size as the gray ones
        rr_mask = pair_classes.get("RR")
        if rr_mask is not None and rr_mask.any():
            drew_any |= _fit_and_plot_subset(
                ax,
                pw_dist[rr_mask], pw_corr[rr_mask],
                color=PAIR_CLASS_COLORS["RR"],
                label_prefix=PAIR_CLASS_LABEL["RR"],
                legend_label=_p_line_label(PAIR_CLASS_LABEL["RR"], p_rr, p_rr_holm),
                scatter_size=2,
                outline=True,
                line_zorder=4,  # over the all-cells line
            )
        # All cells pooled (RR + NN + RN): one fit line over every pair, drawn
        # over the already-colored clouds without redrawing any scatter
        drew_any |= _fit_and_plot_subset(
            ax,
            pw_dist, pw_corr,
            color=PLOT_PARAMS["corr_fit_color"],
            label_prefix="All cells",
            legend_label=_p_line_label("All cells", p_all, p_all_holm),
            draw_scatter=False,
        )
    else:
        drew_any = _fit_and_plot_subset(
            ax,
            pw_dist, pw_corr,
            color=PLOT_PARAMS["corr_fit_color"],
            label_prefix="All pairs",
        )
    return drew_any


# =============================================================================
# Render functions (one figure each)
# =============================================================================
def render_corr_vs_dist_channel(ax, payload, spec, *, fill):
    """One per-chamber panel: pairwise Pearson r vs distance.

    ``payload`` carries this channel's cached ``pw_dist`` / ``pw_corr`` vectors,
    ``pair_classes``, the per-cell Mantel results (``mantel_all`` /
    ``mantel_rr``) and their Holm-adjusted p (``p_all_holm`` / ``p_rr_holm``),
    which go in the legend under a title naming the test.
    """
    P = PLOT_PARAMS
    clean_axes(ax)

    pw_dist = np.asarray(payload["pw_dist"], dtype=float)
    pw_corr = np.asarray(payload["pw_corr"], dtype=float)
    pair_classes = payload.get("pair_classes")

    # Cached per-cell Mantel results → the legend's p-values
    m_all = payload.get("mantel_all")
    m_rr = payload.get("mantel_rr")
    p_all = ({"p_value": m_all.get("p_value")}
             if (m_all and not m_all.get("insufficient")) else None)
    p_rr = ({"p_value": m_rr.get("p_value")}
            if (m_rr and not m_rr.get("insufficient")) else None)

    drew_any = _scatter_corr_vs_dist(
        ax, pw_dist, pw_corr,
        pair_classes=pair_classes,
        p_all=p_all, p_rr=p_rr,
        p_all_holm=payload.get("p_all_holm"), p_rr_holm=payload.get("p_rr_holm"),
    )
    tested = any(s is not None and np.isfinite(s["p_value"]) for s in (p_rr, p_all))

    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    _comma_thousands_xaxis(ax)
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])

    if drew_any:
        title = legend_text(spec, "test", fill) if tested else ""
        _legend_with_band(ax, spec, fill, loc="best", title=title or None,
                          title_fontsize=P["legend_fontsize"], alignment="left");


def render_corr_vs_dist_combined(ax, payload, spec, *, fill):
    """One pooled panel: pairwise Pearson r vs distance, all channels combined.

    ``payload`` carries the per-channel ``pw_dist`` / ``pw_corr`` / ``pair_class``
    lists already concatenated here, plus the cached replicate-level results
    (``p_all`` / ``p_rr``: t-test of the per-channel Mantel r against 0) and
    their Holm-adjusted p (``p_all_holm`` / ``p_rr_holm``) for the legend,
    whose title (``spec.legend["test"]``) names the test.
    """
    P = PLOT_PARAMS
    clean_axes(ax)

    dists = np.asarray(payload["pw_dist"], dtype=float)
    corrs = np.asarray(payload["pw_corr"], dtype=float)
    merged_classes = payload.get("pair_classes")  # dict of arrays or None
    p_rr = payload.get("p_rr")
    p_all = payload.get("p_all")
    tested = any(s is not None and np.isfinite(s.get("p_value", np.nan))
                 for s in (p_rr, p_all))

    if merged_classes is not None and any(
        np.asarray(m).any() for m in merged_classes.values()
    ):
        # Every pair (RR + NN + RN): gray scatter only, no fit line
        valid = ~np.isnan(dists) & ~np.isnan(corrs)
        if valid.any():
            ax.scatter(
                dists[valid], corrs[valid],
                color=PAIR_CLASS_COLORS["NN"], alpha=0.20, s=2,  # = split-violin dots
                edgecolors="none", zorder=1, rasterized=True,
            )
        # Responder × responder (RR) pairs: blue scatter + fit line + band,
        # points the same size as the gray ones
        rr_mask = merged_classes.get("RR")
        if rr_mask is not None and rr_mask.any():
            _fit_and_plot_subset(
                ax,
                dists[rr_mask], corrs[rr_mask],
                color=PAIR_CLASS_COLORS["RR"],
                label_prefix=f"{PAIR_CLASS_LABEL['RR']} (pooled)",
                legend_label=_p_line_label(PAIR_CLASS_LABEL["RR"], p_rr,
                                           payload.get("p_rr_holm")),
                scatter_size=2,
                outline=True,
                line_zorder=4,  # over the all-cells line
            )
        # All cells pooled (RR + NN + RN): one fit line over every pair
        _fit_and_plot_subset(
            ax,
            dists, corrs,
            color=PLOT_PARAMS["corr_fit_color"],
            label_prefix="All cells pooled",
            draw_scatter=False,
            legend_label=_p_line_label("All cells", p_all,
                                       payload.get("p_all_holm")),
        )
    else:
        _fit_and_plot_subset(
            ax,
            dists, corrs,
            color=PLOT_PARAMS["corr_fit_color"],
            label_prefix="Pooled",
        )

    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    _comma_thousands_xaxis(ax)
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])

    title = legend_text(spec, "test", fill) if tested else ""
    _legend_with_band(ax, spec, fill, loc="lower right", title=title or None,
                      title_fontsize=P["legend_fontsize"], alignment="left");


# =============================================================================
# Figure enumeration
# =============================================================================
def iter_figures(blob, exp_name):
    """Yield ``(spec_key, payload, fill)`` for every correlation-distance figure.

    Chamber experiments get one Pearson panel per chamber; well experiments get
    one Pearson panel pooled across their wells.
    """
    data = blob["data"]
    meta = blob["meta"]
    window_label = data["window_label"]

    # Channels the source drew an "insufficient data/samples" placeholder for
    # are skipped
    ok = [e for e in data["per_channel"] if e.get("status") == "ok"]
    chambers = [e for e in ok if e["is_chamber"]]

    # ------------------------------------------------------------------ per-chamber
    for entry in chambers:
        mantel = entry["mantel"]
        # The panel's two Mantel tests, Holm-adjusted as one family
        tested = {k: (m if m and not m.get("insufficient") else None)
                  for k, m in mantel.items()}
        p_rr_holm, p_all_holm = _holm_pair(tested.get("RR"), tested.get("all"))
        yield (
            "corr_vs_dist_channel_pearson",
            {
                "pw_dist": entry["pw_dist"],
                "pw_corr": entry["pw_corr"],
                "pair_classes": entry.get("pair_classes"),
                "mantel_all": mantel["all"],
                "mantel_rr": mantel["RR"],
                "p_rr_holm": p_rr_holm,
                "p_all_holm": p_all_holm,
            },
            {
                "exp_name": exp_name,
                "ch": entry["ch"],
                "n_cells": entry["n_cells"],
                "chamber": entry["chamber"],
                "window_label": window_label,
                "caveat": meta["caveat_per_channel"],
                "n_perm": (mantel.get("all") or {}).get("n_perm"),
            },
        )

    # ------------------------------------------------------------------ combined
    # Pool the wells
    if not ok or chambers:
        return
    all_dist, all_corr = [], []
    all_classes = {"RR": [], "NN": [], "RN": []}
    for e in ok:
        all_dist.append(np.asarray(e["pw_dist"], dtype=float))
        all_corr.append(np.asarray(e["pw_corr"], dtype=float))
        pc = e.get("pair_classes")
        if pc is not None:
            for tag in all_classes:
                all_classes[tag].append(np.asarray(pc[tag]))
    any_classes = any(len(v) > 0 for v in all_classes.values())
    merged_classes = (
        {tag: np.concatenate(v) for tag, v in all_classes.items()}
        if any_classes else None
    )
    cm = data["combined"]
    # The panel's two replicate-level tests, Holm-adjusted as one family
    p_rr_holm, p_all_holm = _holm_pair(cm["p_rr"], cm["p_all"])
    yield (
        "corr_vs_dist_combined_pearson",
        {
            "pw_dist": np.concatenate(all_dist),
            "pw_corr": np.concatenate(all_corr),
            "pair_classes": merged_classes,
            "p_rr": cm["p_rr"],
            "p_all": cm["p_all"],
            "p_rr_holm": p_rr_holm,
            "p_all_holm": p_all_holm,
        },
        {
            "exp_name": exp_name,
            "window_label": window_label,
            "caveat": meta["caveat_combined"],
            "n_chambers": len(ok),
        },
    )
