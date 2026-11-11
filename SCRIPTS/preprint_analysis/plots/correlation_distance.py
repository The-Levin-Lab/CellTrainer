"""Render functions for the correlation-vs-distance figures
(reads analysis_cache/<exp>/correlation_distance.pkl).

Pairwise Pearson r vs. distance, as STANDALONE single-axis figures:

  * chamber experiments (NRK, channels named "channel 1 A"), one per chamber:
    ``{ch}_corr_vs_dist_pearson``
  * well experiments (C2C12, PC-3), pooled across wells:
    ``corr_vs_dist_combined_pearson``


Each panel draws the responders' pairs (blue) and the weak responders' pairs
(gray), each with a descriptive least-squares fit line (``scipy.linregress``)
recomputed here from the cached ``pw_dist`` / ``pw_corr``; mixed pairs are not
drawn. Test p-values come from the cache; this layer only Holm-adjusts each
panel's two. Label / title / caveat text lives centrally in
``figures_spec.py``; these functions pull it from the passed ``spec``.

``render_sliding_corr`` draws the stacked standalone ``{ch}_sliding_corr``
figure (experiments that set ``sliding_corr_window_minutes``).
"""
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import Patch
from scipy.stats import linregress

from common.stats import holm_correction
from plots._base import (
    PLOT_PARAMS,
    SUBSET_LINE_COLORS,
    clean_axes,
    draw_lines_with_mean,
    draw_stim_spans,
    legend_text,
    set_time_span,
    title_of,
    xlabel_of,
    ylabel_of,
)

NAME = "correlation_distance"

# Sliding-correlation panels, top to bottom: (cached pair set, line colors)
SLIDING_PANELS = (("all", "all"), ("RR", "responders"), ("WW", "weak_responders"))

PAIR_CLASS_COLORS = {
    "RR": PLOT_PARAMS["rr_color"],   # blue — both responders
    "WW": "#7f7f7f",                 # gray — both weak responders
}
# Fit lines: the gray cloud takes a black line
PAIR_FIT_COLORS = {
    "RR": PLOT_PARAMS["rr_color"],
    "WW": PLOT_PARAMS["corr_fit_color"],
}
PAIR_CLASS_LABEL = {
    "RR": "Responders",
    "WW": "Weak responders",
}
# Scatter alpha of each cloud; a cloud of fewer than SPARSE_PAIRS pairs is
# drawn darker and larger so it reads over the other
PAIR_CLASS_ALPHA = {"RR": 0.30, "WW": 0.20}
SPARSE_PAIRS = 500
SPARSE_ALPHA = 0.6
SPARSE_SIZE = 5


# =============================================================================
# Small label helpers
# =============================================================================
def _fmt_p(p):
    """Compact p-value string for a legend (sci-notation below 1e-3)."""
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.2g}"


def _p_line_label(base, stat, p_adj):
    """``base`` plus the line's p, and its Holm-adjusted p when the panel has
    two tests; the legend title (``spec.legend["test"]``) names the test."""
    if stat is None or not np.isfinite(stat.get("p_value", np.nan)):
        return base
    if p_adj is None or not np.isfinite(p_adj):
        return f"{base} (p = {_fmt_p(stat['p_value'])})"
    return f"{base} (p = {_fmt_p(stat['p_value'])}, Holm p = {_fmt_p(p_adj)})"


def _untested_label(base, n_cells):
    """Legend text for a subset without a test: no cells, or too few."""
    if n_cells == 0:
        return f"{base}: none"
    if n_cells is None:
        return f"{base}: too few cells to test"
    return f"{base}: {n_cells} cell{'' if n_cells == 1 else 's'}, too few to test"


def _holm_pair(stat_rr, stat_ww):
    """Holm-adjusted p of a panel's two tests (responders, weak responders), one
    family. With fewer than two tests (None or NaN p) nothing is adjusted and
    both come back NaN."""
    p = np.array([np.nan if s is None else s.get("p_value", np.nan)
                  for s in (stat_rr, stat_ww)], dtype=float)
    if np.isfinite(p).sum() < 2:
        return np.nan, np.nan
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
                          tests=None, n_cells=None):
    """Scatter pairwise (distance, correlation) of the responders' pairs (blue)
    and the weak responders' pairs (gray), each with its fit line.

    ``tests`` maps "RR" / "WW" to ``(stat, p_adj)``; ``stat`` None means
    untested (points only, legend entry from ``n_cells``). Without pair
    classes one fit runs over every pair. Returns True if anything was drawn.
    """
    if not pair_classes or not any(np.asarray(m).any() for m in pair_classes.values()):
        return _fit_and_plot_subset(
            ax,
            pw_dist, pw_corr,
            color=PLOT_PARAMS["corr_fit_color"],
            label_prefix="All pairs",
        )
    tests = tests or {}
    n_cells = n_cells or {}
    masks = {k: np.asarray(pair_classes[k], dtype=bool) for k in ("RR", "WW")}
    valid = ~np.isnan(pw_dist) & ~np.isnan(pw_corr)
    drew_any = False
    # Clouds, the larger first so the smaller stays visible on top; points the
    # size of the split-violin dots
    for key in sorted(masks, key=lambda k: -int((masks[k] & valid).sum())):
        m = masks[key] & valid
        if m.any():
            sparse = int(m.sum()) < SPARSE_PAIRS
            ax.scatter(
                pw_dist[m], pw_corr[m],
                color=PAIR_CLASS_COLORS[key],
                alpha=SPARSE_ALPHA if sparse else PAIR_CLASS_ALPHA[key],
                s=SPARSE_SIZE if sparse else 2,
                edgecolors="none", zorder=1, rasterized=True,
            )
            drew_any = True
    # Fit lines over the clouds, the responders' on top with a white halo
    for key in ("RR", "WW"):
        stat, p_adj = tests.get(key, (None, None))
        if stat is None:
            ax.plot([], [], linestyle="none", marker="o", markersize=3,
                    color=PAIR_CLASS_COLORS[key],
                    label=_untested_label(PAIR_CLASS_LABEL[key], n_cells.get(key)))
            continue
        drew_any |= _fit_and_plot_subset(
            ax,
            pw_dist[masks[key]], pw_corr[masks[key]],
            color=PAIR_FIT_COLORS[key],
            label_prefix=PAIR_CLASS_LABEL[key],
            legend_label=_p_line_label(PAIR_CLASS_LABEL[key], stat, p_adj),
            draw_scatter=False,
            outline=key == "RR",
            line_zorder=4 if key == "RR" else 3,
        )
    return drew_any


# =============================================================================
# Render functions (one figure each)
# =============================================================================
def render_corr_vs_dist_channel(ax, payload, spec, *, fill):
    """One per-chamber panel: pairwise Pearson r vs distance.

    ``payload`` carries this channel's cached ``pw_dist`` / ``pw_corr``,
    ``pair_classes``, the Mantel results ``mantel_rr`` / ``mantel_ww`` with
    their Holm-adjusted ``p_rr_holm`` / ``p_ww_holm``, and the cell counts
    ``n_responders`` / ``n_weak_responders``.
    """
    P = PLOT_PARAMS
    clean_axes(ax)

    pw_dist = np.asarray(payload["pw_dist"], dtype=float)
    pw_corr = np.asarray(payload["pw_corr"], dtype=float)

    # Cached per-cell Mantel results → the legend's p-values
    stats = {}
    for key in ("RR", "WW"):
        m = payload.get(f"mantel_{key.lower()}")
        stats[key] = ({"p_value": m.get("p_value")}
                      if (m and not m.get("insufficient")) else None)

    drew_any = _scatter_corr_vs_dist(
        ax, pw_dist, pw_corr,
        pair_classes=payload.get("pair_classes"),
        tests={"RR": (stats["RR"], payload.get("p_rr_holm")),
               "WW": (stats["WW"], payload.get("p_ww_holm"))},
        n_cells={"RR": payload.get("n_responders"),
                 "WW": payload.get("n_weak_responders")},
    )
    tested = any(s is not None and np.isfinite(s["p_value"]) for s in stats.values())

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

    ``payload`` carries the concatenated ``pw_dist`` / ``pw_corr`` /
    ``pair_classes``, the replicate-level t-tests ``p_rr`` / ``p_ww``
    (per-channel Mantel r vs 0) and their Holm-adjusted ``p_rr_holm`` /
    ``p_ww_holm``.
    """
    P = PLOT_PARAMS
    clean_axes(ax)

    p_rr = payload.get("p_rr")
    p_ww = payload.get("p_ww")
    tested = any(s is not None and np.isfinite(s.get("p_value", np.nan))
                 for s in (p_rr, p_ww))

    _scatter_corr_vs_dist(
        ax,
        np.asarray(payload["pw_dist"], dtype=float),
        np.asarray(payload["pw_corr"], dtype=float),
        pair_classes=payload.get("pair_classes"),
        tests={"RR": (p_rr, payload.get("p_rr_holm")),
               "WW": (p_ww, payload.get("p_ww_holm"))},
    )

    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    _comma_thousands_xaxis(ax)
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])

    title = legend_text(spec, "test", fill) if tested else ""
    _legend_with_band(ax, spec, fill, loc="lower right", title=title or None,
                      title_fontsize=P["legend_fontsize"], alignment="left");


def render_sliding_corr(axes, payload, spec, *, fill):
    """Stacked panels (all, RR, WW pairs): sliding-window Pearson r at each
    window center. Thin lines are the cached random draw of pairs; the mean
    and ±1 s.e.m. band use every pair."""
    P = PLOT_PARAMS
    x = payload["centers"]
    for ax, (key, colors) in zip(axes, SLIDING_PANELS):
        clean_axes(ax)
        sub = payload["subsets"][key]
        line_color, mean_color = SUBSET_LINE_COLORS[colors]
        if sub["n_pairs"]:
            draw_lines_with_mean(
                ax, x, sub["lines"], sub["mean"], sub["sem"],
                line_color=line_color, mean_color=mean_color,
                line_alpha=P["pair_line_alpha"],
                mean_label=legend_text(spec, "mean", fill),
                band_label=legend_text(spec, "sem", fill),
            )
        draw_stim_spans(ax, payload["spans"], payload["stim_label"],
                        P["stim_color"], alpha=0.18)
        ax.axhline(0, color="gray", lw=1.0, ls="--", alpha=0.5, zorder=0)
        set_time_span(ax, *payload["xlim"])    # the recording, not the centers
        ax.set_ylim(*P["sliding_corr_ylim"])
        ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
        ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
        ax.set_title(
            title_of(spec, dict(fill, group=legend_text(spec, key, fill),
                                n_cells=sub["n_cells"], n_pairs=sub["n_pairs"])),
            fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
        ax.legend(fontsize=P["legend_fontsize"], loc="lower right");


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

    # ------------------------------------------------------------------ sliding
    for ch, d in (data.get("sliding") or {}).items():
        n_fr = d["frames_per_window"]
        yield (
            "sliding_corr", d,
            {"exp_name": exp_name, "ch": ch, "window_min": d["window_min"],
             "step_min": d["step_min"],
             "frames_per_window": f"{n_fr.min()}–{n_fr.max()}"},
        )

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
        p_rr_holm, p_ww_holm = _holm_pair(tested["RR"], tested["WW"])
        n_resp = entry.get("n_responders")
        yield (
            "corr_vs_dist_channel_pearson",
            {
                "pw_dist": entry["pw_dist"],
                "pw_corr": entry["pw_corr"],
                "pair_classes": entry.get("pair_classes"),
                "mantel_rr": mantel["RR"],
                "mantel_ww": mantel["WW"],
                "p_rr_holm": p_rr_holm,
                "p_ww_holm": p_ww_holm,
                "n_responders": n_resp,
                "n_weak_responders": None if n_resp is None else entry["n_cells"] - n_resp,
            },
            {
                "exp_name": exp_name,
                "ch": entry["ch"],
                "n_cells": entry["n_cells"],
                "chamber": entry["chamber"],
                "window_label": window_label,
                "caveat": meta["caveat_per_channel"],
                "n_perm": next((m["n_perm"] for m in tested.values() if m), None),
            },
        )

    # ------------------------------------------------------------------ combined
    # Pool the wells
    if not ok or chambers:
        return
    all_dist, all_corr = [], []
    all_classes = {"RR": [], "WW": [], "RW": []}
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
    p_rr_holm, p_ww_holm = _holm_pair(cm["p_rr"], cm["p_ww"])
    yield (
        "corr_vs_dist_combined_pearson",
        {
            "pw_dist": np.concatenate(all_dist),
            "pw_corr": np.concatenate(all_corr),
            "pair_classes": merged_classes,
            "p_rr": cm["p_rr"],
            "p_ww": cm["p_ww"],
            "p_rr_holm": p_rr_holm,
            "p_ww_holm": p_ww_holm,
        },
        {
            "exp_name": exp_name,
            "window_label": window_label,
            "caveat": meta["caveat_combined"],
            "n_chambers": len(ok),
        },
    )
