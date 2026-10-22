"""Render functions for the cadence-matched train-dynamics figures.

Reads ``analysis_cache/<exp>/train_dynamics.pkl`` (written by
``analyze_train_dynamics.py``). Every figure is single-axis:

  * train means per measure (height, width, their net trend scores, the
    number of pulses per train that return to baseline, and the anticipation
    score of the rest after each train), drawn
    by ``plots.response_violins.render_train_means`` (the preprint-v1
    Figure 6D renderer) with error bars and, for the net trend scores and
    anticipation, the no-effect line;
  * ``render_train_superplot`` — the same train means over the per-cell
    values they summarize: a violin of every cell per train, each cell as a
    dot in its well's color, and each well's mean joined across trains;
  * ``render_train_bars`` — the same train means as one bar per well,
    grouped by train;
  * ``render_returns_stack`` — the share of each well's cells whose pulses
    returned to baseline 5, 4 or at most 3 times per train, one stacked bar
    per well, grouped by train;
  * ``render_pulse_profile`` — height (or width) per pulse, grouped by train
    with the rests shaded; one line per well, or the mean across wells;
  * ``render_within_train_curves`` — height / pulse 1 of the train against
    pulse number, one curve per train, with the curve-shape test's stars at
    each curve's end.

Every figure is made for all cells and for responders only (file suffix
``_responders``). Stars and brackets on the train means mark p-values
Holm-adjusted across the tests each panel draws (``common.stats.holm_panel``).
"""
import numpy as np
from matplotlib.patches import Patch

from common.stats import holm_panel
from plots.response_violins import draw_chance_stars, draw_train_bracket
from plots._base import (
    PLOT_PARAMS,
    clean_axes,
    legend_text,
    sig_stars,
    title_of,
    xlabel_of,
    ylabel_of,
)

NAME = "train_dynamics"

# (cache key, file suffix, display label)
CELL_SETS = [
    ("all", "", "All cells"),
    ("responders", "_responders", "Responders-only"),
]

# Train means also drawn over their per-cell values
SUPERPLOT_MEASURES = ("height", "width", "returns", "anticipation")
# Train means also drawn as grouped bars, one per well (discrete per-cell scores)
BAR_MEASURES = ("net_height", "net_width")

# Returns-per-train bins, top to bottom of the stacked bars: (pulses that
# did NOT return, low, high), label
RETURNS_BINS = [(0, 0, "5/5"), (1, 1, "4/5"), (2, 5, "≤3/5")]

# Train-group geometry in the per-pulse plots
_REST_PAD = 0.45        # x distance of the rest shading from the nearest pulse
_HEADROOM = 0.10        # fraction of the y-span added above for the train labels

# Curve-end star labels in the within-train plots
_STAR_DX = 0.2          # x distance of a train's label past its last pulse
_STAR_X_ROOM = 0.55     # x room right of the last pulse for the labels
_STAR_MIN_GAP = 0.05    # min vertical gap between labels, fraction of the data span


def _pulse_x(n_pulses, n_per_train):
    """x position of each pulse, with an extra gap between trains."""
    idx = np.arange(n_pulses)
    return idx + (idx // n_per_train) * PLOT_PARAMS["train_gap"]


def _draw_train_groups(ax, pulse_x, n_per_train):
    """'Train t' over each group of pulses and a shaded, labeled rest between trains."""
    P = PLOT_PARAMS
    n_trains = len(pulse_x) // n_per_train
    for t in range(n_trains):
        grp = pulse_x[t * n_per_train:(t + 1) * n_per_train]
        ax.text(grp.mean(), 0.97, f"Train {t + 1}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=P["axis_label_fontsize"],
                fontweight=P["title_fontweight"])
        if t:
            lo, hi = pulse_x[t * n_per_train - 1] + _REST_PAD, grp[0] - _REST_PAD
            ax.axvspan(lo, hi, color=P["rest_color"], linewidth=0, zorder=0)
            ax.text((lo + hi) / 2, 0.97, "rest", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=P["rest_label_fontsize"],
                    color=P["rest_label_color"], style="italic")
    ax.set_xticks(pulse_x)
    ax.set_xticklabels([str(i % n_per_train + 1) for i in range(len(pulse_x))])


def render_pulse_profile(ax, payload, spec, *, fill):
    """Height or width per pulse, grouped by train, one line per row of ``payload["means"]``.

    ``means`` / ``errs`` are ``(n_lines, n_pulses)``: one row per well (green
    replicate ramp) or a single row for the mean across wells. A dotted line
    joins the last pulse of each train to the first pulse of the next, across
    the rest.
    """
    P = PLOT_PARAMS
    clean_axes(ax)
    means = np.atleast_2d(payload["means"])
    errs = np.atleast_2d(payload["errs"])
    k = payload["n_per_train"]
    n_lines, n_pulses = means.shape
    x = _pulse_x(n_pulses, k)
    colors = P["replicate_greens"] if n_lines > 1 else [P["pooled_mean_color"]]
    for li in range(n_lines):
        color = colors[li % len(colors)]
        for t in range(n_pulses // k):
            sl = slice(t * k, (t + 1) * k)
            ax.errorbar(
                x[sl], means[li, sl], yerr=errs[li, sl], color=color,
                linewidth=P["profile_lw"], marker="D",
                markersize=P["profile_markersize"],
                markeredgecolor="#222222", markeredgewidth=1.0,
                capsize=P["errorbar_capsize"] - 1, elinewidth=P["errorbar_lw"],
                label=(legend_text(spec, "line", dict(fill, rep_num=li + 1,
                                                      rep_letter=chr(ord("A") + li)))
                       if t == 0 else None),
            )
            if t:
                a, b = t * k - 1, t * k
                ax.plot(x[[a, b]], means[li, [a, b]], color=color,
                        linewidth=P["profile_lw"], linestyle=":", zorder=1)
    _draw_train_groups(ax, x, k)
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + (y1 - y0) * _HEADROOM)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=P["legend_fontsize"], loc="lower right");


def render_train_superplot(ax, payload, spec, *, fill):
    """Train means as a SuperPlot: per-cell values behind the per-well means.

    ``cell_values`` holds one ``(n_cells, n_trains)`` array per well. Each
    train gets a gray violin of every cell, the cells as dots in their well's
    color, and each well's mean as a large marker joined across trains. The
    first→last bracket is the replicate-level test (``train_p``) and, with a
    ``chance`` level, a dashed line marks it and a star over a train its
    ``p_chance``, as in ``render_train_means``.
    """
    P = PLOT_PARAMS
    clean_axes(ax)
    wells = [np.asarray(v, dtype=float) for v in payload["cell_values"]]
    n_tr = wells[0].shape[1]
    train_x = np.arange(n_tr)
    colors = P["replicate_greens"]
    rng = np.random.default_rng(0)
    for t in train_x:
        pooled = np.concatenate([w[:, t] for w in wells])
        pooled = pooled[np.isfinite(pooled)]
        if np.ptp(pooled) > 0:
            body = ax.violinplot(pooled, positions=[t], widths=P["superplot_violin_width"],
                                 showextrema=False)["bodies"][0]
            body.set_facecolor(P["superplot_violin_color"])
            body.set_edgecolor("none")
            body.set_alpha(1.0)
            body.set_zorder(0)
    for wi, w in enumerate(wells):
        color = colors[wi % len(colors)]
        for t in train_x:
            y = w[:, t][np.isfinite(w[:, t])]
            jit = rng.uniform(-1, 1, y.size) * P["superplot_jitter"]
            ax.scatter(t + jit, y, s=P["superplot_dot_size"], color=color,
                       alpha=P["superplot_dot_alpha"], linewidths=0, zorder=1,
                       rasterized=True)
    means = np.asarray(payload["chan_train_means"], dtype=float)
    for wi, row in enumerate(means):
        ax.plot(train_x, row, color=colors[wi % len(colors)],
                linewidth=P["profile_lw"], marker="D",
                markersize=P["superplot_mean_markersize"],
                markeredgecolor="#222222", markeredgewidth=1.0, zorder=3,
                label=legend_text(spec, "rep", dict(fill, rep_num=wi + 1,
                                                    rep_letter=chr(ord("A") + wi))))
    chance = payload.get("chance")
    if chance is not None:
        ax.axhline(chance, color=P["chance_color"], linestyle="--", linewidth=1.0,
                   label=legend_text(spec, "chance", fill), zorder=0.5)
    ax.set_xticks(train_x)
    ax.set_xticklabels([f"Train {t + 1}" for t in range(n_tr)])
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    # Stars sit over the train's highest cell
    tops = np.nanmax(np.vstack([w for w in wells]), axis=0)
    star_top = draw_chance_stars(ax, tops, payload.get("p_chance"))
    draw_train_bracket(ax, train_x, payload["train_p"], star_top=star_top)
    ax.legend(fontsize=P["legend_fontsize"], loc="best");


def render_train_bars(ax, payload, spec, *, fill):
    """Train means as grouped bars: per train, one bar per well (mean ± SEM
    over its cells) in the replicate colors. With a ``chance`` level a
    dashed line marks it and a star over a train its ``p_chance``; the
    first→last bracket is the replicate-level test (``train_p``), as in
    ``render_train_means``.
    """
    P = PLOT_PARAMS
    clean_axes(ax)
    means = np.asarray(payload["chan_train_means"], dtype=float)
    sems = np.asarray(payload["sems"], dtype=float)
    n_wells, n_tr = means.shape
    train_x = np.arange(n_tr)
    colors = P["replicate_greens"]
    width = P["train_bar_group_width"] / n_wells
    for wi in range(n_wells):
        ax.bar(train_x + (wi - (n_wells - 1) / 2) * width, means[wi], width=width,
               yerr=sems[wi], color=colors[wi % len(colors)], edgecolor="#222222",
               linewidth=1.0, zorder=2,
               error_kw=dict(ecolor="#222222", elinewidth=P["errorbar_lw"],
                             capsize=P["errorbar_capsize"] - 1),
               label=legend_text(spec, "rep", dict(fill, rep_num=wi + 1,
                                                    rep_letter=chr(ord("A") + wi))))
    chance = payload.get("chance")
    if chance is not None:
        ax.axhline(chance, color=P["chance_color"], linestyle="--", linewidth=1.0,
                   label=legend_text(spec, "chance", fill), zorder=1)
    ax.set_xticks(train_x)
    ax.set_xticklabels([f"Train {t + 1}" for t in range(n_tr)])
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    # Stars clear of the train's tallest bar (or its error bar)
    tops = np.nanmax(np.maximum(means + sems, 0), axis=0)
    star_top = draw_chance_stars(ax, tops, payload.get("p_chance"))
    draw_train_bracket(ax, train_x, payload["train_p"], star_top=star_top)
    ax.legend(fontsize=P["legend_fontsize"], loc="best");


def returns_shares(cell_values, n_per_train):
    """``(n_wells, n_bins, n_trains)`` share of each well's cells per returns
    bin (``RETURNS_BINS``)."""
    shares = []
    for v in cell_values:
        v = np.asarray(v, dtype=float)
        ok = np.isfinite(v)
        rows = [(v >= n_per_train - hi) & (v <= n_per_train - lo) & ok
                for lo, hi, _ in RETURNS_BINS]
        shares.append(np.array([r.sum(axis=0) for r in rows]) / ok.sum(axis=0))
    return np.array(shares)


def render_returns_stack(ax, payload, spec, *, fill):
    """Returns to baseline as one stacked bar per well, grouped by train: the
    share of the well's cells whose pulses returned 5, 4 or at most 3 times.
    Each bar is labeled with its well's letter, the train number under the
    middle one; the bands are keyed above the bars. The first→last bracket is
    the replicate-level test on the mean returns (``train_p``)."""
    P = PLOT_PARAMS
    clean_axes(ax)
    shares = returns_shares(payload["cell_values"], payload["n_per_train"]) * 100
    n_wells, _, n_tr = shares.shape
    train_x = np.arange(n_tr)
    slot = P["train_bar_group_width"] / n_wells
    dx = (np.arange(n_wells) - (n_wells - 1) / 2) * slot
    for wi in range(n_wells):
        bottom = np.zeros(n_tr)
        for color, row in zip(P["returns_bin_colors"], shares[wi]):
            ax.bar(train_x + dx[wi], row, bottom=bottom,
                   width=slot * P["returns_bar_width"], color=color,
                   edgecolor="white", linewidth=1.0, zorder=2)
            bottom += row
    letters = [chr(ord("A") + wi) for wi in range(n_wells)]
    ax.set_xticks((train_x[:, None] + dx[None, :]).ravel())
    ax.set_xticklabels([f"{letters[wi]}\n{t + 1}" if wi == n_wells // 2 else letters[wi]
                        for t in train_x for wi in range(n_wells)])
    ax.tick_params(axis="x", length=0)
    # The band key sits in the headroom above 100 %, off the scale
    ax.set_ylim(0, 100 + P["returns_key_headroom"])
    ax.set_yticks(np.arange(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100)
    key = [Patch(facecolor=color, edgecolor=P["returns_key_edge_color"],
                 linewidth=0.5, label=label)
           for (_, _, label), color in zip(RETURNS_BINS, P["returns_bin_colors"])]
    ax.legend(handles=key, loc="upper center", ncols=len(key), frameon=False,
              fontsize=P["legend_fontsize"], handlelength=0.9, handleheight=0.9,
              handletextpad=0.3, columnspacing=0.8, borderaxespad=0.0);
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    draw_train_bracket(ax, train_x, payload["train_p"])


def render_within_train_curves(ax, payload, spec, *, fill):
    """Height / pulse 1 of the train against pulse number, one curve per train.

    ``ratio_mean`` / ``ratio_sem`` are ``(n_trains, K)`` (mean ± SEM across
    wells). When ``payload["shape_p"]`` is given, each curve ends in its
    curve-shape test's stars (significant trains only, no "ns"); labels closer
    than ``_STAR_MIN_GAP`` of the data
    span are pushed apart, keeping the trains' order. The gap comes from the
    data, not the axis limits, so a mosaic can share y-limits afterwards.
    """
    P = PLOT_PARAMS
    clean_axes(ax)
    m_all = np.asarray(payload["ratio_mean"], dtype=float)
    se_all = np.asarray(payload["ratio_sem"], dtype=float)
    n_trains, k = m_all.shape
    pulses = np.arange(1, k + 1)
    colors = P["train_colors"]
    for t in range(n_trains):
        x = pulses + (t - (n_trains - 1) / 2) * P["train_dodge"]
        ax.errorbar(
            x, m_all[t], yerr=se_all[t], color=colors[t % len(colors)],
            linewidth=P["profile_lw"], marker="o",
            markersize=P["profile_markersize"] + 1,
            markeredgecolor="#222222", markeredgewidth=1.0,
            capsize=P["errorbar_capsize"], elinewidth=P["errorbar_lw"],
            label=legend_text(spec, "train", dict(fill, train_num=t + 1)), zorder=3,
        )
    ax.axhline(1, color=P["chance_color"], linestyle="--", linewidth=1.0, zorder=1)
    ax.set_xticks(pulses)
    ax.set_xlim(right=k + _STAR_X_ROOM)
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])

    shape_p = payload.get("shape_p")
    if shape_p is not None:
        gap = (np.nanmax(m_all + se_all) - np.nanmin(m_all - se_all)) * _STAR_MIN_GAP
        placed = []
        sig = [t for t in range(n_trains)
               if shape_p[t] is not None and np.isfinite(shape_p[t]) and shape_p[t] < 0.05]
        for y, t in sorted((m_all[t, -1], t) for t in sig):
            y = max(y, placed[-1] + gap) if placed else y
            placed.append(y)
            ax.text(k + _STAR_DX, y, sig_stars(shape_p[t]),
                    color=colors[t % len(colors)], ha="left", va="center",
                    fontsize=P["chance_star_fontsize"],
                    fontweight=P["title_fontweight"])
    ax.legend(fontsize=P["legend_fontsize"], loc="upper left");


def iter_figures(blob, exp_name):
    """Yield ``(spec_key, payload, fill)`` for every train-dynamics figure.

    Replicate-level figures (train means, mean across wells, within-train
    curves) need >= 2 wells, the same guard as the response-violin train
    means; the per-well pulse profile is drawn for any well count.
    """
    data = blob["data"]
    k = data["n_per_train"]
    n_wells = len(data["channels"])
    for cells, suffix, label in CELL_SETS:
        b = data[cells]
        fill = {
            "exp_name": exp_name,
            "cells_label": label,
            "subset_suffix": suffix,
            "n_wells": n_wells,
        }
        if n_wells >= 2:
            for measure, s in b["train_means"].items():
                # Drawn p-values are Holm-adjusted within the panel; the raw
                # ones are kept for the captions
                p_chance, p_diff, n_tests = holm_panel(s["p_chance"], s["p_diff"])
                payload = {
                    "chan_train_means": s["means"], "train_p": p_diff,
                    "train_p_raw": s["p_diff"], "n_tests": n_tests,
                    "sems": s["sems"], "diffs": s["diffs"],
                }
                if s["chance"] is not None:
                    payload.update(chance=s["chance"], p_chance=p_chance,
                                   p_chance_raw=s["p_chance"])
                yield (f"train_dyn_{measure}", payload, dict(fill))
                if measure in SUPERPLOT_MEASURES:
                    yield (f"train_dyn_{measure}_cells",
                           dict(payload, cell_values=s["cell_values"], n_per_train=k),
                           dict(fill))
                if measure in BAR_MEASURES:
                    yield (f"train_dyn_{measure}_bars", payload, dict(fill))

        for spec_key, pk, metric in (("train_dyn_pulse_wells", "pulses", "height"),
                                     ("train_dyn_pulse_wells_width", "pulses_width", "width")):
            p = b[pk]
            yield (
                spec_key,
                {"means": p["well_means"], "errs": p["well_sems"], "n_per_train": k,
                 "n_cells": b["n_cells"], "spans": data["spans"], "metric": metric},
                dict(fill),
            )
        p = b["pulses"]
        if n_wells < 2:
            continue
        yield (
            "train_dyn_pulse_mean",
            {"means": p["mean"][None], "errs": p["sem"][None], "n_per_train": k,
             "n_cells": b["n_cells"]},
            dict(fill),
        )
        w = b["within_train"]
        # Responders are the test family (one test per train); the all-cells
        # curves are descriptive, so they carry no stars
        tested = cells == "responders"
        yield (
            "train_dyn_within_train",
            {"ratio_mean": w["ratio_mean"], "ratio_sem": w["ratio_sem"],
             "shape_p": w["shape_p"] if tested else None,
             "shape_mean": w["shape_mean"] if tested else None,
             "n_cells": b["n_cells"]},
            dict(fill),
        )
