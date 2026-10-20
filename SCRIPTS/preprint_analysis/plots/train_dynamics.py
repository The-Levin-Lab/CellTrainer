"""Render functions for the cadence-matched train-dynamics figures.

Reads ``analysis_cache/<exp>/train_dynamics.pkl`` (written by
``analyze_train_dynamics.py``). Every figure is single-axis:

  * train means per measure (height, width and their net trend scores), drawn
    by ``plots.response_violins.render_train_means`` (the Figure 6D renderer)
    with error bars and, for the net trend scores, the no-trend line;
  * ``render_pulse_profile`` — height per pulse, grouped by train with the
    rests shaded; one line per well, or the mean across wells;
  * ``render_within_train_curves`` — height / pulse 1 of the train against
    pulse number, one curve per train, with the curve-shape test's stars at
    each curve's end.

Every figure is made for all cells and for responders only (file suffix
``_responders``).
"""
import numpy as np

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
    """'Train t' over each group of pulses and a shaded, labelled rest between trains."""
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
                    ha="center", va="top", fontsize=P["tick_fontsize"],
                    color=P["rest_label_color"], style="italic")
    ax.set_xticks(pulse_x)
    ax.set_xticklabels([str(i % n_per_train + 1) for i in range(len(pulse_x))])


def render_pulse_profile(ax, payload, spec, *, fill):
    """Height per pulse, grouped by train, one line per row of ``payload["means"]``.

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
                markeredgecolor="#222222", markeredgewidth=0.5,
                capsize=P["errorbar_capsize"] - 1, elinewidth=P["errorbar_lw"],
                label=(legend_text(spec, "line", dict(fill, rep_num=li + 1))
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
            markeredgecolor="#222222", markeredgewidth=0.5,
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
                payload = {
                    "chan_train_means": s["means"], "train_p": s["p_diff"],
                    "sems": s["sems"], "diffs": s["diffs"],
                }
                if s["chance"] is not None:
                    payload.update(chance=s["chance"], p_chance=s["p_chance"])
                yield (f"train_dyn_{measure}", payload, dict(fill))

        p = b["pulses"]
        yield (
            "train_dyn_pulse_wells",
            {"means": p["well_means"], "errs": p["well_sems"], "n_per_train": k,
             "n_cells": b["n_cells"], "spans": data["spans"]},
            dict(fill),
        )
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
