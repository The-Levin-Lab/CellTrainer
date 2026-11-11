"""Render functions for the response-violin figure (reads analysis_cache/<exp>/response_violins.pkl).

Two standalone single-axis figures, ``pooled_response_violin_height_dff_responders``
and ``pooled_response_violin_height_dff_weak_responders``: an asymmetric
half-violin + notched boxplot + jittered (gray) scatter + mean markers of the
per-stimulus response height. A third,
``pooled_response_violin_height_dff_split`` (``render_split_violin``), puts
the weak responders' half-violin (gray, left) against the responders' (blue,
right), each with its cells as dots, plus the responders' median and mean,
grouped into trains on a log y-axis.

``render_train_means`` (per-replicate train-mean lines with a first→last
significance bracket) draws no violin figure; the train_dynamics figures use it.

``_draw_half_violin_with_box`` and ``_plot_replicate_train_means`` are ported
verbatim from the original ``response_violins.py``, retargeted from a
self-created figure onto the passed-in ``ax`` (the driver owns the figure and
saves it). Label/title/legend text lives centrally in ``figures_spec.py``; these
functions pull it from the passed ``spec``.
"""
import matplotlib.ticker as mticker
import numpy as np

from common.config import LEARNING_STIMS_PER_TRAIN
from plots._base import (
    PLOT_PARAMS,
    clean_axes,
    legend_text,
    sig_stars,
    title_of,
    xlabel_of,
    ylabel_of,
)

NAME = "response_violins"

# Asymmetric-violin geometry
_VIOLIN_BOX_OFFSET = 0.18
_VIOLIN_BOX_WIDTH = 0.18
_VIOLIN_SCATTER_JITTER = 0.045
# Split-violin geometry: full violin width (each half gets half), the
# responders' summary marks (x offset into their half, median tick width),
# and each half's dot band (x distance from the center)
_SPLIT_VIOLIN_WIDTH = 0.8
_SPLIT_SUMMARY_DX = 0.13
_SPLIT_MEDIAN_WIDTH = 0.22
_SPLIT_SCATTER_X = (0.03, 0.2)
_SPLIT_SCATTER_SIZE = 2
# Log-axis floor; heights at or below 0 cannot be placed on a log axis
_SPLIT_LOG_YMIN = 1e-4
_SPLIT_LOG_HEADROOM = 20


def render_violin(ax, payload, spec, *, fill):
    """Asymmetric half-violin + notched box + jittered scatter + means.

    ``payload`` supplies ``violin_data`` (ragged list of 1-D arrays) and the
    per-stim ``x_labels``. Ported from ``_draw_half_violin_with_box`` onto the
    passed ``ax``.
    """
    P = PLOT_PARAMS
    clean_axes(ax)

    violin_data = payload["violin_data"]
    x_label = payload["x_labels"]
    n_cat = len(violin_data)
    non_empty_idx = [i for i, v in enumerate(violin_data) if len(v) > 0]
    if not non_empty_idx:
        return

    box_x = [i - _VIOLIN_BOX_OFFSET for i in non_empty_idx]
    box_data = [np.asarray(violin_data[i]) for i in non_empty_idx]

    rng = np.random.default_rng(42)
    for col_idx, bx in zip(non_empty_idx, box_x):
        vd = np.asarray(violin_data[col_idx])
        xs = bx + rng.uniform(
            -_VIOLIN_SCATTER_JITTER, _VIOLIN_SCATTER_JITTER, size=len(vd)
        )
        ax.scatter(
            xs, vd,
            color=P["scatter_color"],
            alpha=P["scatter_alpha"],
            s=P["scatter_size"],
            zorder=2, linewidths=0, rasterized=True,
        )

    bp = ax.boxplot(
        box_data,
        positions=box_x,
        widths=_VIOLIN_BOX_WIDTH,
        notch=True,
        bootstrap=None,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(
            color=P["median_color"], linewidth=2.0
        ),
        boxprops=dict(
            facecolor=P["violin_face"],
            edgecolor=P["violin_edge"],
            linewidth=1.2,
        ),
        whiskerprops=dict(color=P["violin_edge"], linewidth=1.0),
        capprops=dict(color=P["violin_edge"], linewidth=1.0),
        zorder=3,
    )
    median_handles = bp.get("medians", [])
    for i, handle in enumerate(median_handles):
        handle.set_label(legend_text(spec, "median", fill) if i == 0 else None)

    vp = ax.violinplot(
        box_data,
        positions=non_empty_idx,
        showmedians=False,
        showextrema=False,
        showmeans=False,
    )
    for body, pos in zip(vp["bodies"], non_empty_idx):
        for path in body.get_paths():
            verts = path.vertices
            verts[verts[:, 0] < pos, 0] = pos
        body.set_facecolor(P["violin_face"])
        body.set_edgecolor(P["violin_edge"])
        body.set_alpha(0.85)
        body.set_zorder(3)

    means = [float(np.mean(v)) for v in box_data]
    ax.scatter(
        non_empty_idx, means,
        marker="_",
        color=P["mean_marker_color"],
        s=200, linewidths=2.5,
        zorder=6, label=legend_text(spec, "mean", fill),
    )

    ax.legend(fontsize=P["legend_fontsize_large"], loc="center right");

    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    ax.set_xticks(range(n_cat))
    ax.set_xticklabels([str(lbl) for lbl in x_label], fontsize=9)
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])


def _draw_half_violins(ax, data, positions, *, side, face, edge, label,
                       alpha=0.85, log_y=False):
    """Half-violins of ``data`` at ``positions``, clipped to the ``side``
    ("left" / "right") of each position; only the first body is labeled.
    With ``log_y`` the density is estimated on log10 of the (positive) data
    and mapped back, for a log y-axis."""
    vp = ax.violinplot(
        [np.log10(d) for d in data] if log_y else data,
        positions=positions,
        widths=_SPLIT_VIOLIN_WIDTH,
        showmedians=False,
        showextrema=False,
        showmeans=False,
    )
    for i, (body, pos) in enumerate(zip(vp["bodies"], positions)):
        for path in body.get_paths():
            verts = path.vertices
            if side == "left":
                verts[verts[:, 0] > pos, 0] = pos
            else:
                verts[verts[:, 0] < pos, 0] = pos
            if log_y:
                verts[:, 1] = 10.0 ** verts[:, 1]
        body.set_facecolor(face)
        body.set_edgecolor(edge)
        body.set_alpha(alpha)
        body.set_zorder(2)
        body.set_label(label if i == 0 else None)


def render_split_violin(ax, payload, spec, *, fill):
    """Split violin per stimulus: weak responders left (gray), responders
    right, each half with its cells as jittered dots, and on the responders'
    half their median (black tick) and mean (diamond, joined within each train).

    ``payload`` supplies ``violin_data_weak_responders`` and
    ``violin_data_responders`` (ragged lists of 1-D arrays) and the per-stim
    ``x_labels``. With
    ``payload["n_per_train"]`` the stimuli are grouped into trains, with the
    rests shaded as in the train-dynamics figures. With ``payload["log_y"]``
    the y-axis is logarithmic and everything drawn uses only heights > 0.
    """
    # Deferred: plots.train_dynamics imports this module
    from plots.train_dynamics import _draw_train_groups, _pulse_x

    P = PLOT_PARAMS
    clean_axes(ax)

    weak_resp_data = payload["violin_data_weak_responders"]
    resp_data = payload["violin_data_responders"]
    x_label = payload["x_labels"]
    n_cat = len(weak_resp_data)
    log_y = payload.get("log_y", False)
    k = payload.get("n_per_train")
    grouped = bool(k) and n_cat > k and n_cat % k == 0
    xs = _pulse_x(n_cat, k) if grouped else np.arange(n_cat, dtype=float)

    def _shown(v):
        v = np.asarray(v)
        return v[v > 0] if log_y else v

    weak_resp_idx = [i for i, v in enumerate(weak_resp_data) if len(_shown(v)) > 0]
    resp_idx = [i for i, v in enumerate(resp_data) if len(_shown(v)) > 0]
    if not weak_resp_idx and not resp_idx:
        return

    rng = np.random.default_rng(42)
    if weak_resp_idx:
        _draw_half_violins(
            ax, [_shown(weak_resp_data[i]) for i in weak_resp_idx], xs[weak_resp_idx],
            side="left", face=P["split_weak_resp_violin"], edge="none", alpha=1.0,
            label=legend_text(spec, "weak_responders", fill), log_y=log_y,
        )
    for i in weak_resp_idx:
        vd = _shown(weak_resp_data[i])
        ax.scatter(
            xs[i] - rng.uniform(*_SPLIT_SCATTER_X, size=len(vd)), vd,
            color=P["split_weak_resp_dot"], alpha=P["superplot_dot_alpha"],
            s=_SPLIT_SCATTER_SIZE, zorder=2.5, linewidths=0, rasterized=True,
        )
    if resp_idx:
        resp_shown = [_shown(resp_data[i]) for i in resp_idx]
        _draw_half_violins(
            ax, resp_shown, xs[resp_idx], side="right",
            face=P["split_resp_violin"], edge="none", alpha=1.0,
            label=legend_text(spec, "responders", fill), log_y=log_y,
        )
        for i, vd in zip(resp_idx, resp_shown):
            ax.scatter(
                xs[i] + rng.uniform(*_SPLIT_SCATTER_X, size=len(vd)), vd,
                color=P["split_resp_dot"], alpha=P["superplot_dot_alpha"],
                s=_SPLIT_SCATTER_SIZE, zorder=2.5, linewidths=0, rasterized=True,
            )

        # Summary marks sit on the responders' half
        rx = xs[resp_idx] + _SPLIT_SUMMARY_DX
        ax.hlines(
            [float(np.median(v)) for v in resp_shown],
            rx - _SPLIT_MEDIAN_WIDTH / 2, rx + _SPLIT_MEDIAN_WIDTH / 2,
            color="#222222", linewidth=1.2, zorder=5,
            label=legend_text(spec, "median", fill),
        )
        means = np.array([float(np.mean(v)) for v in resp_shown])
        train_of = (np.asarray(resp_idx) // k) if grouped else np.zeros(len(rx), int)
        for t in np.unique(train_of):
            sel = train_of == t
            ax.plot(rx[sel], means[sel], color=P["split_mean_color"],
                    linewidth=P["profile_lw"] - 0.4, zorder=5.5)
        ax.plot(
            rx, means, linestyle="none", marker="D",
            markersize=P["profile_markersize"] + 1,
            markerfacecolor=P["split_mean_color"],
            markeredgecolor="#222222", markeredgewidth=1.0, zorder=6,
            label=legend_text(spec, "mean", fill),
        )

    if log_y:
        # Violin bodies were added in log10 units, so their data limits are
        # stale; set the range from the data, with headroom for the train
        # labels and the legend
        y_max = max(_shown(data[i]).max() for data, idx in
                    ((weak_resp_data, weak_resp_idx), (resp_data, resp_idx))
                    for i in idx)
        ax.set_yscale("log")
        ax.set_ylim(_SPLIT_LOG_YMIN, y_max * _SPLIT_LOG_HEADROOM)
        # Decade ticks up to the data, none in the label headroom
        decades = 10.0 ** np.arange(np.log10(_SPLIT_LOG_YMIN), np.ceil(np.log10(y_max)))
        ax.set_yticks(decades)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())

    if grouped:
        _draw_train_groups(ax, xs, k)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(lbl) for lbl in x_label])
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)

    ax.legend(fontsize=P["legend_fontsize"], loc="upper center",
              bbox_to_anchor=(0.5, 0.90), ncols=4);

    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])


def render_train_means(ax, payload, spec, *, fill):
    """Per-replicate train-mean lines + first→last significance bracket.

    ``payload["chan_train_means"]`` has shape ``(n_channels, n_trains)`` — one
    green line per biological replicate across the stimulus trains, ramped
    dark→light. ``payload["train_p"]`` is the replicate-level one-sample t-test
    p-value for the first→last train change, annotated as a bracket spanning
    train 1 to train N. Ported verbatim from ``_plot_replicate_train_means``.

    Optional payload keys, used by the train_dynamics figures:

    * ``sems`` — ``(n_channels, n_trains)`` SEM over each replicate's cells,
      drawn as error bars with the replicates dodged sideways;
    * ``chance`` — a no-trend level drawn as a dashed line. With ``p_chance``
      (one p-value per train), a star marks each train whose per-replicate
      means differ from it at p < 0.05.

    Stars and bracket use the p-values as given; ``plots.train_dynamics``
    passes them Holm-adjusted within the panel.
    """
    P = PLOT_PARAMS
    clean_axes(ax)

    chan_means = np.asarray(payload["chan_train_means"], dtype=float)
    train_p = payload["train_p"]
    sems = payload.get("sems")
    chance = payload.get("chance")
    p_chance = payload.get("p_chance")
    n_ch, n_tr = chan_means.shape
    train_x = np.arange(n_tr)
    greens = P["replicate_greens"]
    for ci in range(n_ch):
        style = dict(
            color=greens[ci % len(greens)],
            linewidth=2.4, marker="D", markersize=9,
            markeredgecolor="#222222", markeredgewidth=1.0,
            label=legend_text(spec, "rep", dict(fill, rep_num=ci + 1,
                                                rep_letter=chr(ord("A") + ci))),
        )
        if sems is None:
            ax.plot(train_x, chan_means[ci], **style)
        else:
            dx = (ci - (n_ch - 1) / 2) * P["replicate_dodge"]
            ax.errorbar(
                train_x + dx, chan_means[ci], yerr=np.asarray(sems)[ci],
                capsize=P["errorbar_capsize"], elinewidth=P["errorbar_lw"],
                **style,
            )
    if chance is not None:
        ax.axhline(
            chance, color=P["chance_color"], linestyle="--", linewidth=1.0,
            label=legend_text(spec, "chance", fill), zorder=1,
        )
    ax.set_xticks(train_x)
    ax.set_xticklabels([f"Train {t + 1}" for t in range(n_tr)])
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])

    tops = chan_means if sems is None else chan_means + np.asarray(sems)
    star_top = draw_chance_stars(ax, np.nanmax(tops, axis=0), p_chance)
    draw_train_bracket(ax, train_x, train_p, star_top=star_top)
    ax.legend(fontsize=P["legend_fontsize"], loc="best");


def draw_chance_stars(ax, tops, p_chance):
    """Star over each train (x = train index) whose per-replicate means differ
    from chance, just above that train's ``tops`` (data y). Returns the highest
    star's y, or -inf when none is drawn."""
    P = PLOT_PARAMS
    y0, y1 = ax.get_ylim()
    span = (y1 - y0) or 1.0
    star_top = -np.inf
    if p_chance is not None:
        for t, p in enumerate(p_chance):
            if p < 0.05:
                star_y = tops[t] + span * 0.02
                ax.text(
                    t, star_y, sig_stars(p),
                    ha="center", va="bottom",
                    fontsize=P["chance_star_fontsize"],
                    fontweight=P["title_fontweight"],
                )
                star_top = max(star_top, star_y)
    return star_top


def draw_train_bracket(ax, train_x, train_p, *, star_top=-np.inf):
    """Significance bracket for the first→last train change (replicate level),
    clear of any star above (``star_top``, data y); drawn only when
    significant. Extends the y-limits to fit the bracket or the stars."""
    P = PLOT_PARAMS
    y0, y1 = ax.get_ylim()
    span = (y1 - y0) or 1.0
    if len(train_x) >= 2 and train_p is not None and np.isfinite(train_p) and train_p < 0.05:
        bar_y = max(y1 + span * 0.08, star_top + span * 0.3)
        tick = span * P["sig_bracket_tick"]
        ax.plot(
            [train_x[0], train_x[0], train_x[-1], train_x[-1]],
            [bar_y - tick, bar_y, bar_y, bar_y - tick],
            color="#222222", linewidth=P["sig_bracket_lw"],
        )
        ax.text(
            (train_x[0] + train_x[-1]) / 2.0, bar_y + span * 0.01,
            sig_stars(train_p),
            ha="center", va="bottom", fontsize=P["chance_star_fontsize"],
            fontweight=P["title_fontweight"],
        )
        ax.set_ylim(y0, bar_y + span * 0.22)
    elif np.isfinite(star_top):
        ax.set_ylim(y0, max(y1, star_top + span * 0.15))


def iter_figures(blob, exp_name):
    """Yield ``(spec_key, payload, fill)`` for the response-height violins:
    responders, weak responders, and the weak responders / responders split."""
    bundle = blob["data"]
    base_fill = {
        "exp_name": exp_name,
        "metric": "height",
        "y_label": bundle["y_label"],
        "n_total_cells": bundle["n_total_cells"],
        "n_channels": bundle["n_channels"],
        "n_total_responders": bundle["n_total_responders"],
    }
    for suffix in ("_responders", "_weak_responders"):
        fill = dict(base_fill, subset_suffix=suffix,
                    title_core=bundle[f"title_core{suffix}"])
        payload = {"violin_data": bundle[f"violin_data{suffix}"],
                   "x_labels": bundle["x_labels"]}
        yield ("response_violin", payload, fill)
    payload = {"violin_data_weak_responders": bundle["violin_data_weak_responders"],
               "violin_data_responders": bundle["violin_data_responders"],
               "x_labels": bundle["x_labels"],
               "n_per_train": LEARNING_STIMS_PER_TRAIN,
               "log_y": True}
    yield ("response_violin_split", payload,
           dict(base_fill, title_core=bundle["title_core"]))
