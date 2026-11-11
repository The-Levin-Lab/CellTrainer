"""Render-function contract + drivers shared by every ``plots/*`` module.

A render function draws ONE figure's content onto a passed-in ``Axes``, so the
SAME function serves both a standalone figure and a ``subplot_mosaic`` cell
(identical fontsizes).

    def render_xxx(ax, payload, spec, *, fill):
        ...                                         # ax.plot / set_title / ...

``payload`` is the cache slice the figure needs; ``spec`` is the ``FigureSpec``
(label/title/legend text templates, defined centrally in ``figures_spec.py``);
``fill`` is the dict of runtime values used to fill those templates (always
includes ``"exp_name"``, which also selects the output directory).

A spec whose ``nrows`` is not 1 is a stacked standalone figure (several panels
in one PNG): its render function gets the list of axes, top to bottom, in
place of ``ax``, and it cannot be a mosaic cell.
"""
import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import EXPERIMENTS
from common.io_paths import fig_path, save_fig
from style import PLOT_PARAMS, apply_style, typeset_figure, FIGSIZE_DEFAULT   

@dataclass(frozen=True)
class FigureSpec:
    id: str                       # filename-stem template, e.g. "{ch}_dff_raw{subset_suffix}"
    analysis: str                 # which analysis cache it reads ("dff", ...)
    render: Callable              # render_*(ax, payload, spec, *, fill)
    scope: str = "experiment"     # experiment | channel | channel_subset
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    suptitle: str = ""            # standalone-only figure suptitle (skipped in mosaics)
    legend: Optional[dict] = None  # legend label templates, e.g. {"mean": "Mean"}
    caveat: str = ""              # standalone-only footnote (e.g. inferential caveat)
    figsize: Optional[Tuple[float, float]] = None
    # Stacked panels of a standalone figure: a count, or the name of the
    # ``fill`` value holding it (e.g. one panel per chamber)
    nrows: Union[int, str] = 1


# =============================================================================
# Small shared drawing helpers
# =============================================================================
def clean_axes(ax):
    """Hide the top/right spines and their ticks (the locked house style)."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(top=False, right=False)


def draw_stim_spans(ax, spans, label, color, alpha=0.18):
    """Shade each cached ``(start_min, end_min)`` span; label only the first."""
    for idx, (start_m, end_m) in enumerate(spans):
        ax.axvspan(
            start_m, end_m,
            color=color, alpha=alpha, linewidth=0, zorder=0,
            label=label if idx == 0 else None,
        )


# (thin-line color, mean-line color) of a cell subset in the stacked trace and
# sliding-correlation figures: weak responders gray, responders blue, as in the
# split violin
SUBSET_LINE_COLORS = {
    "all": (PLOT_PARAMS["cell_color"], PLOT_PARAMS["mean_color"]),
    "responders": (PLOT_PARAMS["split_resp_dot"], PLOT_PARAMS["split_mean_color"]),
    "weak_responders": (PLOT_PARAMS["split_weak_resp_dot"], PLOT_PARAMS["mean_color"]),
}


def draw_lines_with_mean(ax, x, rows, mean, band, *, line_color, mean_color,
                         line_alpha, mean_label, band_label):
    """Thin lines (one per row of ``rows``) under their ``mean``, which gets a
    white halo, and the shaded ``mean`` ± ``band``."""
    P = PLOT_PARAMS
    ax.add_collection(LineCollection(
        [np.column_stack([x, row]) for row in rows], colors=line_color,
        linewidths=P["cell_lw"], alpha=line_alpha, zorder=1,
    ))
    ax.fill_between(x, mean - band, mean + band, color=mean_color,
                    alpha=P["band_alpha"], linewidth=0, zorder=2, label=band_label)
    ax.plot(x, mean, color=mean_color, linewidth=P["mean_lw"], zorder=3,
            label=mean_label,
            path_effects=[pe.Stroke(linewidth=P["mean_lw"] + P["mean_halo_lw"],
                                    foreground="white"), pe.Normal()])


def set_time_span(ax, lo, hi):
    """x-limits covering ``lo``..``hi`` at matplotlib's default 5% margin, so
    panels of different content line up on one recording span."""
    margin = 0.05 * (hi - lo)
    ax.set_xlim(lo - margin, hi + margin)


def chamber_letters(channels):
    """Chamber letter of each channel, as the figures print it: NRK channels
    end in their letter ("channel 1 A"), the wells of a multi-well experiment
    are lettered in channel order, and a lone well has none (None)."""
    if all(ch.split()[-1].isalpha() for ch in channels):
        return [ch.split()[-1] for ch in channels]
    if len(channels) == 1:
        return [None]
    return [chr(ord("A") + i) for i in range(len(channels))]


def sig_stars(p):
    """Significance label for a p-value: ``***`` / ``**`` / ``*`` / ``ns``.

    Returns ``"n/a"`` when ``p`` is missing or non-finite (e.g. only one
    biological replicate, so no replicate-level test was run).
    """
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _reserve_bottom(fig, frac):
    """Shrink the constrained-layout area to leave a bottom band (figure
    fraction ``frac``) for a footnote. No-op if the engine lacks rect support."""
    eng = fig.get_layout_engine()
    if eng is None:
        return
    try:
        eng.set(rect=(0.0, frac, 1.0, 1.0 - frac))
    except (TypeError, AttributeError, ValueError):
        pass


def fmt(template, fill):
    """Format a label template with ``fill``; an empty template returns ''."""
    return template.format(**fill) if template else ""


def title_of(spec, fill):
    return fmt(spec.title, fill)


def xlabel_of(spec, fill):
    return fmt(spec.xlabel, fill)


def ylabel_of(spec, fill):
    return fmt(spec.ylabel, fill)


def legend_text(spec, key, fill):
    """Formatted legend label for ``spec.legend[key]`` (empty if missing)."""
    if not spec.legend or key not in spec.legend:
        return ""
    return fmt(spec.legend[key], fill)


def exploratory(exp_name):
    """True when ``exp_name`` sets ``exploratory_figures`` in its config, i.e.
    renders figures beyond the mosaic panels."""
    return bool(EXPERIMENTS.get(exp_name, {}).get("exploratory_figures"))


# =============================================================================
# Drivers
# =============================================================================
def make_standalone(spec, payload, fill):
    """Render one figure type and save it as PNG: a single axis, or for a
    spec with ``nrows`` its stacked panels (the render function then gets the
    list of axes).

    Output goes to ``fig_path(fill["exp_name"], spec.id.format(**fill))``.
    """
    apply_style()
    stacked = spec.nrows != 1
    nrows = fill[spec.nrows] if isinstance(spec.nrows, str) else spec.nrows
    figsize = spec.figsize or FIGSIZE_DEFAULT
    if stacked and spec.figsize is None:
        figsize = (FIGSIZE_DEFAULT[0],
                   nrows * PLOT_PARAMS["stack_row_height"]
                   + PLOT_PARAMS["stack_extra_height"])
    fig, axes = plt.subplots(nrows, 1, figsize=figsize, dpi=PLOT_PARAMS["dpi"],
                             squeeze=False)
    axes = list(axes[:, 0])
    spec.render(axes if stacked else axes[0], payload, spec, fill=fill)

    for ax in axes:
        if ax.get_title():
            ax.title.set_wrap(True)
    if spec.suptitle:
        st = fig.suptitle(
            fmt(spec.suptitle, fill),
            fontsize=PLOT_PARAMS["suptitle_fontsize"], fontweight="bold",
        )
        st.set_wrap(True)
    if spec.caveat:
        _reserve_bottom(fig, 0.08)
        cv = fig.text(
            0.5, 0.012, fmt(spec.caveat, fill),
            ha="center", va="bottom",
            fontsize=PLOT_PARAMS["tick_fontsize"], color="#555555",
        )
        cv.set_wrap(True)
    typeset_figure(fig)
    stem = spec.id.format(**fill)
    save_fig(fig, fig_path(fill["exp_name"], stem), dpi=PLOT_PARAMS["dpi"])
    plt.close(fig)
    return stem
