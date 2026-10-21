"""Render function for the average-peak figure (reads average_peak.pkl).

For each DMSO experiment the responder cells' stim-#8 response segments — the
dF/F0 trace from the stimulus onset to 10 min later (the inter-stimulus
interval) — are pooled across channels, resampled onto a 0-10 min grid, and
drawn as the mean ± 3 SEM (``average_peak_responders_stim8``; cadence-thinned
experiments also get ``..._unthinned``, drawn over every frame).

The analysis layer caches the RAW stacked segments; the low-coverage tail clip
(``MIN_COVERAGE_FRAC``) and the mean ± SEM are applied HERE via
:func:`_mean_sem_clipped`. Label/title/legend text lives in ``figures_spec.py``;
the render function pulls it from the passed ``spec``.
"""
import matplotlib.patheffects as pe
import numpy as np

from plots._base import (
    PLOT_PARAMS,
    clean_axes,
    legend_text,
    title_of,
    xlabel_of,
    ylabel_of,
)

NAME = "average_peak"

MIN_COVERAGE_FRAC = 0.5


def _mean_sem_clipped(stacked, grid):
    """Mean ± SEM over pooled segments, dropping low-coverage tail grid points.

    The extreme tail grid points are covered by only a handful of segments, so
    their mean dives unrepresentatively toward baseline (see
    ``MIN_COVERAGE_FRAC``). Returns ``(grid_kept, mean, sem)``.
    """
    counts = np.sum(~np.isnan(stacked), axis=0)
    keep = counts >= MIN_COVERAGE_FRAC * counts.max()
    grid = grid[keep]
    stacked = stacked[:, keep]
    counts = counts[keep]
    mean = np.nanmean(stacked, axis=0)
    sem = np.nanstd(stacked, axis=0, ddof=1) / np.sqrt(counts)
    return grid, mean, sem


def _draw_mean_band(ax, grid, mean_peak, sem, color, *, sem_mult,
                    mean_label=None, band_label=None):
    """Shade a mean ± ``sem_mult``·SEM band + the haloed mean line."""
    P = PLOT_PARAMS
    mean_lw = P["mean_lw"] * 1.7
    ax.fill_between(
        grid, mean_peak - sem_mult * sem, mean_peak + sem_mult * sem,
        color=color, alpha=0.25, linewidth=0, zorder=2, label=band_label,
    )
    mean_line, = ax.plot(
        grid, mean_peak, color=color, linewidth=mean_lw, zorder=3,
        label=mean_label,
    )
    mean_line.set_path_effects([
        pe.Stroke(linewidth=mean_lw + 2.4, foreground="white"),
        pe.Normal(),
    ])


def render_average_peak_stim8(ax, payload, spec, *, fill):
    """Stim-#8 responder average-peak overlay (mean ± 3 SEM, line only)."""
    P = PLOT_PARAMS
    clean_axes(ax)
    grid = payload["grid"]
    grid, mean_peak, sem = _mean_sem_clipped(payload["stacked"], grid)
    _draw_mean_band(
        ax, grid, mean_peak, sem, P["pooled_mean_color"], sem_mult=3,
        mean_label=legend_text(spec, "mean", fill),
        band_label=legend_text(spec, "band", fill),
    )
    ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5, zorder=1)
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    ax.legend(fontsize=P["legend_fontsize"], loc="best");


def iter_figures(blob, exp_name):
    """Yield ``(spec_key, payload, fill)`` for the stim-#8 average-peak figure."""
    data = blob["data"]
    meta = blob["meta"]
    cell_line = meta["cell_line"]
    n_channels = data["n_channels"]
    grid = data["grid"]

    stim8_stacked = data["stim8_stacked"]
    yield (
        "average_peak_responders_stim8",
        {"grid": grid, "stacked": stim8_stacked},
        {"exp_name": exp_name, "cell_line": cell_line,
         "n_channels": n_channels,
         "n_seg": int(stim8_stacked.shape[0])},
    )
    unthinned = data.get("stim8_stacked_unthinned")
    if unthinned is not None:
        yield (
            "average_peak_responders_stim8_unthinned",
            {"grid": grid, "stacked": unthinned},
            {"exp_name": exp_name, "cell_line": cell_line,
             "n_channels": n_channels,
             "n_seg": int(unthinned.shape[0])},
        )
