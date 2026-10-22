"""Render function for the average-peak figure (reads average_peak.pkl).

For each DMSO experiment the responder cells' stim-#8 response segments — the
dF/F0 trace from the stimulus onset to 10 min later (the inter-stimulus
interval) — are pooled across channels by frame position after onset (by
time when the channels' frames do not line up, as in cadence-thinned C2C12)
and drawn as the mean ± 1 SEM (``average_peak_responders_stim8``; cadence-thinned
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


def _mean_sem_clipped(stacked, offset_min):
    """Mean ± SEM over pooled segments, dropping low-coverage tail frames.

    The last frame offsets can be covered by only some segments (a channel
    with one fewer frame in the window), so their mean is unrepresentative
    (see ``MIN_COVERAGE_FRAC``). Returns ``(offset_min_kept, mean, sem)``.
    """
    counts = np.sum(~np.isnan(stacked), axis=0)
    keep = counts >= MIN_COVERAGE_FRAC * counts.max()
    offset_min = offset_min[keep]
    stacked = stacked[:, keep]
    counts = counts[keep]
    mean = np.nanmean(stacked, axis=0)
    sem = np.nanstd(stacked, axis=0, ddof=1) / np.sqrt(counts)
    return offset_min, mean, sem


def _draw_mean_band(ax, offset_min, mean_peak, sem, color, *, sem_mult,
                    mean_label=None, band_label=None):
    """Shade a mean ± ``sem_mult``·SEM band + the haloed mean line."""
    P = PLOT_PARAMS
    mean_lw = P["mean_lw"] * 1.7
    ax.fill_between(
        offset_min, mean_peak - sem_mult * sem, mean_peak + sem_mult * sem,
        color=color, alpha=0.25, linewidth=0, zorder=2, label=band_label,
    )
    mean_line, = ax.plot(
        offset_min, mean_peak, color=color, linewidth=mean_lw, zorder=3,
        label=mean_label,
    )
    mean_line.set_path_effects([
        pe.Stroke(linewidth=mean_lw + 2.4, foreground="white"),
        pe.Normal(),
    ])


def render_average_peak_stim8(ax, payload, spec, *, fill):
    """Stim-#8 responder average-peak overlay (mean ± 1 SEM, line only)."""
    P = PLOT_PARAMS
    clean_axes(ax)
    offset_min, mean_peak, sem = _mean_sem_clipped(
        payload["stacked"], payload["offset_min"])
    _draw_mean_band(
        ax, offset_min, mean_peak, sem, P["pooled_mean_color"], sem_mult=1,
        mean_label=legend_text(spec, "mean", fill),
        band_label=legend_text(spec, "band", fill),
    )
    ax.axhline(0, color="gray", lw=1.0, ls="--", alpha=0.5, zorder=1)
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

    # None in caches written before thinned C2C12 was matched by time
    stim8_stacked = data["stim8_stacked"]
    if stim8_stacked is not None:
        yield (
            "average_peak_responders_stim8",
            {"offset_min": data["offset_min"], "stacked": stim8_stacked},
            {"exp_name": exp_name, "cell_line": cell_line,
             "n_channels": n_channels,
             "n_seg": int(stim8_stacked.shape[0])},
        )
    unthinned = data.get("stim8_stacked_unthinned")
    if unthinned is not None:
        yield (
            "average_peak_responders_stim8_unthinned",
            {"offset_min": data["offset_min_unthinned"],
             "stacked": unthinned},
            {"exp_name": exp_name, "cell_line": cell_line,
             "n_channels": n_channels,
             "n_seg": int(unthinned.shape[0])},
        )
