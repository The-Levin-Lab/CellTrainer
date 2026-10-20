"""Render function for the PCA figure (reads analysis_cache/<exp>/clustering.pkl).

``pooled_pca_only`` (PC1 vs PC2) draws the pooled-across-channels PCA scores
(no clustering), responders in blue over grey non-responders. The responder
mask comes from analysis_cache/<exp>/responders.pkl, matched on (channel,
CellID); without that cache every point is one color. Label/title/suptitle text lives
centrally in ``figures_spec.py``; the render function pulls it from the passed
``spec``. No recompute happens here — the cached PCA scores are plotted
directly.
"""
import numpy as np

from common.io_paths import load_analysis_cache
from plots._base import (
    PLOT_PARAMS,
    clean_axes,
    legend_text,
    title_of,
    xlabel_of,
    ylabel_of,
)
from plots.correlation_distance import PAIR_CLASS_COLORS

NAME = "clustering"


def render_pca_only(ax, payload, spec, *, fill):
    """PCA scatter: PC1 vs PC2 (pooled across channels, no clustering).

    With ``payload["responder_mask"]`` (one bool per row of ``pcs``) the
    responders are drawn in blue over the grey non-responders, matching the
    pair colors of the correlation-vs-distance panel.
    """
    P = PLOT_PARAMS
    clean_axes(ax)
    pcs = payload["pcs"]
    mask = payload.get("responder_mask")
    size = P["scatter_size"] * 1.4
    style = dict(edgecolors="none", rasterized=True)
    if mask is None:
        ax.scatter(pcs[:, 0], pcs[:, 1], color=P["pca_scatter_color"],
                   alpha=P["scatter_alpha"], s=size, **style)
    else:
        ax.scatter(pcs[~mask, 0], pcs[~mask, 1], color=PAIR_CLASS_COLORS["NN"],
                   alpha=P["scatter_alpha"], s=size, zorder=1,
                   label=legend_text(spec, "non_responders", fill), **style)
        # Responders a bit larger so they stand out of the grey cloud
        ax.scatter(pcs[mask, 0], pcs[mask, 1], color=PAIR_CLASS_COLORS["RR"],
                   alpha=0.85, s=size * 2, zorder=2,
                   label=legend_text(spec, "responders", fill), **style)
        # Responders listed first, though drawn last (on top)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], fontsize=P["legend_fontsize"],
                  loc="best", markerscale=2);
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])


def iter_figures(blob, exp_name):
    """Yield ``(spec_key, payload, fill)`` for the PCA figure."""
    data = blob["data"]
    meta = blob["meta"]

    fill = {
        "exp_name": exp_name,
        "ch_label": meta["ch_label"],
        "n_cells": meta["n_cells"],
        "evr0_pct": meta["evr0_pct"],
        "evr1_pct": (0.0 if meta.get("evr1_pct") is None else meta["evr1_pct"]),
    }

    payload = {"pcs": data["pcs"],
               "responder_mask": _responder_mask(exp_name, data["cell_ids"])}
    if payload["responder_mask"] is not None:
        fill["n_responders"] = int(payload["responder_mask"].sum())
    yield ("pooled_pca_only", payload, fill)


def _responder_mask(exp_name, cell_ids):
    """Bool mask over the PCA rows' ``(channel, CellID)`` ids from the cached
    responder masks, or None when that cache (or a channel's mask) is missing."""
    try:
        resp = load_analysis_cache(exp_name, "responders")["data"]
    except FileNotFoundError:
        return None
    lookup = {}
    for ch, ids in resp["cell_ids"].items():
        m = resp["masks"].get(ch)
        if m is None:
            continue
        lookup.update(zip(((ch, int(c)) for c in ids), np.asarray(m, dtype=bool)))
    if not all((ch, int(c)) in lookup for ch, c in cell_ids):
        return None
    return np.array([lookup[(ch, int(c))] for ch, c in cell_ids], dtype=bool)
