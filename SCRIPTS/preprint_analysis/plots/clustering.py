"""Render function for the PCA figure (reads analysis_cache/<exp>/clustering.pkl).

``pooled_pca_only`` (PC1 vs PC2) draws the pooled-across-channels PCA scores
with every point one color (no clustering). Label/title/suptitle text lives
centrally in ``figures_spec.py``; the render function pulls it from the passed
``spec``. No recompute happens here — the cached PCA scores are plotted
directly.
"""
from plots._base import (
    PLOT_PARAMS,
    clean_axes,
    title_of,
    xlabel_of,
    ylabel_of,
)

NAME = "clustering"


def render_pca_only(ax, payload, spec, *, fill):
    """PCA scatter: PC1 vs PC2 (pooled across channels, no clustering)."""
    P = PLOT_PARAMS
    clean_axes(ax)
    pcs = payload["pcs"]
    ax.scatter(
        pcs[:, 0], pcs[:, 1],
        s=P["scatter_size"] * 1.4,
        color=P["pca_scatter_color"],
        alpha=P["scatter_alpha"],
        edgecolors="none",
        rasterized=True,
    )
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

    yield ("pooled_pca_only", {"pcs": data["pcs"]}, fill)
