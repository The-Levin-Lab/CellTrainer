"""Nature-style multi-panel mosaics assembled from the standalone figures.

A mosaic reuses the SAME ``render_*`` functions the standalone figures use,
drawing each onto a ``subplot_mosaic`` axes. The panels keep
identical fontsizes whether standalone or composed here because every render function
sets its own title/labels at the locked rcParams point sizes, t

Optional per-mosaic keys (all default to the prior behaviour, so existing
mosaics are unchanged):

* ``gridspec_kw``  — forwarded to ``subplot_mosaic`` (e.g. unequal panel
  heights via ``{"height_ratios": [...]}``).
* ``titles``       — ``{mosaic_key: str}`` overriding the title the render
  function drew for that cell (drawn at the locked title point size/weight).
* ``share_xlim`` / ``share_ylim`` — ``True`` locks every cell to the UNION of
  the cells' autoscaled x-/y-ranges (one shared scale, nothing clipped); a list
  of mosaic keys (e.g. ``["a", "b", "c"]``) shares only those cells.
* ``xlims`` / ``ylims`` — ``{mosaic_key: (lo, hi)}`` forcing an explicit range
  on individual cells, applied after (and overriding) any shared value.
* ``legend_loc`` — ``{mosaic_key: loc}`` relocating that cell's legend (e.g.
  ``"upper left"``) without touching the shared render function's default.
* ``legend_ncol`` — ``{mosaic_key: n}`` laying that cell's legend out in ``n``
  columns (e.g. one horizontal row of entries).
* ``legend_anchor`` — ``{mosaic_key: (x, y)}`` pinning that cell's legend
  ``legend_loc`` corner to an axes-fraction point (``bbox_to_anchor``).
* ``legend_markerscale`` — ``{mosaic_key: float}`` scaling that cell's legend
  marker icons (e.g. 0.6 = 60% of the plotted marker size).
* ``hide_legend`` — ``True`` (every cell) or a list of mosaic keys whose legend
  the render function drew is removed entirely.
* ``hide_ticks`` — ``True`` (every cell) or a list of mosaic keys to strip of
  both x- and y-axis tick marks AND tick labels (the axis labels stay).
* ``panel_labels`` — set ``False`` to suppress the A/B/C… panel letters (e.g.
  when each panel's title already names it). Letters are the upper-cased
  mosaic keys unless ``panel_letters`` says otherwise.
* ``panel_letters`` — ``{mosaic_key: letter}`` overriding the printed letter,
  e.g. to match a preprint figure whose first panels are not generated here.
* ``hide_panel_letters`` — list of mosaic keys whose letter is not drawn; the
  letter still keys the caption (e.g. one letter over several stacked panels).
* ``panel_label_x`` — ``{mosaic_key: x}`` overriding the axes-fraction x of that
  cell's panel letter (default ``PLOT_PARAMS["panel_label_x"]`` = -0.12; a less
  negative value nudges the letter rightward, e.g. for right-column panels).
* ``xlabels`` / ``ylabels`` — ``{mosaic_key: str}`` overriding the axis label
  the render function drew for that cell.
* ``axis_label_fontsize`` — point size for the ``xlabels``/``ylabels`` overrides
  (default ``PLOT_PARAMS["axis_label_fontsize"]`` = 8).
* ``box_aspect`` — ``{mosaic_key: float}`` forcing the axes box height/width
  ratio (1.0 = square; >1 = taller & narrower, visually squishing the x-axis).
* ``markersize`` — ``{mosaic_key: pt}`` resizing every data marker the render
  function drew in that cell (error-bar caps are not markers and keep size).
* ``xtick_fontsize`` —``{mosaic_key: pt}`` resizing that cell's x-tick labels
  (e.g. to match a render function that hard-codes its own tick size).
* ``xticklabels`` — ``{mosaic_key: [str, ...]}`` replacing that cell's x-tick
  labels (same ticks, e.g. shorter labels for a narrow panel).
* ``experiments`` — list of experiment names this mosaic may build for; for any
  other experiment ``build_mosaic`` raises ``KeyError`` so the driver skips it
  cleanly.
* ``preprint_fig`` — the preprint figure number this mosaic is; the PNG is then
  saved as ``Fig<N>_<name>.png`` (see ``mosaic_filename``).

Every mosaic PNG is written to the shared ``<OUT_ROOT>/mosaics/`` folder.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.io_paths import fig_path, load_analysis_cache, save_fig   
from figures_spec import FIGURES   
from style import PLOT_PARAMS, add_panel_label, apply_style   

from plots import (   
    average_peak, clustering, correlation_distance, dff, nrk_hardware_log,
    response_violins, responder_diagnostic, train_dynamics,
)

_MODULES_BY_NAME = {
    m.NAME: m for m in [
        dff, clustering, average_peak, correlation_distance, response_violins,
        nrk_hardware_log, responder_diagnostic, train_dynamics,
    ]
}


# =============================================================================
# Mosaic definitions.  cells: {mosaic_key: (spec_key, instance_match)}
# =============================================================================
MOSAICS = {
    "dff_stack_ch1": {
        "layout": [["a"], ["b"]],
        "figsize": (PLOT_PARAMS["width_full"], 8.0),
        "suptitle": "{exp_name} / channel 1 — corrected + dF/F₀",
        "cells": {
            "a": ("dff_raw", {"ch": "channel 1", "subset_suffix": ""}),
            "b": ("dff_norm", {"ch": "channel 1", "subset_suffix": ""}),
        },
    },
    "clustering_overview": {
        "layout": [["a", "b"], ["c", "c"]],
        "figsize": (PLOT_PARAMS["width_full"], 5.6),
        "suptitle": "{exp_name} — embedding + responder mean",
        "cells": {
            "a": ("pooled_pca_only", {}),
            "b": ("pooled_umap_only", {}),
            "c": ("dff_mean_pooled_responders", {}),
        },
    },

    "c2c12_chambers_dff_stack": {
        "preprint_fig": 5,
        "layout": [["a"], ["b"], ["c"], ["d"]],
        "figsize": (PLOT_PARAMS["width_full"], 9.0),
        # Pooled-responder panel (d) a touch taller; chamber traces shorter
        "gridspec_kw": {"height_ratios": [1.0, 1.0, 1.0, 1.4]},
        # Preprint Fig 5: A is the schematic; one B covers the three chamber
        # panels, C is the pooled responder mean
        "panel_letters": {"a": "B", "b": "B", "c": "B", "d": "C"},
        "hide_panel_letters": ["b", "c"],
        "titles": {"a": "Chamber A", "b": "Chamber B", "c": "Chamber C"},
        "legend_loc": {"a": "upper left", "b": "upper left", "c": "upper left"},
        "share_xlim": True,
        "share_ylim": ["a", "b", "c"],
        "ylims": {"d": (-0.1, 0.5)},
        "cells": {
            "a": ("dff_norm", {"ch": "channel 1", "subset_suffix": ""}),
            "b": ("dff_norm", {"ch": "channel 2", "subset_suffix": ""}),
            "c": ("dff_norm", {"ch": "channel 3", "subset_suffix": ""}),
            "d": ("dff_mean_pooled_responders", {}),
        },
    },
    # c2c12 2×2 overview
    "c2c12_corr_pca_responses": {
        "preprint_fig": 6,
        "layout": [["a", "b"], ["c", "d"]],
        "figsize": (9.5, 6.5),
        "gridspec_kw": {"width_ratios": [1.6, 1.0]},
        "box_aspect": {"b": 1.0, "d": 1.0},
        "titles": {
            "c": "Single cell responses to each stimulus",
            "d": "Mean height",
        },
        "ylabels": {
            "c": "Response peak height (max - baseline)",
            "d": "Height (dF/F₀)",
        },
        # Panel D replicate legend top left, just below the significance bracket
        "legend_loc": {"c": "upper left", "d": "upper left"},
        "legend_anchor": {"d": (0.0, 0.76)},
        "legend_markerscale": {"d": 0.6},
        "xtick_fontsize": {"c": PLOT_PARAMS["tick_fontsize"]},
        "cells": {
            "a": ("corr_vs_dist_combined_pearson", {"log1p_suffix": ""}),
            "b": ("pooled_pca_only", {}),
            "c": ("response_violin", {"metric": "height"}),
            # Cadence-matched train means, all cells (analyze_train_dynamics.py);
            # same panel as Figure 7E
            "d": ("train_dyn_height", {"subset_suffix": ""}),
        },
    },
    # c2c12 cadence-matched train dynamics (analyze_train_dynamics.py). Left
    # half all cells, right half responders-only; rows run per pulse -> train
    # means -> within-train curves -> within-train net trend scores
    "c2c12_train_dynamics": {
        "preprint_fig": 7,
        # Two halves; the train-mean pairs are nested so each pair is spaced
        # by its own labels, not by the halves' shared column margins
        "layout": [
            ["a", "b"],
            ["c", "d"],
            [[["e", "f"]], [["g", "h"]]],
            ["i", "j"],
            [[["k", "l"]], [["m", "n"]]],
        ],
        # Nested rows lose height to their own titles/labels; give it back
        "gridspec_kw": {"height_ratios": [1.0, 1.0, 1.3, 1.0, 1.3]},
        "figsize": (PLOT_PARAMS["width_full"], 9.5),
        "experiments": ["c2c12_dmso_09APR26"],
        "titles": {
            "a": "All cells: mean of wells",
            "b": "Responders-only: mean of wells",
            "c": "All cells: each well",
            "d": "Responders-only: each well",
            "e": "Mean height", "f": "Mean width",
            "g": "Mean height", "h": "Mean width",
            "i": "All cells: within-train curves",
            "j": "Responders-only: within-train curves",
            "k": "Net height", "l": "Net width",
            "m": "Net height", "n": "Net width",
        },
        "ylabels": {
            "a": "Height (dF/F₀)", "b": "Height (dF/F₀)",
            "c": "Height (dF/F₀)", "d": "Height (dF/F₀)",
            "e": "Height (dF/F₀)", "g": "Height (dF/F₀)",
            "f": "Width (min)", "h": "Width (min)",
            "i": "Height / pulse 1", "j": "Height / pulse 1",
            "k": "New max − new min", "l": "New max − new min",
            "m": "New max − new min", "n": "New max − new min",
        },
        # Narrow train-mean panels: bare train numbers, letters clear of the titles
        "xticklabels": {k: ["1", "2", "3"] for k in "efghklmn"},
        "panel_label_x": {k: -0.4 for k in "efghklmn"},
        "markersize": {k: 5 for k in "efghklmn"},
        # One replicate legend (panel C, one row in room made below the data)
        # and one train legend (panel I)
        "hide_legend": ["d", "e", "f", "g", "h", "j", "k", "l", "m", "n"],
        "legend_loc": {"c": "lower right"},
        "legend_ncol": {"c": 3},
        "ylims": {"c": (0.015, 0.18)},
        "share_ylim": ["i", "j"],
        "cells": {
            "a": ("train_dyn_pulse_mean", {"subset_suffix": ""}),
            "b": ("train_dyn_pulse_mean", {"subset_suffix": "_responders"}),
            "c": ("train_dyn_pulse_wells", {"subset_suffix": ""}),
            "d": ("train_dyn_pulse_wells", {"subset_suffix": "_responders"}),
            "e": ("train_dyn_height", {"subset_suffix": ""}),
            "f": ("train_dyn_width", {"subset_suffix": ""}),
            "g": ("train_dyn_height", {"subset_suffix": "_responders"}),
            "h": ("train_dyn_width", {"subset_suffix": "_responders"}),
            "i": ("train_dyn_within_train", {"subset_suffix": ""}),
            "j": ("train_dyn_within_train", {"subset_suffix": "_responders"}),
            "k": ("train_dyn_net_height", {"subset_suffix": ""}),
            "l": ("train_dyn_net_width", {"subset_suffix": ""}),
            "m": ("train_dyn_net_height", {"subset_suffix": "_responders"}),
            "n": ("train_dyn_net_width", {"subset_suffix": "_responders"}),
        },
    },
    # Cross-experiment responder overview:
    "dmso_responder_overview": {
        "preprint_fig": 8,
        "layout": [
            ["a", "b"],
            ["c", "d"],
        ],
        "figsize": (PLOT_PARAMS["width_full"], 5.0),
        "experiments": ["c2c12_dmso_09APR26"],
        # Preprint Fig 8: A is the chamber images; B–E run down each column
        "panel_letters": {"a": "B", "c": "C", "b": "D", "d": "E"},
        "panel_label_x": {"b": -0.05, "d": -0.05},
        "ylabels": {
            "a": "fluorescence", "b": "fluorescence",
            "c": "fluorescence", "d": "fluorescence",
        },
        "cells": {
            "a": ("dff_mean_pooled_responders", {}, "c2c12_dmso_09APR26"),
            "b": ("average_peak_responders_stim8", {}, "c2c12_dmso_09APR26"),
            "c": ("dff_mean_pooled_responders", {}, "pc3_dmso_23MAR26"),
            "d": ("average_peak_responders_stim8", {}, "pc3_dmso_23MAR26"),
        },
    },
    # c2c12 channel-3 dF/F₀ pair:
    "c2c12_ch3_dff_pair": {
        "preprint_fig": 4,
        "layout": [["a", ".", "b"]],
        "figsize": (PLOT_PARAMS["width_full"], 3.0),
        "gridspec_kw": {"width_ratios": [1.0, 0.25, 1.0]},
        "experiments": ["c2c12_dmso_09APR26"],
        "panel_labels": False,
        "hide_legend": True,
        "hide_ticks": True,
        "titles": {"a": "", "b": ""},
        "xlabels": {"a": "time", "b": "time"},
        "ylabels": {"a": "fluorescence", "b": "normalized fluorescence"},
        "axis_label_fontsize": 12,
        "xlims": {"a": (0, 90), "b": (0, 90)},
        "cells": {
            "a": ("dff_raw", {"ch": "channel 3", "subset_suffix": ""}),
            "b": ("dff_norm", {"ch": "channel 3", "subset_suffix": ""}),
        },
    },
    # NRK hardware-feedback luminosity logs as a 2×2 chamber grid:
    "nrk_chambers_hw_log": {
        "preprint_fig": 9,
        "layout": [
            ["a", ".", "b"],
            ["c", ".", "d"],
        ],
        "figsize": (PLOT_PARAMS["width_full"], 4.0),
        "gridspec_kw": {"width_ratios": [1.0, 0.25, 1.0]},
        # Preprint Fig 9: A–B are schematics; Pair 1 (chambers A, B) is C–D,
        # Pair 2 (chambers C, D) is E–F
        "panel_letters": {"a": "C", "c": "D", "b": "E", "d": "F"},
        "legend_loc": {"b": "lower right", "d": "lower right"},
        "cells": {
            "a": ("nrk_hardware_log", {"ch": "channel 1 A"}),
            "b": ("nrk_hardware_log", {"ch": "channel 1 C"}),
            "c": ("nrk_hardware_log", {"ch": "channel 2 B"}),
            "d": ("nrk_hardware_log", {"ch": "channel 2 D"}),
        },
    },
    # NRK per-chamber dF/F₀ + correlation-vs-distance, one chamber per row:
    "nrk_chambers_dff_corr": {
        "preprint_fig": 10,
        "layout": [
            ["a", "b"],
            ["c", "d"],
            ["e", "f"],
            ["g", "h"],
        ],
        "figsize": (PLOT_PARAMS["width_full"], 9.0),
        "experiments": ["nrk_acid_13APR26"],
        "legend_loc": {
            "a": "lower right", "c": "lower right",
            "e": "lower right", "g": "lower right",
            "b": "lower left", "d": "lower left",
            "f": "lower left", "h": "lower left",
        },
        "cells": {
            "a": ("dff_norm", {"ch": "channel 1 A", "subset_suffix": ""}),
            "b": ("corr_vs_dist_channel_pearson",
                  {"ch": "channel 1 A", "log1p_suffix": ""}),
            "c": ("dff_norm", {"ch": "channel 1 C", "subset_suffix": ""}),
            "d": ("corr_vs_dist_channel_pearson",
                  {"ch": "channel 1 C", "log1p_suffix": ""}),
            "e": ("dff_norm", {"ch": "channel 2 B", "subset_suffix": ""}),
            "f": ("corr_vs_dist_channel_pearson",
                  {"ch": "channel 2 B", "log1p_suffix": ""}),
            "g": ("dff_norm", {"ch": "channel 2 D", "subset_suffix": ""}),
            "h": ("corr_vs_dist_channel_pearson",
                  {"ch": "channel 2 D", "log1p_suffix": ""}),
        },
    },

    # -------------------------------------------------------------------------
    # Not in the preprint; not in run_aggregate_plots.sh's default MOSAICS.
    # -------------------------------------------------------------------------
    # Height per pulse, mean across wells: all cells over responders-only
    "c2c12_pulse_profiles": {
        "layout": [["a"], ["b"]],
        "figsize": (PLOT_PARAMS["width_full"], 5.5),
        "experiments": ["c2c12_dmso_09APR26"],
        "cells": {
            "a": ("train_dyn_pulse_mean", {"subset_suffix": ""}),
            "b": ("train_dyn_pulse_mean", {"subset_suffix": "_responders"}),
        },
    },
    # Within-train curves (height / pulse 1), all cells beside responders-only
    "c2c12_within_train_curves": {
        "layout": [["a", "b"]],
        "figsize": (PLOT_PARAMS["width_full"], 3.2),
        "experiments": ["c2c12_dmso_09APR26"],
        "share_ylim": True,
        "hide_legend": ["b"],
        "cells": {
            "a": ("train_dyn_within_train", {"subset_suffix": ""}),
            "b": ("train_dyn_within_train", {"subset_suffix": "_responders"}),
        },
    },
}


def mosaic_filename(name):
    """Saved basename of mosaic ``name``: ``Fig<N>_<name>`` for preprint
    Figure N (its ``preprint_fig``), else just ``name``."""
    n = MOSAICS[name].get("preprint_fig")
    return f"Fig{n}_{name}" if n is not None else name


def panel_letter(m, mkey):
    """Letter printed on cell ``mkey`` of mosaic definition ``m``."""
    return m.get("panel_letters", {}).get(mkey, mkey.upper())


def _find_instance(exp_name, spec_key, match):
    """Return ``(spec, payload, fill)`` for the single figure instance of
    ``spec_key`` whose ``fill`` matches every key/value in ``match``."""
    spec = FIGURES[spec_key]
    mod = _MODULES_BY_NAME[spec.analysis]
    blob = load_analysis_cache(exp_name, spec.analysis)
    for key, payload, fill in mod.iter_figures(blob, exp_name):
        if key != spec_key:
            continue
        if all(fill.get(k) == v for k, v in match.items()):
            return spec, payload, fill
    raise KeyError(
        f"no instance of '{spec_key}' matching {match} for {exp_name}"
    )


def _share_axis_limits(axd, m):
    """Lock cells to a common x-/y-range, then apply per-cell limit overrides.

    ``share_xlim`` / ``share_ylim`` select which cells share a scale: ``True``
    means every cell, a list of mosaic keys means only those. The shared range
    is the UNION of those cells' autoscaled limits (read after rendering) so no
    panel's data is clipped. ``xlims`` / ``ylims`` (``{key: (lo, hi)}``) then
    force explicit limits on individual cells, overriding any shared value. All
    keys default off/empty, so mosaics that don't set them are untouched.
    """
    def _members(flag):
        if flag is True:
            return list(m["cells"])
        return list(flag) if flag else []

    for share, get_lim, set_lim in (
        (m.get("share_xlim"), "get_xlim", "set_xlim"),
        (m.get("share_ylim"), "get_ylim", "set_ylim"),
    ):
        axes = [axd[k] for k in _members(share)]
        if not axes:
            continue
        lo = min(getattr(ax, get_lim)()[0] for ax in axes)
        hi = max(getattr(ax, get_lim)()[1] for ax in axes)
        for ax in axes:
            getattr(ax, set_lim)(lo, hi)

    for mkey, lim in m.get("xlims", {}).items():
        axd[mkey].set_xlim(*lim)
    for mkey, lim in m.get("ylims", {}).items():
        axd[mkey].set_ylim(*lim)


def build_mosaic(name, exp_name):
    """Assemble mosaic ``name`` for one experiment and save the PNG."""
    if name not in MOSAICS:
        raise KeyError(f"unknown mosaic '{name}'. Known: {list(MOSAICS)}")
    m = MOSAICS[name]
    allowed = m.get("experiments")
    if allowed is not None and exp_name not in allowed:
        raise KeyError(
            f"mosaic '{name}' is restricted to {allowed}; skipping '{exp_name}'"
        )
    apply_style()
    fig, axd = plt.subplot_mosaic(
        m["layout"], figsize=m["figsize"], layout="constrained",
        gridspec_kw=m.get("gridspec_kw"),
    )
    titles = m.get("titles", {})
    for mkey, cell in m["cells"].items():
        spec_key, match = cell[0], cell[1]
        cell_exp = cell[2] if len(cell) > 2 else exp_name
        spec, payload, fill = _find_instance(cell_exp, spec_key, match)
        if spec.multi_panel:
            raise ValueError(
                f"mosaic cell '{mkey}' references multi-panel figure "
                f"'{spec_key}'; compose those via fig.subfigures instead."
            )
        spec.render(axd[mkey], payload, spec, fill=fill)
        if mkey in titles:
            axd[mkey].set_title(
                titles[mkey], fontsize=PLOT_PARAMS["title_fontsize"],
                fontweight=PLOT_PARAMS["title_fontweight"],
            )
        label_fs = m.get("axis_label_fontsize", PLOT_PARAMS["axis_label_fontsize"])
        if mkey in m.get("xlabels", {}):
            axd[mkey].set_xlabel(m["xlabels"][mkey], fontsize=label_fs)
        if mkey in m.get("ylabels", {}):
            axd[mkey].set_ylabel(m["ylabels"][mkey], fontsize=label_fs)
        if mkey in m.get("box_aspect", {}):
            axd[mkey].set_box_aspect(m["box_aspect"][mkey])
        if mkey in m.get("xticklabels", {}):
            axd[mkey].set_xticklabels(m["xticklabels"][mkey])
        if mkey in m.get("markersize", {}):
            for line in axd[mkey].lines:
                if line.get_marker() not in (None, "None", "", " "):
                    line.set_markersize(m["markersize"][mkey])
        if mkey in m.get("xtick_fontsize", {}):
            for lbl in axd[mkey].get_xticklabels():
                lbl.set_fontsize(m["xtick_fontsize"][mkey])
        leg_loc = m.get("legend_loc", {}).get(mkey)
        if leg_loc and axd[mkey].get_legend() is not None:
            axd[mkey].get_legend().set_loc(leg_loc)
        leg_ncol = m.get("legend_ncol", {}).get(mkey)
        leg_anchor = m.get("legend_anchor", {}).get(mkey)
        leg_mscale = m.get("legend_markerscale", {}).get(mkey)
        leg = axd[mkey].get_legend()
        if (leg_ncol or leg_anchor or leg_mscale) and leg is not None:
            # A drawn legend can't be re-flowed; rebuild it at the same loc/size
            axd[mkey].legend(
                *axd[mkey].get_legend_handles_labels(),
                loc=leg_loc or leg._loc, ncols=leg_ncol or 1,
                bbox_to_anchor=leg_anchor,
                markerscale=leg_mscale or 1.0,
                fontsize=leg.get_texts()[0].get_fontsize(),
            )
        hide_leg = m.get("hide_legend")
        if (hide_leg is True or mkey in (hide_leg or [])) \
                and axd[mkey].get_legend() is not None:
            axd[mkey].get_legend().remove()
        hide_tk = m.get("hide_ticks")
        if hide_tk is True or mkey in (hide_tk or []):
            axd[mkey].set_xticks([])
            axd[mkey].set_yticks([])
        if m.get("panel_labels", True) and mkey not in m.get("hide_panel_letters", []):
            px = m.get("panel_label_x", {}).get(mkey)
            params = ({**PLOT_PARAMS, "panel_label_x": px} if px is not None
                      else PLOT_PARAMS)
            add_panel_label(axd[mkey], panel_letter(m, mkey), params=params)
    _share_axis_limits(axd, m)
    if m.get("suptitle"):
        fig.suptitle(
            m["suptitle"].format(exp_name=exp_name),
            fontsize=PLOT_PARAMS["suptitle_fontsize"], fontweight="bold",
        )
    # All mosaics are collected together in the shared <OUT_ROOT>/mosaics/ dir
    save_fig(fig, fig_path("mosaics", mosaic_filename(name)),
             dpi=PLOT_PARAMS["dpi"])
    plt.close(fig)
    return name
