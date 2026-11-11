"""Single source of truth for preprint figure style, sizing, and typography."""
import glob
import os
import re
import sys
import warnings

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.text import Text


# =============================================================================
# Locked primitives
# =============================================================================
# Final on-page widths in inches for a single-column Word page
WIDTH_FULL = 6.5          # full text width (default for all figures)
WIDTH_TWO_THIRDS = 4.33
WIDTH_HALF = 3.25         # small side panels
WIDTH_DOUBLE = 7.2        # Nature double column (183 mm), the widest allowed

DPI = 600                 # 600 for line/plot-heavy figures (everything here)

# Point sizes
FONT_BASE = 8             # default text / annotations
FONT_TITLE = 9            # axes titles
FONT_AXIS_LABEL = 8       # x / y axis labels
FONT_TICK = 7             # tick labels
FONT_LEGEND = 7           # legend entries
FONT_LEGEND_LARGE = 8     # legends that need to read slightly larger
FONT_SUPTITLE = 10        # figure suptitle


# =============================================================================
# PLOT_PARAMS
# =============================================================================
PLOT_PARAMS = {
    # --- dimensions (single-column Word page) ---
    "width_full": WIDTH_FULL,
    "width_two_thirds": WIDTH_TWO_THIRDS,
    "width_half": WIDTH_HALF,
    "width_double": WIDTH_DOUBLE,
    # Default figure sizes at final width. Single-panel plots use "figsize";
    # the wider/stacked multi-panel trace figures start from "figsize_wide".
    "figsize": (WIDTH_FULL, 3.9),
    "figsize_wide": (WIDTH_FULL, 4.2),
    "dpi": DPI,

    # --- locked fonts (legacy key names kept so per-artist calls still work) ---
    "base_fontsize": FONT_BASE,
    "title_fontsize": FONT_TITLE,
    "title_fontweight": "bold",
    "axis_label_fontsize": FONT_AXIS_LABEL,
    "tick_fontsize": FONT_TICK,
    "legend_fontsize": FONT_LEGEND,
    "legend_fontsize_large": FONT_LEGEND_LARGE,
    "suptitle_fontsize": FONT_SUPTITLE,

    # --- panel letters (a, b, c, d; lowercase per Nature). Use the SAME spec in Inkscape. ---
    "panel_label_size": 11,
    "panel_label_weight": "bold",
    "panel_label_x": -0.12,     # axes-fraction offset; nudge per layout if clipped
    "panel_label_y": 1.12,

    # --- categorical palette ---
    "colors": ["#e74c3c", "#363fe9", "#e67e22", "#1a9d51"],
    # Muted, low-pop palette for the corr-vs-distance scatter clouds.
    "corr_scatter_colors": ["#e4776b", "#7fb0d1", "#f0984c", "#2b8a43"],
    "corr_fit_color": "#000000",   # black trend line
    "corr_band_color": "#9a9a9a",  # legend swatch for the +/-1 SE fit bands

    # --- trace / image styling (line widths tuned for the 6.5 in final size) ---
    "cell_color": "#074f79cc",
    "cell_alpha": 0.2,                # lighter than 0.3 so 1 pt traces don't bury the mean
    "cell_lw": 1.0,
    "mean_color": "#1a1a1a",
    "mean_lw": 1.4,
    "stim_color": "#e74c3c",
    "stim_lw": 1.1,
    "f0_color": "#1a9d51",
    "f0_lw": 1.1,
    "trace_cmap": "twilight_shifted",
    "bg_cmap": "viridis",
    "img_cmap": "gray",
    "roi_color": "red",
    "roi_lw": 1.5,

    # --- violins + jittered points ---
    "violin_face": "#a0c8f0",
    "violin_edge": "#3782d3",
    "violin_face_all": "#cccccc",     # split violin, all-cells half
    "violin_edge_all": "#777777",
    # Split violin (weak responders | responders), in the train-dynamics palette
    "split_weak_resp_violin": "#e6e6e6",
    "split_weak_resp_dot": "#8c8c8c",
    "split_resp_violin": "#c6dbef",
    "split_resp_dot": "#4292c6",
    "split_mean_color": "#08306b",
    "median_color": "#1aa821",
    "mean_marker_color": "#ed0d0d",
    "scatter_color": "#222222",
    "scatter_alpha": 0.5,
    "scatter_size": 4,
    "responder_color": "#8e44ad",     # responder scatter highlight
    "responder_edge": "#5a0000",      # dark red responder marker edge
    "jitter_strength": 0.08,
    "fit_color": "#363fe9",
    "pooled_mean_color": "#4a235a",   # dark purple pooled mean line
    "pooled_sem_color": "#8e44ad",    # purple +/-1 SEM band
    "pca_scatter_color": "#1a5e1a",   # dark green PCA/UMAP scatter
    "rr_color": "#363fe9",            # blue responder x responder pairs
    # Per-replicate (per-channel) train-mean inset — green ramp dark->light.
    "replicate_greens": ["#1b5e20", "#43a047", "#a5d6a7"],

    # --- train-dynamics figures (cadence-matched train / pulse responses) ---
    "replicate_dodge": 0.06,          # x offset between replicates' error bars
    "errorbar_capsize": 3,
    "errorbar_lw": 1.0,
    "chance_color": "#888888",        # dashed no-trend / ratio-1 reference line
    "chance_star_fontsize": 11,       # also the train 1 -> N bracket's stars
    "sig_bracket_lw": 1.0,            # train 1 -> N significance bracket
    "sig_bracket_tick": 0.04,         # its down-turned ends, fraction of the y-span
    "train_colors": ["#9ecae1", "#4292c6", "#08306b"],   # train 1 light -> train 3 dark
    "train_dodge": 0.07,              # x offset between trains in within-train curves
    "train_gap": 0.8,                 # extra x spacing between trains in per-pulse plots
    "rest_color": "#ececec",          # shading of the rest between trains
    "rest_label_color": "#777777",
    "rest_label_fontsize": FONT_TICK - 1,
    # Train-mean SuperPlots: every cell behind the per-well means
    "superplot_violin_color": "#e6e6e6",
    "superplot_violin_width": 0.8,
    "superplot_jitter": 0.18,         # half-width of the cells' x jitter
    "superplot_dot_size": 4,
    "superplot_dot_alpha": 0.55,
    "superplot_mean_markersize": 6,
    # Returns stacked bars: 5/5, 4/5, <=3/5 returned, dark -> light gray
    "returns_bin_colors": ["#4d4d4d", "#a6a6a6", "#dedede"],
    "returns_bar_width": 0.86,        # one well's stacked bar, fraction of its slot
    "returns_key_headroom": 16,       # % above 100 holding the band key
    "returns_key_edge_color": "#888888",   # key swatch outline (the ≤3/5 gray is pale)
    "train_bar_group_width": 0.8,     # x span of one train's per-well bars
    "profile_lw": 1.6,
    "profile_markersize": 4,

    # --- stacked standalone figures (FigureSpec.nrows panels, one per row) ---
    "stack_row_height": 2.4,          # inches per panel
    "stack_extra_height": 0.4,        # plus the suptitle
    "mean_halo_lw": 2.4,              # white halo added to a mean line's width
    "band_alpha": 0.25,               # s.e.m. band under a mean line
    # Weak responder / responder trace stack: shared y-range = these
    # percentiles of the channel's values, padded by 5%
    "trace_ylim_pct": (0.05, 99.9),
    # Sliding-window correlation
    "pair_line_alpha": 0.08,          # one line per cell pair
    "sliding_corr_ylim": (-1.1, 1.1),
    # Sampled background with the interpolated dead frames
    "bg_trace_color": "#08306b",
    "bg_median_color": "#9ecae1",
    "dead_frame_color": "#e66101",
    "dead_frame_markersize": 5,
}

# Default standalone figure size (single axis at full width).
FIGSIZE_DEFAULT = PLOT_PARAMS["figsize"]

# Used by: NRK hardware feedback luminosity log
PLOT_PARAMS_HW_LOG = {
    "figsize": (WIDTH_FULL, 2.8),
    "dpi": DPI,
    "title_fontsize": FONT_TITLE,
    "title_fontweight": "bold",
    "axis_label_fontsize": FONT_AXIS_LABEL,
    "legend_fontsize": FONT_LEGEND,
    "line_color": "steelblue",
    "line_lw": 1.2,
    "acid_color": "#c0392b",
    "acid_lw": 0.8,
    # No green: the bands sit beside the red acid shading (red-green unsafe)
    "setpoint_colors": ["#e67e22", "#6e6e6e", "#9b59b6", "#3498db", "#f1c40f"],
    "setpoint_alpha": 0.22,
    "setpoint_lw": 1.1,
}


# rcParams that must be identical for every figure
_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans",
                        "DejaVu Sans"],
    # Math text (the F₀ subscript, see typeset_figure) in the same Arial
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.sf": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.cal": "Arial",

    "font.size": FONT_BASE,
    "axes.titlesize": FONT_TITLE,
    "axes.titleweight": "bold",
    "axes.labelsize": FONT_AXIS_LABEL,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_LEGEND,
    "figure.titlesize": FONT_SUPTITLE,
    "figure.titleweight": "bold",

    # Journal minimum: no line in the final figure thinner than 1 pt
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.minor.width": 1.0,
    "ytick.minor.width": 1.0,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "figure.constrained_layout.use": True,

    "savefig.dpi": DPI,

    "svg.fonttype": "none",     # keep SVG text as text
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def _register_conda_fonts():
    """Register the env's bundled fonts (conda-forge ``mscorefonts`` puts Arial
    in ``<prefix>/fonts``, which matplotlib does not scan) and warn when Arial
    still can't be found, since the journal requires Arial or Helvetica."""
    known = {f.fname for f in font_manager.fontManager.ttflist}
    for path in glob.glob(os.path.join(sys.prefix, "fonts", "arial*.ttf")):
        if path not in known:
            font_manager.fontManager.addfont(path)
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError:
        warnings.warn("Arial not found; figures fall back to Liberation Sans. "
                      "Install it with: conda install -c conda-forge mscorefonts")


def apply_style():
    """Apply the shared rcParams. Call once at the top of the plotting run."""
    _register_conda_fonts()
    mpl.rcParams.update(_RC)


_DFF_RE = re.compile(r"[dΔ]F/F[0₀]?")


def journal_text(s):
    """Text as the journal prints it: ``dF/F0`` / ``dF/F₀`` become ``ΔF/F₀``
    (cached labels from older analysis runs still say dF/F)."""
    return _DFF_RE.sub("ΔF/F₀", s)


def typeset_figure(fig):
    """Apply ``journal_text`` to every text artist in ``fig`` and set the
    subscript ₀, which Arial lacks, as an Arial math subscript."""
    for t in fig.findobj(Text):
        s = t.get_text()
        new = journal_text(s).replace("₀", r"$_\mathregular{0}$")
        if new != s:
            t.set_text(new)


def add_panel_label(ax, label, params=PLOT_PARAMS):
    """Add a bold lowercase panel letter (a, b, ...) at the top-left of an axes."""
    ax.text(
        params["panel_label_x"], params["panel_label_y"], label,
        transform=ax.transAxes,
        fontsize=params["panel_label_size"],
        fontweight=params["panel_label_weight"],
        va="top", ha="right",
    )


def add_mosaic_panel_labels(axd, letters=None, params=PLOT_PARAMS):
    """Letter every cell of a ``subplot_mosaic`` dict (a, b, c, ...).

    ``axd`` is the ``{label: ax}`` mapping returned by ``plt.subplot_mosaic``.
    By default each cell is labeled with its own mosaic key; pass ``letters``
    (a ``{mosaic_key: letter}`` map) to override (e.g. when mosaic keys are not
    already the panel letters you want printed).
    """
    for key, ax in axd.items():
        add_panel_label(ax, (letters or {}).get(key, key), params=params)
