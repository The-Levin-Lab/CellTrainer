"""Central registry of every figure's label / title / legend text."""
from plots._base import FigureSpec
from plots import dff as _dff
from plots import clustering as _clustering
from plots import average_peak as _avg
from plots import correlation_distance as _corr
from plots import response_violins as _violins
from plots import train_dynamics as _train_dyn
from plots import nrk_hardware_log as _nrk_hw

FIGURES = {}


def _add(key, spec):
    FIGURES[key] = spec


# =============================================================================
# ΔF/F₀  (plots/dff.py)
# =============================================================================
# Shared standalone suptitle for the decomposed corrected / ΔF/F₀ trace panels
_SUP_DFF = "{exp_name} / {ch} — {cell_str}, {n_stims} stims"
_LEGEND_DFF_TRACE = {"mean": "Mean"}

_add("dff_raw", FigureSpec(
    id="{ch}_dff_raw{subset_suffix}", analysis="dff", scope="channel_subset",
    render=_dff.render_dff_trace,
    title="Corrected fluorescence",
    xlabel="Time (min)", ylabel="Corrected fluorescence",
    suptitle=_SUP_DFF, legend=_LEGEND_DFF_TRACE,
))
_add("dff_norm", FigureSpec(
    id="{ch}_dff_norm{subset_suffix}", analysis="dff", scope="channel_subset",
    render=_dff.render_dff_trace,
    title="ΔF/F₀  ({f0_note})",
    xlabel="Time (min)", ylabel="Fluorescence (ΔF/F₀)",
    suptitle=_SUP_DFF, legend=_LEGEND_DFF_TRACE,
))
_add("dff_mean_pooled_responders", FigureSpec(
    id="dff_mean_pooled_responders", analysis="dff", scope="experiment",
    render=_dff.render_dff_mean_pooled,
    title="Mean fluorescence of responder cells ({cell_line})",
    xlabel="Time (min)", ylabel="Fluorescence (ΔF/F₀)",
    legend={"sem": "±1 s.e.m.", "mean": "Pooled mean ({n_total} cells)"},
))
# Cadence-thinned experiments, every frame kept (Fig 8 trace, display only)
_add("dff_mean_pooled_responders_unthinned", FigureSpec(
    id="dff_mean_pooled_responders_unthinned", analysis="dff",
    scope="experiment", render=_dff.render_dff_mean_pooled,
    title="Mean fluorescence of responder cells ({cell_line})",
    xlabel="Time (min)", ylabel="Fluorescence (ΔF/F₀)",
    legend={"sem": "±1 s.e.m.", "mean": "Pooled mean ({n_total} cells)"},
))
# Exploratory: experiments with "exploratory_figures" only
_add("dff_pooled_traces", FigureSpec(
    id="dff_pooled_traces", analysis="dff", scope="experiment",
    render=_dff.render_dff_pooled_traces,
    title="{exp_name} — pooled ΔF/F₀ traces, all cells\n[{per_ch_str}]",
    xlabel="Time (min)", ylabel="ΔF/F₀  (pooled across channels)",
    legend={"mean": "Pooled mean ({n_total} cells)"},
))

# Standalone only (no mosaic uses them). Experiments that set
# "responder_trace_figures": every weak responder over every responder
_add("responder_traces", FigureSpec(
    id="{ch}_responder_traces", analysis="dff", scope="channel",
    render=_dff.render_responder_traces, nrows=2,
    title="{group} (n = {n_cells} cells)",
    xlabel="Time (min)", ylabel="Fluorescence (ΔF/F₀)",
    suptitle="{exp_name} / {ch} — ΔF/F₀ of every weak responder and responder",
    legend={"weak_responders": "Weak responders", "responders": "Responders",
            "sem": "±1 s.e.m.", "mean": "Mean"},
))
# Experiments that set "filter_dead_frames": one panel per chamber
_add("background_dead_frames", FigureSpec(
    id="background_dead_frames", analysis="dff", scope="experiment",
    render=_dff.render_background, nrows="n_chambers",
    title="{chamber}: interpolated frames {frame_list}",
    xlabel="Frame", ylabel="Background fluorescence (a.u.)",
    suptitle="{exp_name} — sampled background per frame, interpolated dead frames",
    legend={"chamber": "Chamber {letter}",
            "bg": "Sampled background",
            "median": "Rolling median ({window} frames)",
            "dead": "Interpolated frame (> {mad_k:g} robust s.d. from the median)",
            "dead_listed": "Interpolated frame (bad-frames list)"},
))


# =============================================================================
# Clustering — PCA + UMAP  (plots/clustering.py)
# =============================================================================
_SUP_CLUSTERING = "{exp_name} / {ch_label} — PCA + UMAP (no clustering, n={n_cells})"
_LEGEND_CLUSTERING = {"responders": "Responders", "weak_responders": "Weak responders"}

_add("pooled_pca_only", FigureSpec(
    id="pooled_pca_only", analysis="clustering", scope="experiment",
    render=_clustering.render_pca_only,
    title="PCA: PC1 vs. PC2",
    xlabel="PC1 ({evr0_pct:.1f}% of variance)",
    ylabel="PC2 ({evr1_pct:.1f}% of variance)",
    suptitle=_SUP_CLUSTERING,
    legend=_LEGEND_CLUSTERING,
))
_add("pooled_umap_only", FigureSpec(
    id="pooled_umap_only", analysis="clustering", scope="experiment",
    render=_clustering.render_umap_only,
    title="UMAP embedding",
    xlabel="UMAP 1", ylabel="UMAP 2",
    suptitle=_SUP_CLUSTERING,
    legend=_LEGEND_CLUSTERING,
))


# =============================================================================
# Average peak  (plots/average_peak.py) — DMSO experiments only
# =============================================================================
_add("average_peak_responders_stim8", FigureSpec(
    id="average_peak_responders_stim8", analysis="average_peak",
    scope="experiment", render=_avg.render_average_peak_stim8,
    title="Mean response to stimulus #8 ({cell_line})",
    xlabel="Time since stimulus onset (min)", ylabel="Fluorescence (ΔF/F₀)",
    legend={"band": "±1 s.e.m.",
            "mean": "Average peak (n = {n_seg} responders)"},
))
# Cadence-thinned experiments, every frame kept (Fig 8 trace, display only)
_add("average_peak_responders_stim8_unthinned", FigureSpec(
    id="average_peak_responders_stim8_unthinned", analysis="average_peak",
    scope="experiment", render=_avg.render_average_peak_stim8,
    title="Mean response to stimulus #8 ({cell_line})",
    xlabel="Time since stimulus onset (min)", ylabel="Fluorescence (ΔF/F₀)",
    legend={"band": "±1 s.e.m.",
            "mean": "Average peak (n = {n_seg} responders)"},
))


# =============================================================================
# Correlation vs distance  (plots/correlation_distance.py)
# =============================================================================
_CORR_CAVEAT = "{caveat}"   # cached inferential_caveat string, via fill
# Fit lines take their Mantel labels from the cache; the shaded bands are
# ±1 standard error of the fitted line
_LEGEND_CORR = {"band": "±1 s.e. of fit"}

_add("corr_vs_dist_channel_pearson", FigureSpec(
    id="{ch}_corr_vs_dist_pearson",
    analysis="correlation_distance", scope="channel",
    render=_corr.render_corr_vs_dist_channel,
    title="Pairwise Pearson r vs. distance: chamber {chamber}",
    xlabel="Pairwise distance (μm)", ylabel="Pearson r ({window_label})",
    # Lines carry the Mantel p and its Holm-adjusted p; the title names the test
    legend={**_LEGEND_CORR, "test": "Mantel test, {n_perm} permutations"},
    caveat=_CORR_CAVEAT,
))
_add("corr_vs_dist_combined_pearson", FigureSpec(
    id="corr_vs_dist_combined_pearson",
    analysis="correlation_distance", scope="experiment",
    render=_corr.render_corr_vs_dist_combined,
    title="Pairwise Pearson r vs. distance",
    xlabel="Pairwise distance (μm)", ylabel="Pearson r ({window_label})",
    # Lines carry the t-test p and its Holm-adjusted p; the title names the test
    legend={**_LEGEND_CORR,
            "test": "t-test of per-chamber Mantel r vs 0 (n = {n_chambers} chambers)"},
    caveat=_CORR_CAVEAT,
))
# Standalone only (no mosaic uses it). Experiments that set
# "sliding_corr_window_minutes": all pairs, responders' pairs, weak responders'
_add("sliding_corr", FigureSpec(
    id="{ch}_sliding_corr", analysis="correlation_distance", scope="channel",
    render=_corr.render_sliding_corr, nrows=3,
    title="{group} (n = {n_cells} cells, {n_pairs:,} pairs)",
    xlabel="Window center (min)", ylabel="Pearson r",
    suptitle="{exp_name} / {ch} — pairwise Pearson r in a sliding "
             "{window_min:g}-min window ({step_min:.3g}-min step, "
             "{frames_per_window} frames per window)",
    legend={"all": "All cells", "RR": "Responders only",
            "WW": "Weak responders only",
            "sem": "±1 s.e.m.", "mean": "Mean"},
))


# =============================================================================
# Response violins  (plots/response_violins.py) — DMSO experiments
# =============================================================================
_add("response_violin", FigureSpec(
    id="pooled_response_violin_{metric}_dff{subset_suffix}", analysis="response_violins",
    scope="experiment", render=_violins.render_violin,
    title="{exp_name} — pooled per-stimulus {metric} ({title_core})",
    xlabel="Stimulus onset (min)", ylabel="{y_label}",
    legend={"mean": "Mean", "median": "Median"}, figsize=(6.5, 4.5),
))
_add("response_violin_split", FigureSpec(
    id="pooled_response_violin_{metric}_dff_split", analysis="response_violins",
    scope="experiment", render=_violins.render_split_violin,
    title="{exp_name} — pooled per-stimulus {metric}, weak responders vs responders ({title_core})",
    xlabel="Stimulus onset (min)", ylabel="{y_label}",
    legend={"weak_responders": "Weak responders", "responders": "Responders",
            "median": "Median (responders)", "mean": "Mean (responders)"},
    figsize=(6.5, 4.5),
))


# =============================================================================
# Cadence-matched train dynamics  (plots/train_dynamics.py) — DMSO experiments
# =============================================================================
# Train means reuse the preprint-v1 Figure 6D renderer (plots/response_violins.py)
_SUP_TRAIN_DYN = "{exp_name} ({cells_label}) — cadence-matched trains, mean ± s.e.m. over cells"
_LEGEND_TRAIN_DYN = {"rep": "Chamber {rep_letter}", "chance": "No trend"}

_add("train_dyn_height", FigureSpec(
    id="train_dynamics_height{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_violins.render_train_means,
    title="Height",
    xlabel="Stimulus train", ylabel="Response height (ΔF/F₀, max − baseline)",
    suptitle=_SUP_TRAIN_DYN, legend=_LEGEND_TRAIN_DYN,
))
_add("train_dyn_width", FigureSpec(
    id="train_dynamics_width{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_violins.render_train_means,
    title="Width",
    xlabel="Stimulus train", ylabel="Response width (min)",
    suptitle=_SUP_TRAIN_DYN, legend=_LEGEND_TRAIN_DYN,
))
_add("train_dyn_net_height", FigureSpec(
    id="train_dynamics_net_height{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_violins.render_train_means,
    title="Net height",
    xlabel="Stimulus train", ylabel="New maxima − new minima per train",
    suptitle=_SUP_TRAIN_DYN, legend=_LEGEND_TRAIN_DYN,
))
_add("train_dyn_net_width", FigureSpec(
    id="train_dynamics_net_width{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_violins.render_train_means,
    title="Net width",
    xlabel="Stimulus train", ylabel="New width maxima − minima per train",
    suptitle=_SUP_TRAIN_DYN, legend=_LEGEND_TRAIN_DYN,
))
_add("train_dyn_returns", FigureSpec(
    id="train_dynamics_returns{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_violins.render_train_means,
    title="Returns to baseline",
    xlabel="Stimulus train", ylabel="Pulses returning to baseline per train",
    suptitle=_SUP_TRAIN_DYN, legend=_LEGEND_TRAIN_DYN,
))
_add("train_dyn_anticipation", FigureSpec(
    id="train_dynamics_anticipation{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_violins.render_train_means,
    title="Anticipation",
    xlabel="Rest after train", ylabel="Rest z-score 10 min after last peak",
    suptitle=_SUP_TRAIN_DYN,
    legend={"rep": "Chamber {rep_letter}", "chance": "Rest mean"},
))
for _measure, _title, _xlabel, _ylabel, _legend, _render in (
    ("height", "Height", "Stimulus train", "Response height (ΔF/F₀, max − baseline)",
     _LEGEND_TRAIN_DYN, _train_dyn.render_train_superplot),
    ("width", "Width", "Stimulus train", "Response width (min)",
     _LEGEND_TRAIN_DYN, _train_dyn.render_train_superplot),
    ("returns", "Returns to baseline", "Stimulus train",
     "Cells (%) by pulses returning to baseline",
     _LEGEND_TRAIN_DYN, _train_dyn.render_returns_stack),
    ("anticipation", "Anticipation", "Rest after train", "Rest z-score 10 min after last peak",
     {"rep": "Chamber {rep_letter}", "chance": "Rest mean"},
     _train_dyn.render_train_superplot),
):
    _add(f"train_dyn_{_measure}_cells", FigureSpec(
        id=f"train_dynamics_{_measure}_cells{{subset_suffix}}", analysis="train_dynamics",
        scope="experiment", render=_render,
        title=_title, xlabel=_xlabel, ylabel=_ylabel,
        suptitle=_SUP_TRAIN_DYN, legend=_legend,
    ))
for _measure, _title, _ylabel in (
    ("net_height", "Net height", "New maxima − new minima per train"),
    ("net_width", "Net width", "New width maxima − minima per train"),
):
    _add(f"train_dyn_{_measure}_bars", FigureSpec(
        id=f"train_dynamics_{_measure}_bars{{subset_suffix}}", analysis="train_dynamics",
        scope="experiment", render=_train_dyn.render_train_bars,
        title=_title, xlabel="Stimulus train", ylabel=_ylabel,
        suptitle=_SUP_TRAIN_DYN, legend=_LEGEND_TRAIN_DYN,
    ))
_add("train_dyn_pulse_wells", FigureSpec(
    id="train_dynamics_pulse_profile_wells{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_train_dyn.render_pulse_profile,
    title="Height per pulse",
    xlabel="Pulse within train", ylabel="Response height (ΔF/F₀, max − baseline)",
    suptitle=_SUP_TRAIN_DYN, legend={"line": "Chamber {rep_letter}"},
))
_add("train_dyn_pulse_wells_width", FigureSpec(
    id="train_dynamics_pulse_profile_wells_width{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_train_dyn.render_pulse_profile,
    title="Width per pulse",
    xlabel="Pulse within train", ylabel="Response width (min)",
    suptitle=_SUP_TRAIN_DYN, legend={"line": "Chamber {rep_letter}"},
))
_add("train_dyn_pulse_mean", FigureSpec(
    id="train_dynamics_pulse_profile_mean{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_train_dyn.render_pulse_profile,
    title="{cells_label}",
    xlabel="Pulse within train", ylabel="Response height (ΔF/F₀, max − baseline)",
    suptitle="{exp_name} — cadence-matched height per pulse, "
             "mean ± s.e.m. across {n_wells} wells",
))
_add("train_dyn_within_train", FigureSpec(
    id="train_dynamics_within_train{subset_suffix}", analysis="train_dynamics",
    scope="experiment", render=_train_dyn.render_within_train_curves,
    title="{cells_label}",
    xlabel="Pulse within train", ylabel="Height / pulse 1 of the train",
    suptitle="{exp_name} — cadence-matched within-train curves, "
             "mean ± s.e.m. across {n_wells} wells",
    legend={"train": "Train {train_num}"},
))


# =============================================================================
# NRK hardware-feedback luminosity log  (plots/nrk_hardware_log.py) — NRK only
# =============================================================================
_add("nrk_hardware_log", FigureSpec(
    id="{ch}_hw_lum_log", analysis="nrk_hardware_log", scope="channel",
    render=_nrk_hw.render_nrk_hardware_log, figsize=(6.5, 2.8),
    title="Controlled mean fluorescence chamber {chamber}",
    xlabel="Time (min)", ylabel="Fluorescence (a.u.)",
    legend={
        "setpoint_band": "Setpoint {sp:.2f}",
        "mean": "Mean fluorescence",
        "acid": "Acidic pulse ({secs} s)",
    },
))
