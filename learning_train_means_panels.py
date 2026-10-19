"""
Correct for train 2 and 3 frame rate differences in C2C12 replicates.
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np 
from matplotlib.lines import Line2D  

sys.path.insert(0, "SCRIPTS/preprint_analysis")
import load_supplement 
import analyze_learning_scores as als 
import analyze_response_violins as arv 
from common.baseline_window import ( 
    per_cell_response_delta_with_baseline,
    prestim_baseline_values,
)
from common.config import LEARNING_STIMS_PER_TRAIN as K
from common.io_paths import load_analysis_cache
from common.stats import one_sample_t_dz
from common.time_axis import frames_to_min, response_window_frames
from plots.response_violins import _sig_stars

warnings.filterwarnings("ignore", category=RuntimeWarning)

PLOT_PARAMS = {
    "figsize": (13, 19.5),
    "dpi": 300,
    "height_ratios": [1, 1, 0.42, 0.9, 0.5],
    "suptitle_fontsize": 16,
    "title_fontsize": 11.5,
    "title_fontweight": "bold",
    "axis_label_fontsize": 10.5,
    "legend_fontsize": 10.5,
    "table_fontsize": 9.5,
    "colors": ["#4a148c", "#8e24aa", "#ce93d8"],  # replicate purples
    "linewidth": 2.4,
    "marker": "D",
    "markersize": 7.5,
    "markeredgecolor": "#222222",
    "markeredgewidth": 0.7,
    "capsize": 4,
    "elinewidth": 1.2,
    "x_offset": 0.06,          # horizontal dodge so the error bars don't overlap
    "bracket_color": "#222222",
    "bracket_linewidth": 1.4,
    "star_fontsize": 11,
    "chance_color": "#888888",
    "chance_linestyle": "--",
    "sig_cell_color": "#fff3c4",
    "chance_star_fontsize": 13,
    "chance_star_offset": 0.02,        # fraction of the y-span above the train's highest error bar
    "profile_train_gap": 0.8,          # extra x spacing between trains in the per-pulse row
    "profile_markersize": 6,
    "rest_color": "#ececec",           # shading of the rest between trains in the per-pulse row
    "rest_label_color": "#777777",
    "panel_letter_fontsize": 18,
    "panel_letter_offset": (-50, 4),   # points from the axes' top-left corner (plot panels)
    "table_letter_offset": (0, 4),     # the table spans the row, so its letter sits at its left edge
    "rep_figsize": (11, 9.5),          # replicate-mean per-pulse figure (two rows)
    "rep_color": "#8e24aa",            # line in the replicate-mean figure
    "rest_linestyle": ":",             # connector across the rest between trains
    "hab_figsize": (7.5, 10.5),        # within-train habituation-curve figure (two rows)
    "train_colors": ["#9ecae1", "#4292c6", "#08306b"],   # train 1 light -> train 3 dark
    "hab_marker": "o",
    "hab_x_offset": 0.07,              # horizontal dodge between trains
    "hab_star_dx": 0.2,                # x distance of a train's label past its last pulse
    "hab_star_min_gap": 0.05,          # min vertical gap between labels, fraction of the y-span
    "hab_x_right": 0.55,               # x room right of the last pulse for the labels
}

EXP = "c2c12_dmso_09APR26"
CELLS = sys.argv[1] if len(sys.argv) > 1 else "responders"   # "all" or "responders"
CELLS_NAMES = {"all": ("All cells", "cells"),
               "responders": ("Responders-only", "responder cells")}
CELLS_LABEL, CELLS_NOUN = CELLS_NAMES[CELLS]
_SUFFIX = "" if CELLS == "all" else "_responders"
_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, f"learning_train_means_panels{_SUFFIX}.png")
OUT_REP = os.path.join(_HERE, "learning_pulse_rep_means.png")
OUT_HAB = os.path.join(_HERE, "habituation_curves.png")
REP_ERR = "sem"                 # error across the per-well means in OUT_REP: "sem" or "sd"
FAST_FRAME_S = 30               # gaps below this set the acquisition grid step (~21 s)
TEMPLATE_SPAN = 15.0            # minutes either side of a train-1 pulse copied as its template
CHANCE_NET = 0.0   # no trend: new maxima and new minima equally likely, so their difference is 0

PANELS = [
    ("height", "Height", "dF/F0 (max − baseline)"),
    ("width", "Width", "Width (min)"),
    ("net", "Sensitization − habituation, height", "New maxima − new minima per train"),
    ("net_w", "Sensitization − habituation, width", "New width maxima − minima per train"),
]
METRIC_KEYS = ("height", "width")
COUNT_KEYS = ("net", "net_w")
COUNT_SOURCE = {"net": "height", "net_w": "width"}


# =============================================================================
# Per-pulse measurements, (n_stims, n_cells) per measure
# =============================================================================
def load_well(state, ch, cfg, resp=None):
    """dF/F0 matrix, frame times (min), stim columns and the pipeline's width cap."""
    values, df, _, frame_to_col = arv._build_signal_matrix(state, EXP, ch, cfg, signal="dff")
    rows = np.arange(values.shape[0])
    if resp is not None:
        assert list(df.index) == list(resp["cell_ids"][ch]), f"{ch}: mask cell order differs"
        rows = np.flatnonzero(resp["masks"][ch])
        values = values[rows]
    n_cols = values.shape[1]
    mins = np.asarray(frames_to_min(state, EXP, ch, np.arange(n_cols)), float)
    stim_cols = [frame_to_col[p] for p in cfg["stim_frames"][ch]]
    # Width cap: same uniform cap as analyze_response_violins
    cap_cols = int(np.min(np.diff(stim_cols)))
    return {"values": values, "mins": mins, "stim_cols": stim_cols, "cap_cols": cap_cols,
            "window": response_window_frames(state, EXP, ch, cfg), "rows": rows}


def pattern_per_stim(w):
    """Trains 2-3 thinned to copy train 1's frame pattern, then the pipeline's frame-count windows."""
    values, mins, stim_cols, (lo, hi) = w["values"], w["mins"], w["stim_cols"], w["window"]
    gaps_s = 60 * np.diff(mins)
    grid_s = np.median(gaps_s[gaps_s < FAST_FRAME_S])
    grid = np.concatenate([[0], np.cumsum(np.round(gaps_s / grid_s))]).astype(int)
    out = {m: np.full((len(stim_cols), values.shape[0]), np.nan) for m in METRIC_KEYS}
    spans = []
    for i, sc in enumerate(stim_cols):
        sc1 = stim_cols[i % K]
        template = grid[np.abs(mins - mins[sc1]) <= TEMPLATE_SPAN] - grid[sc1]
        keep = np.flatnonzero(np.isin(grid - grid[sc], template))
        j = int(np.searchsorted(keep, sc))
        sub, sub_min = values[:, keep], mins[keep]
        cap = min(j + w["cap_cols"], keep.size - 1)
        base = prestim_baseline_values(sub, j, n_pre=arv._PRESTIM_BASELINE_FRAMES)
        out["height"][i], out["width"][i] = per_cell_response_delta_with_baseline(
            sub, j, "increase", (lo, hi), base,
            return_width=True, cap_col=cap, frame_to_min_fn=lambda f: sub_min[np.asarray(f)],
        )
        m0 = sub_min[j]
        spans.append((sub_min[j + hi - 1] - m0,
                      m0 - sub_min[j - arv._PRESTIM_BASELINE_FRAMES],
                      sub_min[cap] - m0))
    return out, np.array(spans)


# =============================================================================
# Per-cell train values and tests
# =============================================================================
def cell_train_values(key, ps):
    """(n_cells, n_trains) per-cell value of measure."""
    if key in METRIC_KEYS:
        n_stims, n_cells = ps[key].shape
        return np.nanmean(ps[key].reshape(n_stims // K, K, n_cells), axis=1).T
    # Net trend score: new running maxima minus new running minima, per train
    src = ps[COUNT_SOURCE[key]]
    n_max = als._score_running_extremum(src, mode="max")[1]
    n_min = als._score_running_extremum(src, mode="min")[1]
    return (n_max - n_min).T.astype(float)


def sem(x):
    x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan


def summarize(key, per_well):
    """Train means, SEMs and tests for one measure."""
    vals = [cell_train_values(key, ps) for ps in per_well]
    means = np.vstack([np.nanmean(a, axis=0) for a in vals]) # (n_wells, n_trains)
    sems = np.vstack([[sem(a[:, t]) for t in range(a.shape[1])] for a in vals])
    diffs = means[:, -1] - means[:, 0]
    # Net trend scores: each train's per-well means against the no-trend level
    p_chance = ([one_sample_t_dz(means[:, t] - CHANCE_NET)["p_value"]
                 for t in range(means.shape[1])] if key in COUNT_KEYS else None)
    return {"means": means, "sems": sems, "n_cells": [a.shape[0] for a in vals],
            "diffs": diffs, "p_diff": one_sample_t_dz(diffs)["p_value"], "p_chance": p_chance}


# =============================================================================
# Data
# =============================================================================
experiments, state = load_supplement.load_state("supplement", experiments=[EXP])
cfg = experiments[EXP]
chans = cfg["channels"]


def corrected_per_stim(cells):
    """Corrected per-stim matrices and window spans for each well, over ``cells``."""
    # responders.pkl is still stamped ANALYSIS_VERSION 1. The v1 -> v2 bump was for the
    # learning_scores schema and leaves a one-experiment responder run unchanged, so skip the check.
    resp = (load_analysis_cache(EXP, "responders", require_version=None)["data"]
            if cells == "responders" else None)
    wells = [load_well(state, ch, cfg, resp) for ch in chans]
    pattern = [pattern_per_stim(w) for w in wells]
    # Train 1 keeps all its frames, so its values must equal the pipeline's
    for ch, w, (ps, _) in zip(chans, wells, pattern):
        for m in METRIC_KEYS:
            tm, _ = arv._per_train_cell_means(state, EXP, ch, cfg, metric=m, signal="dff")
            assert np.allclose(tm[w["rows"], 0], cell_train_values(m, ps)[:, 0], equal_nan=True), \
                f"{cells} {ch} {m}: train 1 != pipeline"
    return pattern


pattern = corrected_per_stim(CELLS)
per_stim = [ps for ps, _ in pattern]
print("Minutes covered, mean over the train's pulses (response window / baseline / width cap):")
for ch, (_, spans) in zip(chans, pattern):
    print(f"  {ch}: " + "   ".join(
        f"T{t + 1} " + " / ".join(f"{s:.2f}" for s in spans[t * K:(t + 1) * K].mean(axis=0))
        for t in range(spans.shape[0] // K)))

results = {k: summarize(k, per_stim) for k, _, _ in PANELS}

# =============================================================================
# Figure
# =============================================================================
P = PLOT_PARAMS
# (row, column) of each measure's panel
SLOTS = {"height": (0, 0), "width": (0, 1), "net": (1, 0), "net_w": (1, 1)}

fig = plt.figure(figsize=P["figsize"], dpi=P["dpi"])
gs = fig.add_gridspec(len(P["height_ratios"]), 2, height_ratios=P["height_ratios"])


def draw(ax, res, colors, key, title, ylabel):
    n_tr = res["means"].shape[1]
    train_x = np.arange(n_tr)
    for ci in range(res["means"].shape[0]):
        dx = (ci - (res["means"].shape[0] - 1) / 2) * P["x_offset"]
        ax.errorbar(
            train_x + dx, res["means"][ci], yerr=res["sems"][ci],
            color=colors[ci % len(colors)],
            linewidth=P["linewidth"], marker=P["marker"], markersize=P["markersize"],
            markeredgecolor=P["markeredgecolor"], markeredgewidth=P["markeredgewidth"],
            capsize=P["capsize"], elinewidth=P["elinewidth"],
        )
    if key in COUNT_KEYS:
        ax.axhline(CHANCE_NET, color=P["chance_color"], linestyle=P["chance_linestyle"],
                   linewidth=1)
    ax.set_xticks(train_x)
    ax.set_xticklabels([f"Train {i + 1}" for i in train_x])
    ax.set_xlabel("Stimulus train", fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel, fontsize=P["axis_label_fontsize"])
    ax.set_title(title, fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
    ax.spines[["top", "right"]].set_visible(False)


def panel_letter(ax, letter, offset):
    """Bold panel letter placed ``offset`` points from the axes' top-left corner."""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=offset,
                textcoords="offset points", ha="left", va="bottom",
                fontsize=P["panel_letter_fontsize"], fontweight=P["title_fontweight"])


def chance_stars(ax, res, span):
    """Star above each train whose per-well mean net score differs from 0 (p < 0.05)."""
    for t, p in enumerate(res["p_chance"]):
        if p < 0.05:
            y = np.nanmax(res["means"][:, t] + res["sems"][:, t])
            ax.text(t, y + span * P["chance_star_offset"], _sig_stars(p),
                    ha="center", va="bottom", fontsize=P["chance_star_fontsize"],
                    fontweight=P["title_fontweight"])


def bracket(ax, res, y_top, span):
    """T1 -> T3 bracket with the replicate-level t-test, as in the pipeline figure."""
    n_tr = res["means"].shape[1]
    ax.plot([0, n_tr - 1], [y_top, y_top],
            color=P["bracket_color"], linewidth=P["bracket_linewidth"])
    ax.text((n_tr - 1) / 2.0, y_top + span * 0.02,
            f"T3−T1: {_sig_stars(res['p_diff'])} (p={res['p_diff']:.3g})",
            ha="center", va="bottom", fontsize=P["star_fontsize"],
            fontweight=P["title_fontweight"])


letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ") # PANELS order
for key, name, ylabel in PANELS:
    ax = fig.add_subplot(gs[SLOTS[key]])
    res = results[key]
    draw(ax, res, P["colors"], key, name, ylabel)
    panel_letter(ax, next(letters), P["panel_letter_offset"])
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    bracket(ax, res, y1 + span * 0.06, span)
    if key in COUNT_KEYS:
        chance_stars(ax, res, span)
    ax.set_ylim(y0, y1 + span * 0.2)

# Legend row under the net trend panels: replicate legend on the left, notes on the right
lax = fig.add_subplot(gs[2, :])
lax.axis("off")
rep_handles = []
for ci in range(len(chans)):
    n = results["height"]["n_cells"][ci]
    rep_handles.append(Line2D([], [], color=P["colors"][ci], linewidth=P["linewidth"],
                              marker=P["marker"], markersize=P["markersize"],
                              markeredgecolor=P["markeredgecolor"],
                              label=f"Rep {ci + 1} (n={n})"))
rep_handles.append(Line2D([], [], color=P["chance_color"], linestyle=P["chance_linestyle"],
                          label=f"No trend ({CHANCE_NET:.0f})"))
lax.legend(handles=rep_handles, loc="center", bbox_to_anchor=(0.2, 0.5), ncol=1,
           fontsize=P["legend_fontsize"], frameon=False,
           title=f"Wells (replicates); points = mean over {CELLS_NOUN} ± SEM");
lax.text(0.68, 0.5,
         "Frame-rate correction: trains 2–3 thinned to copy each well's\n"
         "train-1 frame pattern (pulse k ← train-1 pulse k); then the pipeline's\n"
         "13-frame window, 5-frame baseline and width cap, which now cover\n"
         "the same minutes in every train. Train 1 is unchanged.\n"
         "Net trend = new maxima − new minima within the train.\n"
         "Star above a single train (net trend panels): that train's mean\n"
         "score differs from 0, one-sample t-test of the three per-well\n"
         "means, two-sided, p < 0.05.",
         transform=lax.transAxes, ha="center", va="center", fontsize=P["legend_fontsize"] - 0.5)

# Per-pulse height profile, one line per well: within-train ramp and carry-over across rests
n_pulses = per_stim[0]["height"].shape[0]
n_trains = n_pulses // K
pulse_x = np.arange(n_pulses) + (np.arange(n_pulses) // K) * P["profile_train_gap"]


def train_labels(ax):
    """'Train t' over each group of pulses and a shaded, labelled rest between trains."""
    for t in range(n_trains):
        grp = pulse_x[t * K:(t + 1) * K]
        ax.text(grp.mean(), 0.97, f"Train {t + 1}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=P["axis_label_fontsize"],
                fontweight=P["title_fontweight"])
        if t:
            lo, hi = pulse_x[t * K - 1] + 0.45, grp[0] - 0.45
            ax.axvspan(lo, hi, color=P["rest_color"], linewidth=0, zorder=0)
            ax.text((lo + hi) / 2, 0.97, "rest", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=P["axis_label_fontsize"] - 1,
                    color=P["rest_label_color"], style="italic")
    ax.set_xticks(pulse_x)
    ax.set_xticklabels([str(i % K + 1) for i in range(n_pulses)])
    ax.set_xlabel("Pulse within train", fontsize=P["axis_label_fontsize"])
    ax.spines[["top", "right"]].set_visible(False)


ax = fig.add_subplot(gs[3, :])
for ci, ps in enumerate(per_stim):
    h = ps["height"]
    mu, err = np.nanmean(h, axis=1), np.array([sem(row) for row in h])
    color = P["colors"][ci % len(P["colors"])]
    for t in range(n_trains):
        sl = slice(t * K, (t + 1) * K)
        ax.errorbar(
            pulse_x[sl], mu[sl], yerr=err[sl], color=color, linewidth=P["linewidth"],
            marker=P["marker"], markersize=P["profile_markersize"],
            markeredgecolor=P["markeredgecolor"], markeredgewidth=P["markeredgewidth"],
            capsize=P["capsize"] - 1, elinewidth=P["elinewidth"],
        )
        if t:
            # Last pulse of the previous train to first pulse of this one, across the rest
            a, b = t * K - 1, t * K
            ax.plot(pulse_x[[a, b]], mu[[a, b]], color=color, linewidth=P["linewidth"],
                    linestyle=P["rest_linestyle"], zorder=1)
train_labels(ax)
ax.set_ylabel(PANELS[0][2], fontsize=P["axis_label_fontsize"])
ax.set_title("Height per pulse", fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
panel_letter(ax, next(letters), P["panel_letter_offset"])
y0, y1 = ax.get_ylim()
ax.set_ylim(y0, y1 + (y1 - y0) * 0.1)

# Results table
tax = fig.add_subplot(gs[4, :])
tax.axis("off")
panel_letter(tax, next(letters), P["table_letter_offset"])
rows, sig = [], []
for key, name, _ in PANELS:
    r = results[key]
    rows.append([name, ", ".join(f"{d:+.2g}" for d in r["diffs"]), f"{r['p_diff']:.3g}"])
    sig.append([False, False, r["p_diff"] < 0.05])
tbl = tax.table(
    cellText=rows,
    colLabels=["Measure", "T3 − T1 per well", "p"],
    bbox=[0.0, 0.0, 1.0, 1.0], cellLoc="center",
    colWidths=[0.30, 0.45, 0.25],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(P["table_fontsize"])
for i, row in enumerate(sig):
    for j, s in enumerate(row):
        if s:
            tbl[i + 1, j].set_facecolor(P["sig_cell_color"])
tax.set_title("One-sample t-test of T3 − T1 across wells (n=3), two-sided,\n"
              "uncorrected for multiple tests; shaded = p < 0.05",
              fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])

fig.suptitle(f"{EXP} ({CELLS_LABEL}): per-replicate train means,\n"
             "frame-rate-corrected measurement",
             fontsize=P["suptitle_fontsize"], fontweight=P["title_fontweight"])
plt.tight_layout(rect=[0, 0, 1, 0.97]);
fig.savefig(OUT, dpi=P["dpi"])

# =============================================================================
# Figure 2: per-pulse height, mean across wells
# =============================================================================
REP_CELLS = ("all", "responders")   # one row each, top to bottom
rep_fig, rep_axes = plt.subplots(len(REP_CELLS), 1, figsize=P["rep_figsize"], dpi=P["dpi"])
err_label = {"sem": "SEM", "sd": "SD"}[REP_ERR]
color = P["rep_color"]
rep_mu = {}
rep_ps = {}   # per-stim matrices per cell set, reused by figure 3
for ax, cells, letter in zip(rep_axes, REP_CELLS, "ABCDEFGH"):
    cell_ps = per_stim if cells == CELLS else [ps for ps, _ in corrected_per_stim(cells)]
    rep_ps[cells] = cell_ps
    # (n_wells, n_pulses): each well's mean over cells, then mean and spread across wells
    well_means = np.vstack([np.nanmean(ps["height"], axis=1) for ps in cell_ps])
    mu = well_means.mean(axis=0)
    err = well_means.std(axis=0, ddof=1)
    if REP_ERR == "sem":
        err = err / np.sqrt(well_means.shape[0])
    rep_mu[cells] = mu
    for t in range(n_trains):
        sl = slice(t * K, (t + 1) * K)
        ax.errorbar(
            pulse_x[sl], mu[sl], yerr=err[sl], color=color, linewidth=P["linewidth"],
            marker=P["marker"], markersize=P["profile_markersize"],
            markeredgecolor=P["markeredgecolor"], markeredgewidth=P["markeredgewidth"],
            capsize=P["capsize"] - 1, elinewidth=P["elinewidth"],
        )
        if t:
            # Last pulse of the previous train to first pulse of this one, across the rest
            a, b = t * K - 1, t * K
            ax.plot(pulse_x[[a, b]], mu[[a, b]], color=color, linewidth=P["linewidth"],
                    linestyle=P["rest_linestyle"], zorder=1)
    train_labels(ax)
    ax.set_ylabel(PANELS[0][2], fontsize=P["axis_label_fontsize"])
    n_cells = ", ".join(str(ps["height"].shape[1]) for ps in cell_ps)
    ax.set_title(f"{CELLS_NAMES[cells][0]} (n = {n_cells} per well)",
                 fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
    panel_letter(ax, letter, P["panel_letter_offset"])
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + (y1 - y0) * 0.1)
rep_fig.suptitle(f"{EXP}: frame-rate-corrected height per pulse,\n"
                 f"mean of {len(chans)} wells ± {err_label}; dotted = rest between trains",
                 fontsize=P["suptitle_fontsize"], fontweight=P["title_fontweight"])
rep_fig.tight_layout(rect=[0, 0, 1, 0.97]);
rep_fig.savefig(OUT_REP, dpi=P["dpi"])

# =============================================================================
# Figure 3: within-train habituation curves, height / pulse 1 of the train
# =============================================================================
pulses = np.arange(1, K + 1)
# Same rows as figure 2; ratios share a scale, so the rows share a y-axis
hab_fig, hab_axes = plt.subplots(len(REP_CELLS), 1, figsize=P["hab_figsize"], dpi=P["dpi"],
                                 sharey=True)
hab_curves = {}
hab_p = {}
for ax, cells, letter in zip(hab_axes, REP_CELLS, "ABCDEFGH"):
    cell_ps = rep_ps[cells]
    # (n_wells, n_trains, K): each well's mean height over cells per pulse, over its train's pulse 1
    H = np.array([np.nanmean(ps["height"], axis=1).reshape(n_trains, K) for ps in cell_ps])
    R = H / H[:, :, :1]
    # Curve shape per well and train: mean log ratio over pulses 2..K, 0 for a flat curve
    S = np.log(R[:, :, 1:]).mean(axis=2)
    for t in range(n_trains):
        hab_p[(cells, t)] = (S[:, t].mean(), one_sample_t_dz(S[:, t])["p_value"])
    for t, col in enumerate(P["train_colors"][:n_trains]):
        x = pulses + (t - (n_trains - 1) / 2) * P["hab_x_offset"]
        m = R[:, t].mean(axis=0)
        se = R[:, t].std(axis=0, ddof=1) / np.sqrt(R.shape[0])
        hab_curves[(cells, t)] = (m, se)
        ax.errorbar(x, m, yerr=se, color=col, linewidth=P["linewidth"], marker=P["hab_marker"],
                    markersize=P["markersize"], markeredgecolor=P["markeredgecolor"],
                    markeredgewidth=P["markeredgewidth"], capsize=P["capsize"],
                    elinewidth=P["elinewidth"], label=f"Train {t + 1}", zorder=3)
    ax.axhline(1, color=P["chance_color"], linestyle=P["chance_linestyle"], zorder=1)
    ax.set_xticks(pulses)
    ax.set_xlim(right=K + P["hab_x_right"])
    ax.set_xlabel("Pulse within train", fontsize=P["axis_label_fontsize"])
    ax.set_ylabel("Height / pulse 1 of the train", fontsize=P["axis_label_fontsize"])
    n_cells = ", ".join(str(ps["height"].shape[1]) for ps in cell_ps)
    ax.set_title(f"{CELLS_NAMES[cells][0]} (n = {n_cells} per well)",
                 fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
    ax.spines[["top", "right"]].set_visible(False)
    panel_letter(ax, letter, P["panel_letter_offset"])
hab_axes[0].legend(fontsize=P["legend_fontsize"], frameon=False, loc="upper left");
# Curve-shape label at each curve's end, after both rows are drawn so the shared y-limits are
# final; labels closer than hab_star_min_gap are pushed apart, keeping the trains' order
y0, y1 = hab_axes[0].get_ylim()
gap = (y1 - y0) * P["hab_star_min_gap"]
for ax, cells in zip(hab_axes, REP_CELLS):
    ends = sorted((hab_curves[(cells, t)][0][-1], t) for t in range(n_trains))
    placed = []
    for y, t in ends:
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.text(K + P["hab_star_dx"], y, _sig_stars(hab_p[(cells, t)][1]),
                color=P["train_colors"][t], ha="left", va="center",
                fontsize=P["chance_star_fontsize"], fontweight=P["title_fontweight"])
hab_fig.suptitle(f"{EXP}: frame-rate-corrected within-train response curves\n"
                 f"Mean ± SEM across wells (n={len(chans)}); "
                 "each well's curve is its mean over its cells\n"
                 "Label at curve end: mean log(height / pulse 1) over pulses 2–5 vs 0,\n"
                 "one-sample t-test across wells, two-sided",
                 fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
hab_fig.tight_layout();
hab_fig.savefig(OUT_HAB, dpi=P["dpi"])

for key, name, _ in PANELS:
    r = results[key]
    print(f"{name:34s} T3-T1 p {r['p_diff']:.3f}")
    if key in COUNT_KEYS:
        print(f"{'':34s}   vs {CHANCE_NET:.0f}: " + ", ".join(
            f"T{t + 1} {m:.2f} p={p:.3f}"
            for t, (m, p) in enumerate(zip(r["means"].mean(axis=0), r["p_chance"]))))
for cells, mu in rep_mu.items():
    print(f"{cells:10s} height per-pulse mean across wells: " + " ".join(f"{m:.3f}" for m in mu))
for (cells, t), (m, se) in hab_curves.items():
    print(f"{cells:10s} height / pulse 1, train {t + 1}: "
          + " ".join(f"{v:.2f}±{s:.2f}" for v, s in zip(m, se)))
for (cells, t), (s, p) in hab_p.items():
    print(f"{cells:10s} train {t + 1} curve shape, mean log ratio {s:+.3f} vs 0: p={p:.3f}")
print("wrote", OUT)
print("wrote", OUT_REP)
print("wrote", OUT_HAB)