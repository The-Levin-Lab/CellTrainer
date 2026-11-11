"""Write a caption-information ``.txt`` beside every saved mosaic PNG.

The mosaics are deliberately simplified.

    python SCRIPTS/preprint_analysis/make_mosaic_captions.py            # all saved mosaics
    python SCRIPTS/preprint_analysis/make_mosaic_captions.py nrk_chambers_dff_corr  # one
"""
import os
import sys

import numpy as np
from scipy.stats import linregress

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.config import EXPERIMENTS, LEARNING_STIMS_PER_TRAIN, OUT_ROOT   
from common.io_paths import load_analysis_cache   
from common.stats import holm_correction   
from common.stim_helpers import train_spacing_min   
from plots._base import sig_stars, title_of, xlabel_of, ylabel_of   
from plots.mosaics import MOSAICS, _find_instance, mosaic_filename, panel_letter   
from plots.correlation_distance import SPARSE_PAIRS
from plots.response_violins import _SPLIT_LOG_YMIN
from style import journal_text
from plots.train_dynamics import returns_shares   

def _known_experiments():
    cache_root = os.path.join(OUT_ROOT, "analysis_cache")
    if not os.path.isdir(cache_root):
        return []
    return sorted(
        d for d in os.listdir(cache_root)
        if os.path.isdir(os.path.join(cache_root, d))
    )


# =============================================================================
# Small formatters
# =============================================================================
def _fmt_p_mantel(p):
    """Mantel p as the figure prints it (``correlation_distance._fmt_p``)."""
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.2g}"


def _fit_stats(dists, corrs):
    """Least-squares fit on the non-NaN pairs (matches ``_fit_and_plot_subset``).

    Returns ``(n_pairs, slope, r)`` or ``(n_pairs, None, None)`` when fewer than
    3 valid pairs (the figure draws no line in that case).
    """
    d = np.asarray(dists, dtype=float)
    c = np.asarray(corrs, dtype=float)
    valid = ~np.isnan(d) & ~np.isnan(c)
    n = int(valid.sum())
    if n < 3:
        return n, None, None
    res = linregress(d[valid], c[valid])
    return n, float(res.slope), float(res.rvalue)


def _n_valid(mask, dists, corrs):
    d = np.asarray(dists, dtype=float)
    c = np.asarray(corrs, dtype=float)
    m = np.asarray(mask, dtype=bool) & ~np.isnan(d) & ~np.isnan(c)
    return int(m.sum())


# =============================================================================
# Per-spec fact extractors
# =============================================================================
def _facts_dff_trace(payload, fill, spec):
    n_cells = payload["mat"].shape[0]
    is_norm = spec.id.startswith("{ch}_dff_norm")
    kind = ("ΔF/F₀ trace stack" if is_norm
            else "Corrected-fluorescence trace stack")
    facts = [
        f"{n_cells} cells, {fill['ch']}; faint blue lines = individual cell "
        "traces, black line = population mean.",
        f"{fill['n_stims']} stimulus pulses shaded "
        f"(stimulus = {payload['stim_label']}).",
    ]
    if is_norm and fill.get("f0_note"):
        facts.append(f"ΔF/F₀ baseline: {fill['f0_note']}.")
    return kind, facts


# Cells pooled from several channels are matched by time (analyze_dff /
# analyze_clustering), not by frame position
_TIME_MATCH_NOTE = (
    "Channels matched by time: each channel's traces are linearly resampled "
    "onto the first channel's frame times, over the span every channel covers.")


def _facts_dff_pooled(payload, fill, spec):
    n_all = sum(n for _, n in payload["per_channel_counts"])
    n_ch = len(payload["per_channel_counts"])
    facts = [
        f"Pooled mean ΔF/F₀ of {fill['n_total']} responder cells "
        f"({fill['cell_line']}); shaded band = ±1 s.e.m.",
        f"Responders pooled across {n_ch} channel(s) "
        f"({fill['n_total']} of {n_all} cells imaged were responders).",
    ]
    if n_ch > 1:
        facts.append(_TIME_MATCH_NOTE)
    if payload.get("stim_aligned"):
        facts.append(
            f"{len(payload['spans'])} stimulus pulses shaded "
            f"(stimulus = {payload['stim_label']}); dashed line at 0."
        )
    return "Pooled responder mean ΔF/F₀", facts


def _facts_pca(payload, fill, spec):
    if payload.get("responder_mask") is None:
        coloring = "single color (no clustering applied)."
    else:
        coloring = (
            f"blue = responders ({fill['n_responders']}), gray = "
            f"weak responders ({fill['n_cells'] - fill['n_responders']}). "
            "The PCA is fitted to all cells; responder status only sets the "
            "color (no clustering applied).")
    facts = [
        f"PCA of {fill['n_cells']} cells, {fill['ch_label']}; one point per "
        f"cell, {coloring}",
        f"PC 1 explains {fill['evr0_pct']:.1f}% of variance; "
        f"PC 2 explains {fill['evr1_pct']:.1f}%.",
    ]
    if fill["ch_label"].count(",") > 0:
        facts.append(_TIME_MATCH_NOTE)
    return "PCA scatter (PC1 vs PC2)", facts


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _times_ten(v, digits=2):
    """``v`` in journal scientific notation, e.g. −9.65 × 10⁻⁵."""
    mant, exp = f"{v:.{digits}e}".split("e")
    return f"{mant} × 10{str(int(exp)).translate(_SUPERSCRIPT)}".replace("-", "−", 1)


def _corr_fit_line(label, n_pairs, slope, r):
    if slope is None:
        return f"{label}: <3 valid pairs, no fit drawn ({n_pairs:,} pairs)."
    return (f"{label} fit: slope = {_times_ten(slope)} Δr/μm, "
            f"fit r = {r:.3f} ({n_pairs:,} cell pairs).".replace("= -", "= −"))


def _holm_mantel_line(tests):
    """Caption line with the panel's Mantel p-values Holm-adjusted together.

    ``tests`` is ``[(label, result)]``; results that are missing, flagged
    ``insufficient`` or have no finite p are left out. Empty list when fewer
    than two remain.
    """
    tested = [(label, res["p_value"]) for label, res in tests
              if res and not res.get("insufficient")
              and res.get("p_value") is not None and np.isfinite(res["p_value"])]
    if len(tested) < 2:
        return []
    adj = holm_correction([p for _, p in tested])
    return [f"    Holm-adjusted across the panel's {len(tested)} Mantel tests: "
            + ", ".join(f"{label} p = {_fmt_p_mantel(a)}"
                        for (label, _), a in zip(tested, adj)) + "."]


def _ttest_mantel_line(stat, p_adj):
    """Caption line for one pooled-panel test: per-chamber Mantel r → t-test."""
    return (f"    → t-test of per-chamber Mantel r vs 0: p = "
            f"{_fmt_p_mantel(stat['p_value'])}, Holm-adjusted p = "
            f"{_fmt_p_mantel(p_adj)} (n = {stat['n']} chambers, mean "
            f"per-chamber r = {stat['mean_r']:.3f}).").replace("= -", "= −")


# Pair subsets of the correlation-vs-distance panels: key, caption label,
# legend color, payload key of the cell count
_CORR_SUBSETS = (("RR", "Responders", "blue line", "n_responders"),
                 ("WW", "Weak responders", "black line", "n_weak_responders"))


def _corr_pairs_facts(d, c, pc):
    """Caption lines on which pairs the scatter shows (and which it leaves out)."""
    n = {k: _n_valid(pc[k], d, c) for k in ("RR", "WW", "RW")}
    sparse = [f"{label} points are drawn larger and darker (fewer than "
              f"{SPARSE_PAIRS} pairs)." for k, label in (("RR", "Blue"), ("WW", "Gray"))
              if 0 < n[k] < SPARSE_PAIRS]
    return [
        f"Blue points = responder pairs ({n['RR']:,}); gray points = "
        f"weak responder pairs ({n['WW']:,}); the smaller cloud is drawn on "
        f"top. Mixed pairs (one responder, one weak responder; {n['RW']:,}) "
        "are not drawn.",
        *sparse,
        "Shaded band around each fit line = ±1 standard error of the fitted "
        "line (legend: ±1 s.e. of fit).",
    ]


def _untested_fact(label, n_cells):
    """Caption line for a subset with no Mantel test in its panel."""
    if n_cells == 0:
        return f"{label}: none in this chamber, so no line or test."
    return (f"{label}: {n_cells} cell(s), too few for a Mantel test (needs ≥ 4); "
            "points drawn, no fit line.")


def _facts_corr_channel(payload, fill, spec):
    """NRK per-chamber Pearson r vs distance, responders vs weak responders."""
    d, c = payload["pw_dist"], payload["pw_corr"]
    pc = payload.get("pair_classes") or {}
    facts = [
        f"Pairwise Pearson r vs. distance, chamber {fill['chamber']} "
        f"({fill['ch']}); {fill['n_cells']} cells "
        f"({payload['n_responders']} responders, "
        f"{payload['n_weak_responders']} weak responders).",
        "Each point = one cell pair; correlation over "
        f"{fill['window_label']}.",
    ]
    if not pc:
        return "Pearson r vs distance (per chamber)", facts
    tests = []
    for key, label, line, n_key in _CORR_SUBSETS:
        m = payload.get(f"mantel_{key.lower()}")
        if not m or m.get("insufficient"):
            facts.append(_untested_fact(label, payload[n_key]))
            continue
        n, s, r = _fit_stats(d[pc[key]], c[pc[key]])
        facts.append(_corr_fit_line(f"{label} ({line})", n, s, r))
        facts.append(
            f"    → Mantel p = {_fmt_p_mantel(m['p_value'])} "
            f"({m['n_perm']:,} permutations, {m['n_cells']} cells)."
        )
        tests.append((label.lower(), m))
    holm = _holm_mantel_line(tests)
    facts += holm
    if holm:
        facts.append("Legend p = Mantel p (titled with the permutation count); "
                     "Holm p = that p Holm-adjusted across the panel's 2 tests.")
    else:
        facts.append("Legend p = Mantel p (titled with the permutation count); "
                     "one test in this panel, so no Holm adjustment.")
    facts += _corr_pairs_facts(d, c, pc)
    return "Pearson r vs distance (per chamber)", facts


def _facts_corr_combined(payload, fill, spec):
    """c2c12 pooled Pearson r vs distance, responders vs weak responders."""
    d, c = payload["pw_dist"], payload["pw_corr"]
    pc = payload.get("pair_classes") or {}
    facts = [
        "Pairwise Pearson r vs. distance, pooled across all channels; "
        f"each point = one cell pair, correlation over {fill['window_label']}.",
    ]
    if not pc:
        return "Pearson r vs distance (pooled)", facts
    for key, label, line, _ in _CORR_SUBSETS:
        n, s, r = _fit_stats(d[pc[key]], c[pc[key]])
        facts.append(_corr_fit_line(f"{label} ({line})", n, s, r))
        stat = payload.get(f"p_{key.lower()}")
        if stat is not None:
            facts.append(_ttest_mantel_line(stat, payload.get(f"p_{key.lower()}_holm")))
    facts.append(
        "Legend p = two-sided one-sample t-test of the per-chamber Mantel r "
        "against 0; Holm p = that p Holm-adjusted across the panel's 2 tests "
        "(responders, weak responders). Per-chamber Mantel p are in the "
        "statistics table.")
    facts += _corr_pairs_facts(d, c, pc)
    return "Pearson r vs distance (pooled)", facts


def _facts_violin(payload, fill, spec):
    vd = payload["violin_data"]
    n_stim = len(vd)
    onsets = ", ".join(str(x) for x in payload["x_labels"])
    per_stim = [len(v) for v in vd]
    n_cells = per_stim[0] if per_stim else 0
    same = len(set(per_stim)) == 1
    responders_only = fill.get("subset_suffix") == "_responders"
    pooled = (f"{fill['n_total_responders']} responders (of "
              f"{fill['n_total_cells']} cells)" if responders_only
              else f"{fill['n_total_cells'] - fill['n_total_responders']} "
                   f"weak responders (of {fill['n_total_cells']} cells)")
    facts = [
        f"Per-stimulus distribution of {fill['metric']} "
        f"({fill['y_label'].strip()}); {pooled} pooled "
        f"across {fill['n_channels']} channels.",
        f"Metric: {fill['title_core']}.",
        f"{n_stim} stimuli, onsets (min): {onsets}.",
        (f"{n_cells} cells per stimulus."
         if same else f"cells per stimulus: {per_stim}."),
    ]
    if responders_only:
        facts.append("Gray points = individual responder cells; "
                     "weak responders are excluded.")
    else:
        facts.append("Gray points = individual weak responder cells; "
                     "responders are excluded.")
    facts.append(
        "Half-violin = kernel density; notched box = median + IQR; "
        "horizontal marker = mean.")
    return "Per-stimulus response violins", facts


def _facts_violin_split(payload, fill, spec):
    onsets = ", ".join(str(x) for x in payload["x_labels"])
    n_weak_resp = sorted({len(v) for v in payload["violin_data_weak_responders"]})
    n_resp = sorted({len(v) for v in payload["violin_data_responders"]})
    facts = [
        f"Per-stimulus distribution of {fill['metric']} "
        f"({fill['y_label'].strip()}), pooled across {fill['n_channels']} "
        "channels.",
        f"Metric: {fill['title_core']}.",
        f"{len(payload['violin_data_responders'])} stimuli, onsets (min): {onsets}"
        + (f"; grouped into trains of {payload['n_per_train']}, rests shaded."
           if payload.get("n_per_train") else "."),
        "Left half-violin (gray) = weak responders "
        f"({', '.join(map(str, n_weak_resp))} per stimulus); right half-violin "
        f"(blue) = responders ({', '.join(map(str, n_resp))} per stimulus; "
        f"{fill['n_total_responders']} of {fill['n_total_cells']} cells "
        "responded).",
        "Each half-violin = kernel density, scaled to the same maximum "
        "width; the halves show shape, not cell count.",
        "Dots = single cells, jittered within their half (gray: "
        "weak responders; blue: responders).",
        "On the responders' half: black tick = median; navy diamond = mean, "
        "joined within each train.",
    ]
    if payload.get("log_y"):
        resp_v = np.concatenate(payload["violin_data_responders"])
        weak_resp_v = np.concatenate(payload["violin_data_weak_responders"])
        both = np.concatenate([resp_v, weak_resp_v])
        n_hidden = int(((both > 0) & (both < _SPLIT_LOG_YMIN)).sum())
        facts.append(
            "Log y-axis; violin densities estimated on log10(height). "
            f"Heights ≤ 0 cannot be shown: {int((resp_v <= 0).sum())} of "
            f"{resp_v.size:,} responder and {int((weak_resp_v <= 0).sum())} of "
            f"{weak_resp_v.size:,} weak responder cell×stimulus values are left "
            "out of the violins, points, median and mean."
            + (f" Axis starts at {_SPLIT_LOG_YMIN:g}, hiding {n_hidden} further positive "
               "value(s)." if n_hidden else ""))
    return "Per-stimulus response violins, weak responders vs responders", facts


def _bracket_lead(p):
    """Caption lead-in for the train 1 -> N test; the bracket is drawn only if p < 0.05."""
    if p is not None and np.isfinite(p) and p < 0.05:
        return "Bracket = "
    return "No bracket (not significant); "


def _p_text(raw, adj, n_tests):
    """Raw p, plus its Holm-adjusted value when the panel draws several tests."""
    if n_tests > 1:
        return f"p = {raw:.3g}, Holm-adjusted {adj:.3g}"
    return f"p = {raw:.3g}"


def _facts_avg_peak_stim8(payload, fill, spec):
    offset_min = payload["offset_min"]
    facts = [
        f"Mean response to stimulus #8 ({fill['cell_line']}); mean ± 1 s.e.m. "
        f"over {fill['n_seg']} responders "
        f"(pooled over {fill['n_channels']} channel(s)).",
        f"x-axis = time since stimulus onset, {np.nanmin(offset_min):.0f}–"
        f"{np.nanmax(offset_min):.0f} min; cells averaged at their acquired "
        "frames, matched by frame position after each chamber's onset.",
    ]
    return "Stimulus-#8 responder average peak", facts


def _facts_nrk_hw_log(payload, fill, spec):
    reg = payload["setpoint_regions_min"]
    setpoints = ", ".join(f"{r['setpoint']:.2f}" for r in reg)
    secs = int(payload["pulse_duration"] * 60)
    y0, y1 = payload["y_lim"]
    x0, x1 = payload["x_lim"]
    # The log runs past the plotted x-range: count only the pulses drawn
    acid = np.asarray(payload["acid_min"], dtype=float)
    n_acid = int(((acid < x1) & (acid + payload["pulse_duration"] > x0)).sum())
    facts = [
        f"Hardware-feedback controlled mean fluorescence, chamber "
        f"{fill['chamber']} ({fill['ch']}).",
        f"Setpoint band(s) at {setpoints}; line = measured mean fluorescence.",
        f"{n_acid} acidic pulse(s) shaded ({secs} s each) within the plotted "
        f"{x0:.0f}–{x1:.0f} min.",
        f"x-axis {x0:.0f}–{x1:.0f} min; y-axis {y0:.2f}–{y1:.2f} "
        "(per-chamber scale, not shared).",
    ]
    return "NRK hardware-feedback log", facts


_CADENCE_NOTE = (
    "Frames after minute ~89 were thinned to train 1's frame pattern (see "
    "Methods).")

# Mosaics that get no frame-rate / response-window notes: Fig 4 is bare traces
# up to minute 90 with no per-pulse measurements
_NO_METHOD_NOTES = {"c2c12_ch3_dff_pair"}


def _facts_train_dyn_means(payload, fill, spec, unit="train"):
    means = np.asarray(payload["chan_train_means"], dtype=float)
    n_wells, n_tr = means.shape
    p = payload["train_p"]
    n_tests = payload.get("n_tests", 1)
    diffs = ", ".join(f"{d:+.3g}" for d in payload["diffs"])
    test = (f"Per-chamber T{n_tr} − T1: {diffs}. {_bracket_lead(p)}one-sample "
            "t-test across chambers, two-sided: "
            f"{_p_text(payload.get('train_p_raw', p), p, n_tests)} ({sig_stars(p)}).")
    if n_tests > 1:
        test += (f" Holm adjustment covers the panel's {n_tests} tests (each "
                 f"{unit} against its no-effect line, and T{n_tr} − T1); stars "
                 "and bracket use the adjusted p.")
    else:
        test += " The panel's only test, so uncorrected."
    facts = [
        f"{fill['cells_label']}; one line per chamber (replicate), mean ± s.e.m. "
        f"over its cells, {n_wells} chambers × {n_tr} trains.",
        test,
    ]
    if payload.get("chance") is not None:
        per_train = ", ".join(
            f"train {t + 1} = {m:+.2f} ({_p_text(raw, adj, n_tests)})"
            for t, (m, raw, adj) in enumerate(zip(
                means.mean(axis=0), payload.get("p_chance_raw", payload["p_chance"]),
                payload["p_chance"])))
        facts.append(
            "Net trend = new maxima − new minima within the train. Dashed "
            f"line = no trend ({payload['chance']:g}). Mean across chambers, each "
            f"tested against {payload['chance']:g} (one-sample t, two-sided): "
            f"{per_train}; star over a train = adjusted p < 0.05.")
    return "Cadence-matched train means", facts


def _facts_train_dyn_returns(payload, fill, spec):
    title, facts = _facts_train_dyn_means(payload, fill, spec)
    facts.append(
        "Returns = pulses of the train (of 5) whose trace falls back to its "
        "pre-stim baseline before the width cap; a pulse that never does is "
        "counted as not returned (its width sits at the cap).")
    return title, facts


def _facts_train_dyn_superplot(payload, fill, spec, base=None):
    title, facts = (base or _facts_train_dyn_means)(payload, fill, spec)
    rests = base is _facts_train_dyn_anticipation
    n = ", ".join(str(len(v)) for v in payload["cell_values"])
    pooled = ("responders" if fill.get("subset_suffix") == "_responders"
              else "cells")
    value = ("each cell's rest z-score" if rests
             else "each cell's mean over the train's pulses")
    facts[0] = (
        f"{fill['cells_label']} (n = {n} per chamber); {value} as a dot in its "
        f"chamber's color over a gray violin of all {len(payload['cell_values'])} "
        f"chambers' {pooled} pooled; large markers = each chamber's mean, joined "
        f"across {'rests' if rests else 'trains'}.")
    return title, facts


def _facts_train_dyn_bars(payload, fill, spec):
    title, facts = _facts_train_dyn_means(payload, fill, spec)
    means = np.asarray(payload["chan_train_means"], dtype=float)
    facts[0] = (
        f"{fill['cells_label']}; per train, one bar per chamber (replicate), mean "
        f"± s.e.m. over its cells, {means.shape[0]} chambers × {means.shape[1]} trains.")
    return title, facts


def _facts_train_dyn_returns_stack(payload, fill, spec):
    title, facts = _facts_train_dyn_returns(payload, fill, spec)
    shares = returns_shares(payload["cell_values"], payload["n_per_train"]) * 100
    n_wells, _, n_tr = shares.shape
    means = np.asarray(payload["chan_train_means"], dtype=float).mean(axis=0)
    facts[0] = (
        f"{fill['cells_label']}; share of each chamber's cells whose pulses "
        "returned 5/5, 4/5 or ≤3/5 times in the train, one stacked bar per "
        f"chamber (A–{chr(ord('A') + n_wells - 1)}), grouped by train. Per train "
        "and chamber (5/5, 4/5, ≤3/5 %): "
        + "; ".join(f"T{t + 1} " + ", ".join(
            f"{chr(ord('A') + wi)} " + " / ".join(f"{v:.0f}" for v in shares[wi, :, t])
            for wi in range(n_wells)) for t in range(n_tr))
        + ". Mean returns per cell, mean across chambers: "
        + ", ".join(f"T{t + 1} {m:.2f}" for t, m in enumerate(means)) + ".")
    facts[1] = "Tested on the per-chamber mean returns. " + facts[1]
    return title, facts


def _facts_train_dyn_anticipation(payload, fill, spec):
    no_chance = {k: v for k, v in payload.items() if k not in ("chance", "p_chance")}
    title, facts = _facts_train_dyn_means(no_chance, fill, spec, unit="rest")
    means = np.asarray(payload["chan_train_means"], dtype=float)
    per_rest = ", ".join(
        f"after train {t + 1} = {m:+.2f} "
        f"({_p_text(raw, adj, payload.get('n_tests', 1))})"
        for t, (m, raw, adj) in enumerate(zip(
            means.mean(axis=0), payload.get("p_chance_raw", payload["p_chance"]),
            payload["p_chance"])))
    facts.append(
        "Anticipation = each cell's ΔF/F₀ z-scored over the rest after a train "
        "(end of the last pulse's response window to the next train's first "
        "pulse), read 10 min after the train's last response peak (median peak "
        "time across the chamber's cells). x = the train the rest follows; the "
        "last train has no rest after it. Dashed line = the rest's own mean "
        f"(0). Mean across chambers, each tested against 0 (one-sample t, "
        f"two-sided): {per_rest}; star over a train = adjusted p < 0.05.")
    return "Anticipation", facts


def _facts_train_dyn_pulse_wells(payload, fill, spec):
    k = payload["n_per_train"]
    metric = payload.get("metric", "height")
    facts = [
        f"{fill['cells_label']}; {metric} per pulse, one line per chamber, mean ± "
        f"s.e.m. over its cells (n = {', '.join(map(str, payload['n_cells']))} "
        "per chamber).",
        "Dotted line joins the last pulse of a train to the first pulse of "
        "the next, across the shaded rest.",
    ]
    for ch_i, spans in enumerate(payload["spans"]):
        per_train = "; ".join(
            f"T{t + 1} " + " / ".join(f"{v:.2f}" for v in spans[t * k:(t + 1) * k].mean(axis=0))
            for t in range(len(spans) // k))
        facts.append(f"Chamber {chr(ord('A') + ch_i)} minutes covered (response window / "
                     f"baseline / width cap): {per_train}.")
    return f"Cadence-matched {metric} per pulse", facts


def _facts_train_dyn_pulse_mean(payload, fill, spec):
    mu = np.asarray(payload["means"], dtype=float)[0]
    facts = [
        f"{fill['cells_label']} (n = {', '.join(map(str, payload['n_cells']))} "
        f"per chamber); each chamber's mean height per pulse, then mean ± s.e.m. "
        f"across the {fill['n_wells']} chambers.",
        "Means per pulse: " + " ".join(f"{m:.3f}" for m in mu) + ".",
        "Dotted line joins the last pulse of a train to the first pulse of "
        "the next, across the shaded rest.",
    ]
    return "Cadence-matched height per pulse, mean across chambers", facts


def _facts_train_dyn_within(payload, fill, spec):
    facts = [
        f"{fill['cells_label']} (n = {', '.join(map(str, payload['n_cells']))} "
        "per chamber); each chamber's mean height per pulse divided by its train's "
        f"pulse 1, then mean ± s.e.m. across the {fill['n_wells']} chambers. Dashed "
        "line = 1.",
    ]
    if payload.get("shape_p") is not None:
        per_train = ", ".join(
            f"train {t + 1} {m:+.3f} (p = {p:.3g})"
            for t, (m, p) in enumerate(zip(payload["shape_mean"], payload["shape_p"])))
        holm = ", ".join(f"train {t + 1} {p:.3g}" for t, p in
                         enumerate(holm_correction(payload["shape_p"])))
        facts.append(
            "Star at curve end (only where p < 0.05): mean log(height / "
            "pulse 1) over pulses "
            f"2–{np.shape(payload['ratio_mean'])[1]} against 0, one-sample "
            "t-test across chambers, two-sided, "
            f"uncorrected: {per_train}. Holm-adjusted across the "
            f"{len(payload['shape_p'])} trains: {holm}.")
    else:
        facts.append("Descriptive only (responders are the tested cell set).")
    return "Cadence-matched within-train curves", facts


FACTS_BY_SPEC = {
    "dff_raw": _facts_dff_trace,
    "dff_norm": _facts_dff_trace,
    "dff_mean_pooled_responders": _facts_dff_pooled,
    "dff_mean_pooled_responders_unthinned": _facts_dff_pooled,
    "pooled_pca_only": _facts_pca,
    "corr_vs_dist_channel_pearson": _facts_corr_channel,
    "corr_vs_dist_combined_pearson": _facts_corr_combined,
    "response_violin": _facts_violin,
    "response_violin_split": _facts_violin_split,
    "average_peak_responders_stim8": _facts_avg_peak_stim8,
    "average_peak_responders_stim8_unthinned": _facts_avg_peak_stim8,
    "nrk_hardware_log": _facts_nrk_hw_log,
    "train_dyn_height": _facts_train_dyn_means,
    "train_dyn_width": _facts_train_dyn_means,
    "train_dyn_net_height": _facts_train_dyn_means,
    "train_dyn_net_width": _facts_train_dyn_means,
    "train_dyn_returns": _facts_train_dyn_returns,
    "train_dyn_height_cells": _facts_train_dyn_superplot,
    "train_dyn_width_cells": _facts_train_dyn_superplot,
    "train_dyn_returns_cells": _facts_train_dyn_returns_stack,
    "train_dyn_net_height_bars": _facts_train_dyn_bars,
    "train_dyn_net_width_bars": _facts_train_dyn_bars,
    "train_dyn_anticipation_cells": lambda payload, fill, spec: _facts_train_dyn_superplot(
        payload, fill, spec, base=_facts_train_dyn_anticipation),
    "train_dyn_anticipation": _facts_train_dyn_anticipation,
    "train_dyn_pulse_wells": _facts_train_dyn_pulse_wells,
    "train_dyn_pulse_wells_width": _facts_train_dyn_pulse_wells,
    "train_dyn_pulse_mean": _facts_train_dyn_pulse_mean,
    "train_dyn_within_train": _facts_train_dyn_within,
}


# =============================================================================
# Mosaic text
# =============================================================================
OVERVIEWS = {
    "c2c12_chambers_dff_stack": (
        "C2C12 chamber stack: the three per-channel ΔF/F₀ trace panels "
        "(relabeled Chamber A/B/C, together panel b) over the pooled "
        "responder mean (panel c). The chamber panels share one x- and "
        "y-scale; the pooled panel has its own zoomed y-range. Preprint "
        "panel a (schematic) is not generated here."),
    "c2c12_corr_pca_responses": (
        "C2C12 overview: pooled correlation-vs-distance and PCA on the top "
        "row; the single-cell response violins (weak responders vs responders) "
        "across the full bottom row."),
    "dmso_responder_overview": (
        "Cross-experiment DMSO responder overview: one cell line per row — "
        "the pooled responder-mean trace (left) beside its mean response to "
        "stimulus #8 (right); C2C12 on top, PC-3 below."),
    "c2c12_ch3_dff_pair": (
        "C2C12 channel-3 ΔF/F₀ pair, schematic style: the corrected-"
        "fluorescence trace stack (left) beside its normalized ΔF/F₀ stack "
        "(right). Stripped to bare traces — no title, legend, panel "
        "letters, or ticks; x clipped to the first 90 min."),
    "nrk_chambers_hw_log": (
        "NRK hardware-feedback fluorescence logs as a 2×2 chamber grid: "
        "channel 1 (chambers A, C) on top, channel 2 (chambers B, D) below. "
        "Each panel keeps its own per-chamber y-scale."),
    "nrk_chambers_dff_corr": (
        "NRK per-chamber ΔF/F₀ + correlation-vs-distance, one chamber per "
        "row: the chamber's ΔF/F₀ trace stack (left) beside its pairwise "
        "Pearson-r vs distance scatter of responder vs weak responder pairs "
        "(right). Rows: channel 1 chambers A, C "
        "then channel 2 chambers B, D. No shared y-scale."),
    "c2c12_train_dynamics": (
        "C2C12 train dynamics, responders only, chambers as replicates. Height "
        "(a) and width (b) per pulse for each chamber; train means of height and "
        "width over every cell (c, d); share of cells by returns to baseline, "
        "one bar per chamber (e); net trend scores, one bar per chamber (f, g); "
        "anticipation over every cell (h)."),
    "c2c12_pulse_profiles": (
        "C2C12 height per pulse, mean across the three chambers: "
        "all cells (top) over responders only (bottom)."),
    "c2c12_within_train_curves": (
        "C2C12 within-train curves, height divided by the "
        "train's pulse 1: all cells (left) beside responders only (right), "
        "on one shared y-scale."),
}


# =============================================================================
# Assembly
# =============================================================================
def _resolve_exp(name, m, experiments):
    """The single experiment this mosaic builds for (mirrors build_mosaic)."""
    allowed = m.get("experiments")
    candidates = allowed if allowed else experiments
    for exp in candidates:
        try:
            for cell in m["cells"].values():
                cell_exp = cell[2] if len(cell) > 2 else exp
                _find_instance(cell_exp, cell[0], cell[1])
            return exp
        except (KeyError, FileNotFoundError):
            continue
    return None


def _flat_keys(row):
    """A layout row's keys left to right, nested sub-mosaics flattened in place."""
    for k in row:
        if isinstance(k, list):
            for sub in k:
                yield from _flat_keys(sub)
        else:
            yield k


def _sketch_rows(layout):
    """Printed rows of a layout; a row that is one nested sub-mosaic of several
    rows expands into those rows."""
    for row in layout:
        if len(row) == 1 and isinstance(row[0], list) and len(row[0]) > 1:
            yield from _sketch_rows(row[0])
        else:
            yield list(_flat_keys(row))


def _layout_sketch(m):
    """One line per layout row; a panel spanning several columns shows once."""
    rows = list(_sketch_rows(m["layout"]))
    return "\n".join(
        "  " + "".join(f"[{panel_letter(m, k)}]" if k != "." else "[ ]"
                       for i, k in enumerate(row) if i == 0 or k != row[i - 1])
        for row in rows
    )


def _effective_label(spec, fill, m, mkey):
    """Drawn title for the panel: mosaic override > spec title (formatted)."""
    if mkey in m.get("titles", {}):
        return m["titles"][mkey]
    try:
        return title_of(spec, fill)
    except (KeyError, IndexError):
        return ""


def build_caption(name, experiments):
    m = MOSAICS[name]
    exp = _resolve_exp(name, m, experiments)
    if exp is None:
        return None

    panel_labels = m.get("panel_labels", True)
    hide_leg = m.get("hide_legend")
    hide_tk = m.get("hide_ticks")
    xlims = m.get("xlims", {})
    titles_ov = m.get("titles", {})
    xlabels_ov = m.get("xlabels", {})
    ylabels_ov = m.get("ylabels", {})

    lines = []
    lines.append("=" * 78)
    lines.append(f"FIGURE: {name}   (file: {mosaic_filename(name)}.png)")
    if m.get("preprint_fig") is not None:
        lines.append(f"Preprint: Figure {m['preprint_fig']}")
    src_exps = sorted({(c[2] if len(c) > 2 else exp) for c in m["cells"].values()})
    lines.append("Experiment(s): " + ", ".join(src_exps))
    lines.append("=" * 78)
    lines.append("")
    if name in OVERVIEWS:
        lines.append("Overview:")
        for ln in _wrap(OVERVIEWS[name], 74):
            lines.append("  " + ln)
        lines.append("")
    for e in ([] if name in _NO_METHOD_NOTES else src_exps):
        cfg = EXPERIMENTS.get(e, {})
        if cfg.get("cadence_match"):
            lines.append(f"Frame-rate correction ({e}):")
            for ln in _wrap(m.get("cadence_note", _CADENCE_NOTE), 74):
                lines.append("  " + ln)
            lines.append("")
        if cfg.get("time_windows"):
            near, far = cfg["baseline_window_minutes"]
            lo, hi = cfg["response_window_minutes"]
            lines.append(f"Response windows ({e}):")
            for ln in _wrap(
                f"Response height = maximum {lo:g}–{hi:g} min after onset "
                f"minus mean {near:g}–{far:g} min before.", 74):
                lines.append("  " + ln)
            lines.append("")
        has_corr = any(c[0].startswith("corr_vs_dist") and
                       (c[2] if len(c) > 2 else exp) == e
                       for c in m["cells"].values())
        if has_corr and cfg.get("corr_train_windows"):
            n_per = LEARNING_STIMS_PER_TRAIN
            n_trains = len(cfg["stim_minutes"]) // n_per
            lines.append(f"Correlation windows ({e}):")
            for ln in _wrap(
                f"Each cell pair's Pearson r is computed over each train "
                f"separately (pulse 1 onset to {train_spacing_min(cfg):g} min "
                f"after pulse {n_per}, every frame), then averaged over the "
                f"{n_trains} trains; the rest periods are left out.", 74):
                lines.append("  " + ln)
            lines.append("")
    lines.append("Layout (reading order):")
    lines.append(_layout_sketch(m))
    lines.append("")
    if not panel_labels:
        lines.append("(No a/b/c… letters are drawn on this figure; panels "
                     "are keyed below by their layout position / title.)")
        lines.append("")

    # Panels in printed-letter order
    for mkey, cell in sorted(m["cells"].items(),
                             key=lambda kv: panel_letter(m, kv[0])):
        if mkey == ".":
            continue
        cell_exp = cell[2] if len(cell) > 2 else exp
        spec, payload, fill = _find_instance(cell_exp, cell[0], cell[1])
        fn = FACTS_BY_SPEC.get(cell[0])
        kind, facts = fn(payload, fill, spec) if fn else (cell[0], [])

        label = _effective_label(spec, fill, m, mkey).replace("\n", " ").strip()
        header = f"Panel {panel_letter(m, mkey)}"
        if label:
            header += f" — {label}"
        else:
            header += f" — {kind}"
        if len(src_exps) > 1:
            header += f"   [{cell_exp}]"
        lines.append("-" * 78)
        lines.append(header)
        lines.append("-" * 78)
        for f in facts:
            for j, ln in enumerate(_wrap(f, 72)):
                lines.append(("  • " if j == 0 else "    ") + ln)
        # Mosaic-level overrides worth flagging for the caption
        notes = []
        if mkey in titles_ov and titles_ov[mkey] == "":
            notes.append("panel title removed in this mosaic.")
        elif mkey in titles_ov:
            notes.append(f"panel re-titled “{titles_ov[mkey]}”.")
        if mkey in ylabels_ov:
            notes.append(f"y-axis relabeled “{ylabels_ov[mkey]}”.")
        if mkey in xlabels_ov:
            notes.append(f"x-axis relabeled “{xlabels_ov[mkey]}”.")
        if mkey in xlims:
            lo, hi = xlims[mkey]
            notes.append(f"x-axis clipped to {lo:g}–{hi:g}.")
        if hide_leg is True or (isinstance(hide_leg, list) and mkey in hide_leg):
            notes.append("legend hidden.")
        if hide_tk is True or (isinstance(hide_tk, list) and mkey in hide_tk):
            notes.append("axis ticks/tick-labels hidden.")
        if mkey in m.get("hide_panel_letters", []):
            notes.append(f"no letter drawn; covered by the {panel_letter(m, mkey)} "
                         "above.")
        for nt in notes:
            lines.append(f"  · (mosaic) {nt}")
        lines.append("")

    lines.append("-" * 78)
    lines.append("Auto-generated by make_mosaic_captions.py from the analysis "
                 "caches; numbers match the figure's own computations.")
    # Cached labels from older analysis runs still say dF/F
    return journal_text("\n".join(lines) + "\n")


def _wrap(text, width):
    """Tiny word-wrap (avoids importing textwrap config; keeps unicode width)."""
    words, line, out = text.split(), "", []
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}" if line else w
    if line:
        out.append(line)
    return out or [""]


def main(argv):
    experiments = _known_experiments()
    mosaics_dir = os.path.join(OUT_ROOT, "mosaics")
    requested = argv[1:] if len(argv) > 1 else list(MOSAICS)
    written = 0
    for name in requested:
        if name not in MOSAICS:
            print(f"  skip {name}: unknown mosaic")
            continue
        png = os.path.join(mosaics_dir, f"{mosaic_filename(name)}.png")
        if not os.path.exists(png):
            if len(argv) > 1:
                print(f"  skip {name}: no saved PNG at {png}")
            continue
        text = build_caption(name, experiments)
        if text is None:
            print(f"  skip {name}: could not resolve an experiment")
            continue
        out = os.path.join(mosaics_dir, f"{mosaic_filename(name)}.txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        written += 1
        print(f"  wrote {out}")
    print(f"done: {written} caption file(s).")


if __name__ == "__main__":
    main(sys.argv)
