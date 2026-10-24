"""Write every value the preprint Figs 5–10 legends rest on to one table, for
the supplementary statistics table: each statistical test drawn in Figs 6a, 7
and 10, plus the descriptive values beside them (cell and pair counts,
per-chamber responder thresholds, fit slopes and r, PCA variance, values left
off the Fig 6c log axis, Fig 6c median heights per train, chamber means per
train, shares of cells returning to baseline). Figs 6a and 10 test the
responders' and the non-responders' pairs separately; each chamber's two
Mantel tests are Holm-adjusted together (the Fig 10 panels, and the
per-chamber inputs to Fig 6a's t-tests). A subset with fewer than 4 cells in
a chamber has no Mantel test (and no fit line), so its chamber has a family
of one.

    python SCRIPTS/preprint_analysis/make_stats_table.py

Reads the analysis caches only. Panel values come from the payloads the mosaic
renders, so Fig 7's Holm-adjusted p-values are the ones its stars and brackets
use; each t-test is recomputed from the chamber values and checked against
the cached p. Descriptive rows have Test = "Descriptive (no test)". Chambers
are named as in the figures (C2C12 A–C in channel order, NRK by its chamber
letter; the single PC-3 chamber is "single chamber"); "Replicates" lists them
in the order of "Replicate values". Writes
``results/stats/supplementary_table_statistics.csv`` (UTF-8 with BOM, so Excel
shows Δ and − correctly).
"""
import csv
import os
import sys

import numpy as np
from scipy import stats
from scipy.stats import linregress

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.config import EXPERIMENTS, OUT_ROOT
from common.io_paths import load_analysis_cache
from common.stats import holm_correction, one_sample_t_dz
from plots.mosaics import MOSAICS, _find_instance, panel_letter
from plots.response_violins import _SPLIT_LOG_YMIN
from plots.train_dynamics import RETURNS_BINS, returns_shares

OUT_CSV = os.path.join(OUT_ROOT, "stats", "supplementary_table_statistics.csv")

COLUMNS = [
    "Figure", "Experiment", "Cells", "Measure", "Comparison", "Test",
    "Replicate unit", "n", "Replicates", "Replicate values", "Estimate",
    "95% CI low", "95% CI high", "t", "df", "Cohen's dz", "p",
    "Holm family size", "p (Holm-adjusted)",
]

T_TEST = "One-sample t-test vs 0, two-sided"
MANTEL = "Mantel permutation test (cell labels)"
DESCRIPTIVE = "Descriptive (no test)"

C2C12 = "c2c12_dmso_09APR26"
PC3 = "pc3_dmso_23MAR26"
NRK = "nrk_acid_13APR26"

# Replicate name of an experiment recorded in one unlettered chamber (PC-3)
SINGLE_CHAMBER = "single chamber"

# Pair subsets of the correlation-vs-distance panels -> row label
PAIR_SUBSETS = (("Responders", "RR"), ("Non-responders", "NN"))

# Fig 7 measure (cache key) -> row label
MEASURE_LABELS = {
    "height": "Mean peak height (ΔF/F₀)",
    "width": "Mean peak width (min)",
    "returns": "Pulses returning to baseline (of 5)",
    "net_height": "Height trend score",
    "net_width": "Width trend score",
    "anticipation": "Anticipation (rest z at +10 min)",
}

# Figure panels quoting each experiment's cell counts
COUNT_FIGS = {
    C2C12: {"All cells": "Figs. 5b, 6b, 8b",
            "Responders": "Figs. 5c, 6a, 6b, 6c, 7, 8b, 8d",
            "Non-responders": "Figs. 6a, 6b, 6c"},
    PC3: {"All cells": "Fig. 8c",
          "Responders": "Figs. 8c, 8e"},
    NRK: {"All cells": "Figs. 10a, 10c, 10e, 10g",
          "Responders": "Figs. 10b, 10d, 10f, 10h",
          "Non-responders": "Figs. 10b, 10d, 10f, 10h"},
}


def _g(x, fmt=".4g"):
    return "" if x is None or not np.isfinite(x) else format(x, fmt)


def _letters(n):
    """Chamber names of a well experiment, in channel order (A, B, C, ...)."""
    return [chr(ord("A") + i) for i in range(n)]


def _chamber_name(entry, index):
    """Chamber name as the figures print it: NRK chambers carry their own
    letter; well experiments are lettered in channel order."""
    return entry["chamber"] if entry["is_chamber"] else chr(ord("A") + index)


def _channel_chambers(channels):
    """Chamber names of an experiment's channels, in channel order: NRK
    channels end in their chamber letter ("channel 1 A"), wells are lettered,
    and a lone unlettered well (PC-3) is the single chamber."""
    if all(ch.split()[-1].isalpha() for ch in channels):
        return [ch.split()[-1] for ch in channels]
    if len(channels) == 1:
        return [SINGLE_CHAMBER]
    return _letters(len(channels))


def _tested(result):
    """A cached Mantel result that ran (None when the subset had too few cells)."""
    return result if result and not result.get("insufficient") else None


def _t_row(values, chance=0.0):
    """t-test of ``values`` against ``chance``: estimate (mean of ``values``),
    95% CI, t, df, dz and p, ready for the table."""
    v = np.asarray(values, dtype=float)
    res = one_sample_t_dz(v - chance)
    n = res["n"]
    lo, hi = stats.t.interval(0.95, n - 1, loc=v.mean(), scale=stats.sem(v))
    return {
        "Test": T_TEST if chance == 0 else f"One-sample t-test vs {chance:g}, two-sided",
        "Replicate unit": "chamber", "n": n, "Replicates": "; ".join(_letters(n)),
        "Replicate values": "; ".join(_g(x) for x in v),
        "Estimate": _g(v.mean()), "95% CI low": _g(lo), "95% CI high": _g(hi),
        "t": _g(res["t_stat"], ".2f"), "df": n - 1,
        "Cohen's dz": _g(res["cohen_dz"], ".2f"), "p": _g(res["p_value"]),
    }, res["p_value"]


def _chamber_means_row(values, **fields):
    """Descriptive row: one value per chamber and their mean."""
    v = np.asarray(values, dtype=float)
    return {"Test": DESCRIPTIVE, "Replicate unit": "chamber", "n": v.size,
            "Replicates": "; ".join(_letters(v.size)),
            "Replicate values": "; ".join(_g(x) for x in v),
            "Estimate": _g(v.mean()), **fields}


def _fit_rows(base, dists, corrs, comparison):
    """Descriptive least-squares fit of pairwise r on distance (slope, fit r),
    as drawn in the figure; none when fewer than 3 valid pairs."""
    d = np.asarray(dists, dtype=float)
    c = np.asarray(corrs, dtype=float)
    ok = ~np.isnan(d) & ~np.isnan(c)
    if ok.sum() < 3:
        return []
    res = linregress(d[ok], c[ok])
    row = {**base, "Comparison": comparison, "Test": DESCRIPTIVE,
           "Replicate unit": "cell pair", "n": int(ok.sum())}
    return [{**row, "Measure": "Least-squares slope, pairwise r on distance (Δr/μm)",
             "Estimate": _g(res.slope)},
            {**row, "Measure": "Least-squares fit r, pairwise r vs distance",
             "Estimate": _g(res.rvalue)}]


def _fig_label(mosaic, mkey):
    m = MOSAICS[mosaic]
    return f"Fig. {m['preprint_fig']}{panel_letter(m, mkey)}"


def _mosaic_cell(mosaic, spec_key):
    """``(mkey, payload, fill)`` of the one ``spec_key`` cell in ``mosaic``."""
    m = MOSAICS[mosaic]
    mkey, cell = next((k, c) for k, c in m["cells"].items() if c[0] == spec_key)
    exp = cell[2] if len(cell) > 2 else m["experiments"][0]
    _, payload, fill = _find_instance(exp, cell[0], cell[1])
    return mkey, payload, fill


def count_rows():
    """Cells analyzed, responders and non-responders per chamber (Figs 5–8, 10)."""
    rows = []
    for exp, figs in COUNT_FIGS.items():
        by_channel = load_analysis_cache(exp, "responders")["data"]["masks"]
        masks = [np.asarray(m, dtype=bool) for m in by_channel.values()]
        chambers = _channel_chambers(list(by_channel))
        counts = {"All cells": [m.size for m in masks],
                  "Responders": [int(m.sum()) for m in masks],
                  "Non-responders": [int((~m).sum()) for m in masks]}
        for cells, fig in figs.items():
            v = counts[cells]
            rows.append({
                "Figure": fig, "Experiment": exp, "Cells": cells,
                "Measure": "Cells (count)", "Comparison": "Total over chambers",
                "Test": DESCRIPTIVE, "Replicate unit": "chamber", "n": len(v),
                "Replicates": "; ".join(chambers),
                "Replicate values": "; ".join(str(x) for x in v),
                "Estimate": sum(v),
            })
    # The PCA panel's own totals must match
    _, _, fill = _mosaic_cell("c2c12_corr_pca_responses", "pooled_pca_only")
    total = {r["Cells"]: r["Estimate"] for r in rows if r["Experiment"] == C2C12}
    assert (fill["n_cells"], fill["n_responders"]) == (
        total["All cells"], total["Responders"]), fill
    return rows


def threshold_rows():
    """Each chamber's responder threshold T: the (1 − alpha) percentile of the
    null |mean response| over the chamber's cells and pseudo-replicates. A cell
    is a responder when its mean response crosses T in the stimulus's
    direction (≥ +T for DMSO, ≤ −T for acid)."""
    rows = []
    for exp, figs in COUNT_FIGS.items():
        data = load_analysis_cache(exp, "responders")["data"]
        pct = 100 * (1 - data["params"]["alpha"])
        sign = ("≥ +T" if EXPERIMENTS[exp].get("response_direction", "increase") == "increase"
                else "≤ −T")
        thresholds = data["thresholds"]
        for (ch, t), chamber in zip(thresholds.items(), _channel_chambers(list(thresholds))):
            name = "Single chamber" if chamber == SINGLE_CHAMBER else f"Chamber {chamber}"
            rows.append({
                "Figure": figs["Responders"], "Experiment": exp, "Cells": "All cells",
                "Measure": "Responder threshold T (ΔF/F₀)",
                "Comparison": (f"{name}: {pct:g}th percentile of the chamber's null "
                               f"|mean response|; responder if mean response {sign}"),
                "Test": DESCRIPTIVE, "Replicate unit": "cell",
                "n": len(data["masks"][ch]), "Estimate": _g(t),
            })
    return rows


def _corr_rows(mosaic, spec_key):
    """Per-chamber Mantel rows for every ``spec_key`` cell of ``mosaic``."""
    m = MOSAICS[mosaic]
    exp = m["experiments"][0]
    per_channel = load_analysis_cache(exp, "correlation_distance")["data"]["per_channel"]
    rows = []
    for mkey, (spec, match) in sorted(m["cells"].items()):
        if spec != spec_key:
            continue
        for i, entry in enumerate(per_channel):
            if match.get("ch", entry["ch"]) != entry["ch"]:
                continue
            tests = [(c, _tested(entry["mantel"].get(key))) for c, key in PAIR_SUBSETS]
            tests = [(c, t) for c, t in tests if t]
            adj = holm_correction([t["p_value"] for _, t in tests])
            for (cells, t), a in zip(tests, adj):
                rows.append({
                    "Figure": _fig_label(mosaic, mkey), "Experiment": exp,
                    "Cells": cells, "Measure": "Pearson r vs distance",
                    "Comparison": f"Chamber {_chamber_name(entry, i)}",
                    "Test": f"{MANTEL}, {t['n_perm']} permutations",
                    "Replicate unit": "cell", "n": t["n_cells"],
                    "Estimate": _g(t["r_obs"]), "p": _g(t["p_value"]),
                    "Holm family size": len(tests), "p (Holm-adjusted)": _g(a),
                })
    return rows


def fig6a_rows():
    """Fig 6a: per-chamber Mantel r of the responders' and the non-responders'
    pairs, each tested across chambers (the panel's two tests, Holm-adjusted
    together), the per-chamber Mantel tests they combine (each chamber's two
    Holm-adjusted together, as in Fig 10), then the descriptive fits over the
    pooled pairs."""
    mosaic = "c2c12_corr_pca_responses"
    mkey, payload, _ = _mosaic_cell(mosaic, "corr_vs_dist_combined_pearson")
    fig = _fig_label(mosaic, mkey)
    data = load_analysis_cache(C2C12, "correlation_distance")["data"]
    rows, ps = [], []
    for cells, key in PAIR_SUBSETS:
        r = [_tested(e["mantel"][key])["r_obs"] for e in data["per_channel"]
             if _tested(e["mantel"][key])]
        row, p = _t_row(r)
        cached = data["combined"][f"p_{key.lower()}"]["p_value"]
        assert np.isclose(p, cached), (cells, p, cached)
        row.update({"Figure": fig, "Experiment": C2C12,
                    "Cells": cells, "Measure": "Per-chamber Mantel r",
                    "Comparison": "Mean across chambers vs 0"})
        rows.append(row)
        ps.append(p)
    adj = holm_correction(ps)
    # The legend's Holm p is the same adjustment
    assert np.allclose(adj, [payload["p_rr_holm"], payload["p_nn_holm"]]), adj
    for row, a in zip(rows, adj):
        row.update({"Holm family size": len(ps), "p (Holm-adjusted)": _g(a)})
    per_chamber = _corr_rows(mosaic, "corr_vs_dist_combined_pearson")
    for row in per_chamber:
        row["Figure"] = fig + " (per chamber, input to the test above)"
    d, c = payload["pw_dist"], payload["pw_corr"]
    letters = _letters(len(data["per_channel"]))
    pooled = f"Pairs pooled over chambers {letters[0]}–{letters[-1]}"
    fits = []
    for cells, key in PAIR_SUBSETS:
        m = np.asarray(payload["pair_classes"][key], dtype=bool)
        fits += _fit_rows({"Figure": fig, "Experiment": C2C12, "Cells": cells},
                          d[m], c[m], pooled)
    return rows + per_chamber + fits


def fig6bc_rows():
    """Fig 6b PCA variance explained; Fig 6c values the log axis cannot show
    and each group's median height per train."""
    mosaic = "c2c12_corr_pca_responses"
    mkey, _, fill = _mosaic_cell(mosaic, "pooled_pca_only")
    rows = [{"Figure": _fig_label(mosaic, mkey), "Experiment": C2C12,
             "Cells": "All cells", "Measure": f"Variance explained by PC{i + 1} (%)",
             "Comparison": "PCA over cells pooled from all chambers",
             "Test": DESCRIPTIVE, "Replicate unit": "cell", "n": fill["n_cells"],
             "Estimate": _g(fill[f"evr{i}_pct"])} for i in range(2)]
    mkey, payload, _ = _mosaic_cell(mosaic, "response_violin_split")
    fig = _fig_label(mosaic, mkey)
    for cells, key in (("Responders", "violin_data_responders"),
                       ("Non-responders", "violin_data_nonresponders")):
        v = np.concatenate(payload[key])
        base = {"Figure": fig, "Experiment": C2C12, "Cells": cells,
                "Comparison": f"Of the n cell × stimulus peak heights ({len(payload[key])} stimuli)",
                "Test": DESCRIPTIVE, "Replicate unit": "cell × stimulus",
                "n": v.size}
        n_le0 = int((v <= 0).sum())
        rows += [{**base, "Measure": "Peak heights ≤ 0, not drawn (count)",
                  "Estimate": n_le0},
                 {**base, "Measure": "Peak heights ≤ 0, not drawn (%)",
                  "Estimate": _g(100 * n_le0 / v.size)}]
        hidden = np.sort(v[(v > 0) & (v < _SPLIT_LOG_YMIN)])
        rows.append({**base,
                     "Measure": f"Positive peak heights below the {_SPLIT_LOG_YMIN:g} axis minimum (count)",
                     "Replicate values": "; ".join(_g(x) for x in hidden),
                     "Estimate": hidden.size})
        # Median per train over the heights the log axis draws (> 0)
        k = payload["n_per_train"]
        for t in range(len(payload[key]) // k):
            h = np.concatenate(payload[key][t * k:(t + 1) * k])
            h = h[h > 0]
            rows.append({**base, "Measure": "Median peak height, heights > 0 (ΔF/F₀)",
                         "Comparison": f"Train {t + 1} (cell × stimulus values pooled over its {k} stimuli)",
                         "n": h.size, "Estimate": _g(np.median(h))})
    return rows


def fig7_rows():
    """Fig 7: every test a train-means panel draws, from its render payload,
    after the chamber means per train (c–e) and, for e, the share of cells in
    each returns bin."""
    mosaic = "c2c12_train_dynamics"
    m = MOSAICS[mosaic]
    rows = []
    for mkey, (spec_key, match) in sorted(m["cells"].items()):
        _, payload, fill = _find_instance(C2C12, spec_key, match)
        if "train_p" not in payload:
            continue
        measure = spec_key.removeprefix("train_dyn_").removesuffix("_cells").removesuffix("_bars")
        rest = measure == "anticipation"
        means = np.asarray(payload["chan_train_means"], dtype=float)
        n_tr = means.shape[1]
        base = {"Figure": _fig_label(mosaic, mkey), "Experiment": C2C12,
                "Cells": ("Responders" if fill["subset_suffix"] == "_responders"
                          else "All cells"),
                "Measure": MEASURE_LABELS[measure]}
        if payload.get("chance") is None:
            # No per-train test: the chamber means are descriptive
            for t in range(n_tr):
                rows.append(_chamber_means_row(
                    means[:, t], **base,
                    Comparison=f"Train {t + 1} (chamber mean over cells)"))
        if measure == "returns":
            shares = returns_shares(payload["cell_values"], payload["n_per_train"]) * 100
            for t in range(n_tr):
                for b, (_, _, label) in enumerate(RETURNS_BINS):
                    rows.append(_chamber_means_row(shares[:, b, t], **{
                        **base,
                        "Measure": f"Cells returning to baseline on {label} pulses (%)",
                        "Comparison": f"Train {t + 1} (share of chamber's cells)"}))
        tests = []
        if payload.get("chance") is not None:
            for t in range(n_tr):
                label = f"Rest after train {t + 1}" if rest else f"Train {t + 1}"
                tests.append((f"{label} vs {payload['chance']:g}", means[:, t],
                              payload["chance"], payload["p_chance_raw"][t],
                              payload["p_chance"][t]))
        label = (f"Rest after train {n_tr} − rest after train 1" if rest
                 else f"Train {n_tr} − train 1")
        tests.append((label, payload["diffs"], 0.0, payload["train_p_raw"],
                      payload["train_p"]))
        for comparison, values, chance, p_raw, p_adj in tests:
            row, p = _t_row(values, chance)
            assert np.isclose(p, p_raw), (mkey, comparison, p, p_raw)
            row.update(base, **{"Comparison": comparison,
                                "Holm family size": payload["n_tests"],
                                "p (Holm-adjusted)": _g(p_adj)})
            rows.append(row)
    return rows


def fig10_rows():
    """Fig 10: each NRK chamber's Mantel tests of the responders' and the
    non-responders' pairs, Holm-adjusted together, then the descriptive fits
    of the subsets the panel draws a line for (the tested ones)."""
    mosaic = "nrk_chambers_dff_corr"
    rows = _corr_rows(mosaic, "corr_vs_dist_channel_pearson")
    m = MOSAICS[mosaic]
    exp = m["experiments"][0]
    for mkey, (spec_key, match) in sorted(m["cells"].items()):
        if spec_key != "corr_vs_dist_channel_pearson":
            continue
        _, payload, fill = _find_instance(exp, spec_key, match)
        fig = _fig_label(mosaic, mkey)
        # The legend's Holm p is the table's (a family of one has none drawn)
        holm = {r["Cells"]: float(r["p (Holm-adjusted)"]) for r in rows
                if r["Figure"] == fig}
        for cells, key in PAIR_SUBSETS:
            drawn = payload[f"p_{key.lower()}_holm"]
            if np.isfinite(drawn):
                assert np.isclose(holm[cells], drawn, rtol=1e-3), (fig, holm)
        d, c = payload["pw_dist"], payload["pw_corr"]
        chamber = f"Chamber {fill['chamber']}"
        for cells, key in PAIR_SUBSETS:
            if not _tested(payload[f"mantel_{key.lower()}"]):
                continue
            m = np.asarray(payload["pair_classes"][key], dtype=bool)
            rows += _fit_rows({"Figure": fig, "Experiment": exp, "Cells": cells},
                              d[m], c[m], chamber)
    # Each panel's fits after its Mantel tests, panels in order (stable sort)
    return sorted(rows, key=lambda r: r["Figure"])


def main():
    rows = (count_rows() + threshold_rows() + fig6a_rows() + fig6bc_rows()
            + fig7_rows() + fig10_rows())
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})
    n_tests = sum(r["Test"] != DESCRIPTIVE for r in rows)
    print(f"Wrote {len(rows)} rows ({n_tests} tests) to {OUT_CSV}")
    for row in rows:
        value = (f"p = {row['p']:<8} Holm = {row.get('p (Holm-adjusted)', '')}"
                 if row["Test"] != DESCRIPTIVE else f"value = {row['Estimate']}")
        print(f"  {row['Figure']:<12.12} {row['Cells']:<14} "
              f"{row['Comparison'][:40]:<40} {value}")


if __name__ == "__main__":
    main()
