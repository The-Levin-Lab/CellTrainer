"""Write every statistical test drawn in preprint Figs 6a, 7 and 10 to one
table, for the supplementary statistics table.

    python SCRIPTS/preprint_analysis/make_stats_table.py

Reads the analysis caches only. Fig 7 rows come from the payloads the mosaic
renders, so their Holm-adjusted p-values are the ones its stars and brackets
use; each t-test is recomputed from the chamber values and checked against
the cached p. Writes ``results/stats/supplementary_table_statistics.csv``
(UTF-8 with BOM, so Excel shows Δ and − correctly).
"""
import csv
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.config import OUT_ROOT
from common.io_paths import load_analysis_cache
from common.stats import holm_correction, one_sample_t_dz
from plots.mosaics import MOSAICS, _find_instance, panel_letter

OUT_CSV = os.path.join(OUT_ROOT, "stats", "supplementary_table_statistics.csv")

COLUMNS = [
    "Figure", "Experiment", "Cells", "Measure", "Comparison", "Test",
    "Replicate unit", "n", "Replicate values", "Estimate", "95% CI low",
    "95% CI high", "t", "df", "Cohen's dz", "p", "Holm family size",
    "p (Holm-adjusted)",
]

T_TEST = "One-sample t-test vs 0, two-sided"
MANTEL = "Mantel permutation test (cell labels)"

# Fig 7 measure (cache key) -> row label
MEASURE_LABELS = {
    "height": "Mean peak height (ΔF/F₀)",
    "width": "Mean peak width (min)",
    "returns": "Pulses returning to baseline (of 5)",
    "net_height": "Height trend score",
    "net_width": "Width trend score",
    "anticipation": "Anticipation (rest z at +10 min)",
}


def _g(x, fmt=".3g"):
    return "" if x is None or not np.isfinite(x) else format(x, fmt)


def _t_row(values, chance=0.0):
    """t-test of ``values`` against ``chance``: estimate (mean of ``values``),
    95% CI, t, df, dz and p, ready for the table."""
    v = np.asarray(values, dtype=float)
    res = one_sample_t_dz(v - chance)
    n = res["n"]
    lo, hi = stats.t.interval(0.95, n - 1, loc=v.mean(), scale=stats.sem(v))
    return {
        "Test": T_TEST if chance == 0 else f"One-sample t-test vs {chance:g}, two-sided",
        "Replicate unit": "chamber", "n": n,
        "Replicate values": "; ".join(f"{x:.3g}" for x in v),
        "Estimate": _g(v.mean()), "95% CI low": _g(lo), "95% CI high": _g(hi),
        "t": _g(res["t_stat"], ".2f"), "df": n - 1,
        "Cohen's dz": _g(res["cohen_dz"], ".2f"), "p": _g(res["p_value"]),
    }, res["p_value"]


def _fig_label(mosaic, mkey):
    m = MOSAICS[mosaic]
    return f"Fig. {m['preprint_fig']}{panel_letter(m, mkey)}"


def _corr_rows(mosaic, spec_key):
    """Per-chamber Mantel rows for every ``spec_key`` cell of ``mosaic``."""
    m = MOSAICS[mosaic]
    exp = m["experiments"][0]
    per_channel = load_analysis_cache(exp, "correlation_distance")["data"]["per_channel"]
    rows = []
    for mkey, (spec, match) in sorted(m["cells"].items()):
        if spec != spec_key:
            continue
        for entry in per_channel:
            if match.get("ch", entry["ch"]) != entry["ch"]:
                continue
            tests = [("Responders", entry["mantel"].get("RR")),
                     ("All cells", entry["mantel"].get("all"))]
            tests = [(c, t) for c, t in tests if t and not t.get("insufficient")]
            adj = holm_correction([t["p_value"] for _, t in tests])
            for (cells, t), a in zip(tests, adj):
                rows.append({
                    "Figure": _fig_label(mosaic, mkey), "Experiment": exp,
                    "Cells": cells, "Measure": "Pearson r vs distance",
                    "Comparison": f"Chamber {entry['chamber']}",
                    "Test": f"{MANTEL}, {t['n_perm']} permutations",
                    "Replicate unit": "cell", "n": t["n_cells"],
                    "Estimate": _g(t["r_obs"]), "p": _g(t["p_value"]),
                    "Holm family size": len(tests), "p (Holm-adjusted)": _g(a),
                })
    return rows


def fig6a_rows():
    """Fig 6a: per-chamber Mantel r tested across chambers (the panel's two
    tests, Holm-adjusted together), then the per-chamber Mantel tests they
    combine (descriptive, outside the family)."""
    mosaic = "c2c12_corr_pca_responses"
    m = MOSAICS[mosaic]
    exp = m["experiments"][0]
    mkey = next(k for k, (s, _) in m["cells"].items()
                if s == "corr_vs_dist_combined_pearson")
    data = load_analysis_cache(exp, "correlation_distance")["data"]
    rows, ps = [], []
    for cells, key in (("Responders", "RR"), ("All cells", "all")):
        r = [e["mantel"][key]["r_obs"] for e in data["per_channel"]
             if not e["mantel"][key].get("insufficient")]
        row, p = _t_row(r)
        cached = data["combined"]["p_rr" if key == "RR" else "p_all"]["p_value"]
        assert np.isclose(p, cached), (cells, p, cached)
        row.update({"Figure": _fig_label(mosaic, mkey), "Experiment": exp,
                    "Cells": cells, "Measure": "Per-chamber Mantel r",
                    "Comparison": "Mean across chambers vs 0"})
        rows.append(row)
        ps.append(p)
    for row, a in zip(rows, holm_correction(ps)):
        row.update({"Holm family size": len(ps), "p (Holm-adjusted)": _g(a)})
    per_chamber = _corr_rows(mosaic, "corr_vs_dist_combined_pearson")
    for row in per_chamber:
        row.update({"Figure": row["Figure"] + " (per chamber, input to the test above)",
                    "Holm family size": "", "p (Holm-adjusted)": ""})
    return rows + per_chamber


def fig7_rows():
    """Fig 7: every test a train-means panel draws, from its render payload."""
    mosaic = "c2c12_train_dynamics"
    m = MOSAICS[mosaic]
    exp = m["experiments"][0]
    rows = []
    for mkey, (spec_key, match) in sorted(m["cells"].items()):
        _, payload, fill = _find_instance(exp, spec_key, match)
        if "train_p" not in payload:
            continue
        measure = spec_key.removeprefix("train_dyn_").removesuffix("_cells").removesuffix("_bars")
        rest = measure == "anticipation"
        means = np.asarray(payload["chan_train_means"], dtype=float)
        n_tr = means.shape[1]
        base = {"Figure": _fig_label(mosaic, mkey), "Experiment": exp,
                "Cells": ("Responders" if fill["subset_suffix"] == "_responders"
                          else "All cells"),
                "Measure": MEASURE_LABELS[measure],
                "Holm family size": payload["n_tests"]}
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
                                "p (Holm-adjusted)": _g(p_adj)})
            rows.append(row)
    return rows


def fig10_rows():
    """Fig 10: each NRK chamber's two Mantel tests, Holm-adjusted together."""
    return _corr_rows("nrk_chambers_dff_corr", "corr_vs_dist_channel_pearson")


def main():
    rows = fig6a_rows() + fig7_rows() + fig10_rows()
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})
    print(f"Wrote {len(rows)} tests to {OUT_CSV}")
    for row in rows:
        print(f"  {row['Figure']:<12.12} {row['Cells']:<11} {row['Comparison']:<45} "
              f"p = {row['p']:<8} Holm = {row.get('p (Holm-adjusted)', '')}")


if __name__ == "__main__":
    main()
