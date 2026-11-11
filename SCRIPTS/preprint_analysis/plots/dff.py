"""Render functions for the dF/F0 figures (reads analysis_cache/<exp>/dff.pkl).

The old 2-row ``<ch>_dff`` (corrected + dF/F0, shared x) is decomposed into two
standalone single-axis figures — ``{ch}_dff_raw`` and ``{ch}_dff_norm`` — over
all cells. Experiments that set ``exploratory_figures`` also get the responder /
weak responder subsets of both and the pooled-traces figure. Label/title/legend
text lives centrally in ``figures_spec.py``; these functions pull it from the
passed ``spec``.

Two stacked standalone figures come from the same cache:
``{ch}_responder_traces`` (``responder_trace_figures``) and
``background_dead_frames`` (``filter_dead_frames``).
"""
import numpy as np

from plots._base import (
    PLOT_PARAMS,
    SUBSET_LINE_COLORS,
    chamber_letters,
    clean_axes,
    draw_lines_with_mean,
    draw_stim_spans,
    exploratory,
    legend_text,
    set_time_span,
    title_of,
    xlabel_of,
    ylabel_of,
)

NAME = "dff"

# A background panel's title lists its interpolated frames up to this many;
# a longer list is shortened to its first three, its last and the count
BG_TITLE_MAX_FRAMES = 10

# (filename suffix, subset key) for the cell subsets of each trace figure; the
# last two are exploratory only
SUBSETS = [("", None), ("_responders", "responders"),
           ("_weak_responders", "weak_responders")]


def render_dff_trace(ax, payload, spec, *, fill):
    """One trace-stack panel: every cell faint + the mean, with stim spans.

    Serves both the corrected-fluorescence and the dF/F0 figures — ``payload``
    supplies the matrix (``mat``); ``spec`` supplies the title/ylabel/legend.
    """
    P = PLOT_PARAMS
    clean_axes(ax)
    fmin = payload["frame_min"]
    data = payload["mat"]
    mean_trace = np.nanmean(data, axis=0)
    for row in data:
        ax.plot(fmin, row, color=P["cell_color"], alpha=P["cell_alpha"],
                linewidth=P["cell_lw"], zorder=1)
    ax.plot(fmin, mean_trace, color=P["mean_color"], linewidth=P["mean_lw"],
            zorder=3, label=legend_text(spec, "mean", fill))
    draw_stim_spans(ax, payload["spans"], payload["stim_label"],
                    P["stim_color"], alpha=0.18)
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    ax.legend(fontsize=P["legend_fontsize_large"], loc="upper right");


def render_dff_mean_pooled(ax, payload, spec, *, fill):
    """Pooled responder dF/F0 mean ± 1 SEM."""
    P = PLOT_PARAMS
    clean_axes(ax)
    fmin = payload["frame_min"]
    mean_trace = payload["mean_responders"]
    sem = payload["sem_responders"]
    ax.fill_between(fmin, mean_trace - sem, mean_trace + sem,
                    color=P["pooled_sem_color"], alpha=0.18, linewidth=0,
                    label=legend_text(spec, "sem", fill))
    ax.plot(fmin, mean_trace, color=P["pooled_mean_color"], linewidth=P["mean_lw"],
            label=legend_text(spec, "mean", fill), zorder=3)
    if payload["stim_aligned"]:
        draw_stim_spans(ax, payload["spans"], payload["stim_label"],
                        P["stim_color"], alpha=0.18)
    ax.axhline(0, color="gray", lw=1.0, ls="--", alpha=0.5, zorder=1)
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    ax.legend(fontsize=P["legend_fontsize"], loc="best");


def render_dff_pooled_traces(ax, payload, spec, *, fill):
    """Every dF/F0 trace pooled across channels + the pooled mean (all cells)."""
    P = PLOT_PARAMS
    clean_axes(ax)
    fmin = payload["frame_min"]
    pooled = payload["pooled_dff_all"]
    mean_trace = payload["mean_all"]
    for row in pooled:
        ax.plot(fmin, row, color=P["cell_color"], alpha=P["cell_alpha"],
                linewidth=P["cell_lw"], zorder=1)
    ax.plot(fmin, mean_trace, color=P["pooled_mean_color"], linewidth=P["mean_lw"],
            label=legend_text(spec, "mean", fill), zorder=3)
    if payload["stim_aligned"]:
        draw_stim_spans(ax, payload["spans"], payload["stim_label"],
                        P["stim_color"], alpha=0.18)
    ax.axhline(0, color="gray", lw=1.0, ls="--", alpha=0.5, zorder=1)
    ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
    ax.set_title(title_of(spec, fill), fontsize=P["title_fontsize"],
                 fontweight=P["title_fontweight"])
    ax.legend(fontsize=P["legend_fontsize"], loc="best");


def render_responder_traces(axes, payload, spec, *, fill):
    """Weak responders' dF/F0 (top) and responders' (bottom), thin lines under
    the group mean ± 1 s.e.m., on a shared y-range from the
    ``trace_ylim_pct`` percentiles of the channel's values."""
    P = PLOT_PARAMS
    fmin = payload["frame_min"]
    mat = payload["dff_mat"]
    mask = payload["mask"]
    lo, hi = np.nanpercentile(mat, P["trace_ylim_pct"])
    pad = 0.05 * (hi - lo)
    for ax, key, rows in zip(axes, ("weak_responders", "responders"),
                             (mat[~mask], mat[mask])):
        clean_axes(ax)
        line_color, mean_color = SUBSET_LINE_COLORS[key]
        if len(rows):
            mean = np.nanmean(rows, axis=0)
            sem = (np.nanstd(rows, axis=0, ddof=1) / np.sqrt(len(rows))
                   if len(rows) > 1 else np.zeros_like(mean))
            draw_lines_with_mean(
                ax, fmin, rows, mean, sem,
                line_color=line_color, mean_color=mean_color,
                line_alpha=P["cell_alpha"],
                mean_label=legend_text(spec, "mean", fill),
                band_label=legend_text(spec, "sem", fill),
            )
        draw_stim_spans(ax, payload["spans"], payload["stim_label"],
                        P["stim_color"], alpha=0.18)
        ax.axhline(0, color="gray", lw=1.0, ls="--", alpha=0.5, zorder=0)
        set_time_span(ax, fmin[0], fmin[-1])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
        ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
        ax.set_title(
            title_of(spec, dict(fill, group=legend_text(spec, key, fill),
                                n_cells=len(rows))),
            fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
        ax.legend(fontsize=P["legend_fontsize"], loc="upper left");


def _frame_list(dead):
    """Title text for a panel's interpolated frame numbers."""
    dead = [str(int(f)) for f in dead]
    if not dead:
        return "none"
    if len(dead) <= BG_TITLE_MAX_FRAMES:
        return ", ".join(dead)
    return f"{', '.join(dead[:3])}, …, {dead[-1]} ({len(dead)} frames)"


def render_background(axes, payload, spec, *, fill):
    """One panel per chamber: the sampled background per frame with its dead
    frames circled, over the detection rule's rolling median when there is
    one. One shared legend under the panels."""
    P = PLOT_PARAMS
    listed = payload["listed"]
    for ax, (letter, d) in zip(axes, payload["chambers"]):
        clean_axes(ax)
        # A lone unlettered chamber is named by its cell line
        chamber = (legend_text(spec, "chamber", dict(fill, letter=letter))
                   if letter else fill["cell_line"])
        bg = d["bg"]
        frames = np.arange(bg.size)
        dead = d["dead_frames"]
        draw_stim_spans(ax, d["stim_spans"], d["stim_label"], P["stim_color"],
                        alpha=0.18)
        if d["median"] is not None:
            ax.plot(frames, d["median"], color=P["bg_median_color"],
                    linewidth=P["mean_lw"], zorder=2,
                    label=legend_text(spec, "median", fill))
        ax.plot(frames, bg, color=P["bg_trace_color"], linewidth=P["cell_lw"],
                zorder=3, label=legend_text(spec, "bg", fill))
        ax.plot(dead, bg[dead], linestyle="none", marker="o",
                markersize=P["dead_frame_markersize"], markerfacecolor="none",
                markeredgecolor=P["dead_frame_color"], markeredgewidth=1.0,
                zorder=5,
                label=legend_text(spec, "dead_listed" if listed else "dead", fill))
        ax.set_xlabel(xlabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
        ax.set_ylabel(ylabel_of(spec, fill), fontsize=P["axis_label_fontsize"])
        ax.set_title(
            title_of(spec, dict(fill, chamber=chamber, frame_list=_frame_list(dead))),
            fontsize=P["title_fontsize"], fontweight=P["title_fontweight"])
    axes[0].figure.legend(*axes[0].get_legend_handles_labels(),
                          loc="outside lower center", ncols=2,
                          fontsize=P["legend_fontsize"]);


def iter_figures(blob, exp_name):
    """Yield ``(spec_key, payload, fill)`` for every dff figure of one exp."""
    data = blob["data"]
    cell_line = blob["meta"]["cell_line"]
    extra = exploratory(exp_name)
    subsets = SUBSETS if extra else SUBSETS[:1]

    for ch, d in data["per_channel"].items():
        n_all = d["n_all"]
        common = {"frame_min": d["frame_min"], "spans": d["spans"],
                  "stim_label": d["stim_label"]}
        for suffix, subset in subsets:
            if subset is None:
                sel = slice(None)
                cell_str = f"{n_all} cells"
            else:
                mask = d["mask"] if subset == "responders" else ~d["mask"]
                if not mask.any():
                    continue
                sel = mask
                word = "responder" if subset == "responders" else "weak responder"
                cell_str = f"{int(mask.sum())}/{n_all} {word} cells"
            fill = {"exp_name": exp_name, "ch": ch, "subset_suffix": suffix,
                    "cell_str": cell_str, "n_stims": d["n_stims"]}
            yield ("dff_raw", {**common, "mat": d["raw_mat"][sel]}, dict(fill))
            yield ("dff_norm", {**common, "mat": d["dff_mat"][sel]},
                   dict(fill, f0_note=d["f0_note"]))

    for ch, d in (data.get("responder_traces") or {}).items():
        yield ("responder_traces", d, {"exp_name": exp_name, "ch": ch})

    background = data.get("background")
    if background is not None:
        per_channel = background["per_channel"]
        yield ("background_dead_frames",
               {"chambers": list(zip(chamber_letters(list(per_channel)),
                                     per_channel.values())),
                "listed": background["listed"]},
               {"exp_name": exp_name, "cell_line": cell_line,
                "n_chambers": len(per_channel),
                "window": background["window"], "mad_k": background["mad_k"]})

    pooled = data["pooled"]
    if pooled is not None:
        if pooled["mean_responders"] is not None:
            yield ("dff_mean_pooled_responders", pooled,
                   {"exp_name": exp_name, "cell_line": cell_line,
                    "n_total": pooled["n_total_responders"]})
        unthinned = data.get("pooled_unthinned")
        if unthinned is not None and unthinned["mean_responders"] is not None:
            yield ("dff_mean_pooled_responders_unthinned", unthinned,
                   {"exp_name": exp_name, "cell_line": cell_line,
                    "n_total": unthinned["n_total_responders"]})
        if not extra:
            return
        per_ch_str = ", ".join(f"{ch}: {n}" for ch, n in pooled["per_channel_counts"])
        yield ("dff_pooled_traces", pooled,
               {"exp_name": exp_name, "per_ch_str": per_ch_str,
                "n_total": int(pooled["pooled_dff_all"].shape[0])})
