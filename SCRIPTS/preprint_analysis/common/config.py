"""Shared configuration for the preprint analysis pipeline."""

import os


# =============================================================================
# Output / cache locations
# =============================================================================
OUT_ROOT = "results"
CACHE_DIR = os.path.join(OUT_ROOT, "bg_cache")  # created when a cache is first written

DATA_DIR = "SCRIPTS/preprint_analysis/data"


# =============================================================================
# Pipeline toggles
# =============================================================================
# Set to True to force a rebuild of the per-experiment background cache
RECOMPUTE_BG = False

# Fallback peak window used only when an experiment defines neither
# ``response_window_minutes`` nor ``response_window``: the response extremum
# is searched in the single frame ``[stim+PEAK_OFFSET, stim+PEAK_OFFSET+1)``.
# Every current experiment defines a window, so this is not exercised.
PEAK_OFFSET = 2

# Acidic-pulse dedup window. Any acidic-media request within this many frames
# of the previously-kept pulse is treated as a duplicate (the previous pulse
# is still being delivered — pulses last ~30 seconds). Tune for your frame
# rate: at 1 Hz, 30 frames ≈ 30 s.
PULSE_DEDUP_FRAMES = 10

# Marker string in monitoring.log that identifies a stimulus event.
ACID_ACTION = "add acidic media"


# =============================================================================
# Background-fit configuration
# =============================================================================
BG_FIT = {
    "clearance_r": 40,        # required cell-free radius around each sample point
    "sample_r": 30,           # radius used for local background sample means
    "grid_n": 25,             # NxN candidate sampling grid
    "search_r": 180,          # max drift from grid point when snapping to clear pixels
    "n_mask_snapshots": 15,   # masks per channel used to build the cell-free map
    "poly_degree": 4,         # degree of smooth 2D polynomial background fit
    "min_grid_n": 160,        # coarse grid used to find the fitted-field minimum
}


# =============================================================================
# Imaging calibration
# =============================================================================
PIXELS_PER_UM = 1.801  # 0.555 μm/pixel; converts cell-center distances to μm


# =============================================================================
# Per-stimulus response measurement
# =============================================================================
# Pre-stim baseline window (frames) used for every per-stim Δ
PRESTIM_BASELINE_FRAMES = 5


# =============================================================================
# Learning-score configuration
# =============================================================================
LEARNING_STIMS_PER_TRAIN = 5  # Each DMSO train is 5 pulses (3 trains/expt).


# =============================================================================
# Cadence matching (frame-rate correction for experiments that set
# "cadence_match")
# =============================================================================
# C2C12 frames arrive at mixed ~21 s / ~42 s gaps until minute ~89, then at a
# steady ~21 s, so train 1 is sampled more sparsely than trains 2-3. Before any
# analysis, the fast-sampled stretch is thinned to copy the frame pattern
# around the matching train-1 pulse (common/cadence.py).
CADENCE_MATCH = {
    "fast_frame_s": 30,          # gaps below this set the acquisition grid step (~21 s)
}


# =============================================================================
# Experiment definitions
# =============================================================================
# stim_frames accepts:
#   - list[int]              → applied to every channel
#   - dict[ch, list[int]]    → per-channel override
#
# stim_logs (optional, overrides stim_frames for that channel):
#   dict[ch, (monitoring.log path, log channel number 1|2)]
#   Frames where action == 'add acidic media' are treated as stimuli.
#
# timestamps (optional): dict[ch, per-frame timestamp CSV path]
#
# stim_minutes (optional, used with 'timestamps'):
#   list[float] minutes from perfusion start. Each channel's stim frame is the
#   frame whose absolute datetime is nearest to ``perfusion_start + stim_min``.
#   ``perfusion_start`` defaults to the earliest frame-0 datetime across the
#   channels listed in 'timestamps' (override with 'perfusion_start').
#
# response_window_minutes (optional):
#   (lo_min, hi_min) — search interval for the response extremum, in minutes
#   after stim onset. Converted to per-channel frame offsets via timestamps
#   (common.time_axis.response_window_frames). Preferred over the frame-based
#   'response_window' when frame rates differ across experiments.
#
# response_window (optional, frame-based fallback):
#   (lo, hi) frame offsets — search [stim+lo, stim+hi). Used only when
#   'response_window_minutes' is absent.
#
# time_windows (optional, with 'response_window_minutes' and
# 'baseline_window_minutes'):
#   True takes both windows literally in physical time around each stimulus
#   (common.baseline_window.stim_windows) instead of as frame counts: the
#   response extremum is searched over every frame 'response_window_minutes'
#   after onset, and the baseline is the mean of every frame
#   'baseline_window_minutes' = (near, far) minutes BEFORE onset. Without it,
#   the baseline is the PRESTIM_BASELINE_FRAMES frames before the stimulus and
#   the response window is 'response_window_minutes' converted to a frame count.
#
# corr_train_windows (optional, with 'stim_minutes'):
#   True computes the pairwise correlation vs distance
#   (analyze_correlation_distance.py) separately within each stimulus train
#   and averages the per-train r, so the rest periods never enter it. Pulses
#   group into trains of LEARNING_STIMS_PER_TRAIN; a train runs from its first
#   pulse onset to one nominal pulse spacing ('stim_minutes') after its last,
#   every frame in between. Without it, the correlation runs over the full
#   dF/F0 time series.
#
# exploratory_figures (optional):
#   True also renders the standalone figures no mosaic uses: the responder /
#   weak responder dF/F0 trace stacks and the pooled dF/F0 traces (and has
#   analyze_dff.py cache the pooled all-cells matrix they need). Without it,
#   make_figures.py renders only the mosaic panels.
#
# responder_trace_figures (optional):
#   True also renders each channel's weak responder and responder dF/F0
#   traces (``{ch}_responder_traces``; no mosaic uses it).
#
# sliding_corr_window_minutes (optional):
#   Window width (min) of the per-channel sliding-window correlation figure
#   (``{ch}_sliding_corr``; no mosaic uses it). Unset = no figure.
EXPERIMENTS = {
    "c2c12_dmso_09APR26": {
        "dir": "EXPERIMENTS/other/c2c12_dmso_pulses_perfusion_09APR26",
        "cell_line": "C2C12",   # display label for figure titles
        "channels": ["channel 1", "channel 2", "channel 3"],
        "stim_frames": [],   # auto-filled by stim_minutes/timestamps below
        # F0 is computed automatically from stim_frames (mean of frames 0..first_stim-1).
        # 15 min neutral, then 3 blocks of (5x: 2 min DMSO + 8 min neutral) separated
        # by 30 min neutral. The first 15 min is treated as a single neutral block
        # (the priming sub-step is invisible at the cell side).
        "stim_minutes": [
            15, 25, 35, 45, 55,
            95, 105, 115, 125, 135,
            175, 185, 195, 205, 215,
        ],
        "stim_duration_minutes": 2.0,
        "stim_label": "DMSO pulse (2 min)",
        # DMSO drives luminosity *up* — the response is the post-stim maximum.
        "response_direction": "increase",
        # Search for the response extremum 0.5–5.0 min after stim onset, over
        # the baseline = mean of the frames 0.5–3.0 min before onset. Both are
        # physical time (time_windows), not frame counts, because the frame
        # gap changes within the recording.
        "response_window_minutes": (0.5, 5.0),
        "baseline_window_minutes": (0.5, 3.0),
        "time_windows": True,
        # Frames come at mixed ~21/42 s gaps until minute ~89, then every
        # ~21 s: the frames after minute ~89 are thinned to train 1's frame
        # pattern before any analysis (CADENCE_MATCH above)
        "cadence_match": True,
        # Whole-field flash frames: detected from the sampled background (no
        # ``bad_frames_file``) and interpolated before the cadence thinning
        "filter_dead_frames": True,
        # Standalone figures outside the mosaics (see the key notes above)
        "responder_trace_figures": True,
        "sliding_corr_window_minutes": 10.5,
        "timestamps": {
            "channel 1": f"{DATA_DIR}/c2c12_dmso_09APR26/timestamps/C2C12 DMSO perfusion 09APR26 channel 1 timestamps.csv",
            "channel 2": f"{DATA_DIR}/c2c12_dmso_09APR26/timestamps/C2C12 DMSO perfusion 09APR26 channel 2 timestamps.csv",
            "channel 3": f"{DATA_DIR}/c2c12_dmso_09APR26/timestamps/C2C12 DMSO perfusion 09APR26 channel 3 timestamps.csv",
        },
        # Optional: 'perfusion_start': '09-Apr-2026 14:08:16'
        # Default = earliest frame-0 datetime across channels listed in 'timestamps'.
        # Per-channel cell filter: only cells whose frame-0 (x0, y0) lies on a
        # non-zero pixel of the listed mask are kept. The masks are the
        # frame-0 Cellpose masks after an interactive circle + cell-area
        # selection, stored compressed.
        "cell_mask_filter": {
            "channel 1": f"{DATA_DIR}/c2c12_dmso_09APR26/channel_1_image_0_a_timepoint_00000_circle_area_filtered.npz",
            "channel 2": f"{DATA_DIR}/c2c12_dmso_09APR26/channel_2_image_0_a_timepoint_00000_circle_area_filtered.npz",
            "channel 3": f"{DATA_DIR}/c2c12_dmso_09APR26/channel_3_image_0_a_timepoint_00000_circle_area_filtered.npz",
        },
    },
    "pc3_dmso_23MAR26": {
        "dir": "EXPERIMENTS/other/PC3 DMSO pulses perfusion 23MAR26",
        "cell_line": "PC-3",   # display label for figure titles
        # Single-channel dataset: data lives at <dir>/{frames,masks,analysis}
        # directly. The "channel 1" name is purely a label (preserved as a
        # state key and in figure filenames); ``single_channel_root`` short-
        # circuits the per-channel subdir in path resolution.
        "channels": ["channel 1"],
        "single_channel_root": True,
        "stim_frames": [],   # auto-filled by stim_minutes/timestamps below
        # Same DMSO schedule as c2c12_dmso_09APR26 except for the acclimation
        # window: 10 min normal medium (vs 15 min for C2C12), then 3 trains of
        # 5 pulses (2 min DMSO + 8 min normal each), with 30 min rest between
        # trains. Total runtime 220 min.
        "stim_minutes": [
            10, 20, 30, 40, 50,
            90, 100, 110, 120, 130,
            170, 180, 190, 200, 210,
        ],
        "stim_duration_minutes": 2.0,
        "stim_label": "DMSO pulse (2 min)",
        "response_direction": "increase",
        # Same physical window as c2c12_dmso_09APR26 (0.5–5.0 min after stim
        # onset). The PC3 camera runs ~7 s/frame, so the old frame-based
        # (1, 8) ended only ~50 s post-stim — before the DMSO response had
        # developed. Converting per channel via timestamps fixes that
        # frame-rate mismatch. Baseline and window are physical time
        # (time_windows), as for c2c12_dmso_09APR26: baseline = mean of the
        # frames 0.5–3.0 min before onset.
        "response_window_minutes": (0.5, 5.0),
        "baseline_window_minutes": (0.5, 3.0),
        "time_windows": True,
        # The PC3 camera occasionally produces dark/dropped (and flash)
        # frames that corrupt the per-cell traces. Rather than auto-detecting
        # them, the exact frames to mask are listed explicitly in
        # ``bad_frames_file`` (0-based frame indices; the light/dark label
        # column is informational only). mask_dead_frames() masks them to
        # NaN and fill_dead_frames() linearly interpolates over them.
        "filter_dead_frames": True,
        "bad_frames_file": (
            f"{DATA_DIR}/pc3_dmso_23MAR26/"
            "PC3 bad frames light and dark.txt"
        ),
        # Standalone figures outside the mosaics (see the key notes above)
        "responder_trace_figures": True,
        "sliding_corr_window_minutes": 3.5,
        "timestamps": {
            "channel 1": f"{DATA_DIR}/pc3_dmso_23MAR26/PC3 DMSO pulses perfusion 23MAR26 timestamps.csv",
        },
    },
    "nrk_acid_13APR26": {
        "dir": "EXPERIMENTS/other/nrk_acid_feedback_experiment_13APR26",
        "cell_line": "NRK",   # display label for figure titles
        "channels": ["channel 1 A", "channel 1 C", "channel 2 B", "channel 2 D"],
        "stim_frames": [],   # auto-filled by stim_logs below
        # F0 is computed automatically from stim_frames (mean of frames 0..first_stim-1).
        # Acid pulse delivery window is ~30 s.
        "stim_duration_minutes": 0.5,
        "stim_label": "Acid pulse (30 s)",
        # Acid drives luminosity *down* — the response is the post-stim minimum.
        "response_direction": "decrease",
        # Short 30 s acid pulse: window kept frame-based (not minutes).
        "response_window": (1, 8),
        # Only the first 30 min of NRK data are analyzed; everything past
        # this is dropped from corrected_lum/bg_trace/stim_frames before any
        # plot runs (see clip_experiments_to_time_window).
        "time_window_minutes": 30.0,
        "exploratory_figures": True,
        # Closed-loop controller logs, one folder per controller run. Each
        # monitoring.log holds both channels of its run (the log-channel number
        # below selects one); analyze_nrk_hardware_log also reads the sibling
        # luminosity_log_channel{N}.json. The ONIX server address and machine
        # paths are scrubbed from the logs.
        "stim_logs": {
            "channel 1 A": (f"{DATA_DIR}/nrk_acid_13APR26/run_A_B/monitoring.log", 1),
            "channel 2 B": (f"{DATA_DIR}/nrk_acid_13APR26/run_A_B/monitoring.log", 2),
            "channel 1 C": (f"{DATA_DIR}/nrk_acid_13APR26/run_C_D/monitoring.log", 1),
            "channel 2 D": (f"{DATA_DIR}/nrk_acid_13APR26/run_C_D/monitoring.log", 2),
        },
    },
}


def cell_line_label(exp_name):
    """Cell-line display name for ``exp_name`` (e.g. "C2C12", "PC-3").

    Reads the ``cell_line`` field from the experiment config; falls back to the
    raw experiment name when none is set.
    """
    return EXPERIMENTS.get(exp_name, {}).get("cell_line", exp_name)
