"""Optional per-case summary figure: an ESA-quicklook-style curtain of the
analysis window, the candidate layers detected on the profile selected by
consensus, and the Monte Carlo uncertainty behind the retrieved PBLH.

Adapted from the project's internal research notebooks/scripts
(``AEBD_quicklook.ipynb``, ``AEBD_profile_cases.ipynb``,
``pblh_montecarlos_cpd.py``'s ``plot_montecarlo_case_summary``), with every
overlay that depends on another product or on ground truth (A-ALD/A-CLA PBLH,
a ceilometer/STRATfinder profile or reference) dropped: this tool only ever
has its own HVG retrieval to show, never a second product to compare against
(see CLAUDE.md). The height axis is kept in the library's own above-ground-
level convention throughout (the original quicklook notebook used height
above sea level, since it also overlaid two other products in their native
asl frame).

Not imported by anything unless ``config.output.save_summary_figures`` is
enabled, so matplotlib stays an optional dependency of the package as a
whole (see pyproject.toml's "visualization" extra).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this module only ever saves PNGs, never shows a window

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cbook import boxplot_stats
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from scipy.stats import gaussian_kde

from .detection import ConsensusCandidate
from .io_earthcare import AEBDData
from .montecarlo import MonteCarloResult
from .preprocessing import OverpassWindow

_PALETTE = {
    "profile": "#6C3483",     # purple -- backscatter profile
    "candidate": "#95A5A6",   # soft gray -- detected-but-unselected candidate layers
    "selected": "#CA6F1E",    # amber -- the consensus-selected / Monte Carlo PBLH
    "hist_fill": "#5DADE2",   # sky blue -- MC histogram bars
    "hist_edge": "#21618C",
    "kde": "#C0392B",         # brick red -- KDE density overlay
    "ci_band": "#FCF3CF",     # pale gold -- uncertainty band
    "overpass_line": "#D82ECA",
}

# Matches the "mie_att_backscatter" variable spec in the research quicklook notebook: the
# variable this package itself reads (mie_total_attenuated_backscatter_355nm, io_earthcare.py).
_QUICKLOOK_VMIN = 1e-7
_QUICKLOOK_VMAX = 5e-6
_QUICKLOOK_N_HEIGHT_POINTS = 300
_TIME_LABEL_FONTSIZE = 9


def _style_axis(ax) -> None:
    """Shared light axis dressing (grid, spines, ticks) for every panel."""
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.25, linewidth=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", length=4, width=0.8)


def calipso_backscatter_cmap() -> LinearSegmentedColormap:
    """The deep-blue to cyan to yellow to red to white attenuated-backscatter
    palette used in ESA's own AEBD quicklooks."""
    colors = np.array([
        (35, 61, 153), (62, 119, 185), (67, 161, 217), (65, 200, 240),
        (108, 202, 220), (109, 199, 182), (110, 195, 146), (12, 128, 128),
        (25, 170, 86), (242, 234, 26), (241, 235, 26), (250, 212, 4),
        (250, 168, 25), (244, 127, 31), (240, 85, 36), (235, 32, 35),
        (237, 47, 90), (238, 84, 126), (241, 127, 169), (71, 71, 71),
        (100, 102, 101), (130, 132, 131), (154, 154, 154), (180, 180, 180),
        (199, 199, 199), (224, 225, 227), (236, 236, 238), (242, 242, 244),
        (244, 245, 247), (245, 246, 248), (250, 252, 251),
    ]) / 255.0

    weights = np.concatenate([
        np.full(5, 2.0),   # blues
        np.full(4, 0.4),   # greens
        np.full(5, 1.8),   # yellow-orange
        np.full(5, 0.5),   # red-pink
        np.full(12, 1.0),  # greys-white
    ])
    pos = np.concatenate([[0.0], np.cumsum(weights)[:-1]])
    pos = pos / pos[-1]

    cmap = LinearSegmentedColormap.from_list("calipso-backscatter", list(zip(pos, colors)), N=255)
    cmap.set_under(np.array((0, 42, 127)) / 255.0)
    cmap.set_over(np.array((255, 255, 255)) / 255.0)
    cmap.set_bad("white")
    return cmap


def _shift_profile_to_touch_zero(values: np.ndarray) -> np.ndarray:
    """Baseline-correct a profile so its curve touches x=0: if it already
    crosses/touches zero, left unchanged; otherwise shifted by the value of
    its own point closest to zero, so that point lands on the axis."""
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return values
    if np.nanmin(valid) <= 0.0 <= np.nanmax(valid):
        return values
    offset = valid[np.argmin(np.abs(valid))]
    return values - offset


def _profile_value_at_height(height: np.ndarray, values: np.ndarray, target_height: float) -> float:
    """Interpolate a profile's value at ``target_height``, to place a marker
    directly on the curve instead of drawing a full-width horizontal line."""
    order = np.argsort(height)
    return float(np.interp(target_height, height[order], values[order]))


def _interpolate_to_height_grid(height_agl_m: np.ndarray, field: np.ndarray, height_grid: np.ndarray) -> np.ndarray:
    """Per-profile ``(height_agl_m, field)`` pairs (each column may sit on a
    slightly different height grid, since surface elevation varies slightly
    along the track) onto one common height grid, column by column, so the
    whole window can be drawn with a single ``pcolormesh`` call."""
    n_profiles = field.shape[1]
    out = np.full((height_grid.size, n_profiles), np.nan)
    for j in range(n_profiles):
        h = height_agl_m[:, j]
        v = field[:, j]
        valid = np.isfinite(h) & np.isfinite(v)
        if valid.sum() < 2:
            continue
        order = np.argsort(h[valid])
        out[:, j] = np.interp(height_grid, h[valid][order], v[valid][order], left=np.nan, right=np.nan)
    return out


def _add_dual_time_axis(ax, time_values: np.ndarray, lons: np.ndarray, center_time, n_side: int = 3) -> list:
    """Primary UTC ticks plus a Local Solar Time row and the date underneath,
    fixed/symmetric around ``center_time`` (the reference point's overpass).
    Returns the exact datetimes the ticks were drawn at, for
    :func:`_add_lat_lon_top_axis`."""
    UTC_ROW_Y = -0.07
    LST_ROW_Y = -0.14
    DATE_ROW_Y = -0.22

    xmin, xmax = mdates.date2num(time_values[0]), mdates.date2num(time_values[-1])
    ax.set_xlim(xmin, xmax)
    center_num = np.clip(mdates.date2num(center_time), xmin, xmax)

    left = np.linspace(xmin, center_num, n_side + 1)[:-1]
    right = np.linspace(center_num, xmax, n_side + 1)[1:]
    fixed_ticks = np.unique(np.concatenate([left, [center_num], right]))

    ax.xaxis.set_major_locator(mticker.FixedLocator(fixed_ticks))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.tick_params(axis="x", labelsize=_TIME_LABEL_FONTSIZE)

    ax.figure.canvas.draw()  # populate tick positions before reading them back
    tick_nums = [t for t in ax.get_xticks() if xmin <= t <= xmax]
    tick_dates = [mdates.num2date(t).replace(tzinfo=None) for t in tick_nums]

    t_num = mdates.date2num(time_values)
    lon_arr = np.asarray(lons, dtype=float)

    for t in tick_dates:
        lon_here = float(np.interp(mdates.date2num(t), t_num, lon_arr))
        lst = t + pd.Timedelta(hours=lon_here / 15.0)
        ax.annotate(lst.strftime("%H:%M:%S"), xy=(t, LST_ROW_Y), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=_TIME_LABEL_FONTSIZE, annotation_clip=False)

    first_time = pd.Timestamp(time_values[0])
    ax.annotate(f"{first_time.day} {first_time.strftime('%b %Y')}", xy=(0.5, DATE_ROW_Y),
                xycoords="axes fraction", ha="center", va="top", fontsize=_TIME_LABEL_FONTSIZE)

    last_tick = tick_dates[-1]
    ax.annotate("(UTC)", xy=(last_tick, UTC_ROW_Y), xycoords=("data", "axes fraction"),
                xytext=(24, 0), textcoords="offset points", ha="left", va="center",
                fontsize=_TIME_LABEL_FONTSIZE, annotation_clip=False)
    ax.annotate("(LST)", xy=(last_tick, LST_ROW_Y), xycoords=("data", "axes fraction"),
                xytext=(24, 0), textcoords="offset points", ha="left", va="top",
                fontsize=_TIME_LABEL_FONTSIZE, annotation_clip=False)
    return tick_dates


def _add_lat_lon_top_axis(ax, time_values: np.ndarray, lats: np.ndarray, lons: np.ndarray, tick_times: list) -> None:
    """Two stacked rows (lat, then lon) right above the axes, placed at the
    same horizontal positions as the bottom UTC/LST ticks (``tick_times``)."""
    t_num_all = mdates.date2num(np.asarray(time_values))
    xmin, xmax = ax.get_xlim()
    span = xmax - xmin if xmax != xmin else 1.0

    tick_nums = mdates.date2num(list(tick_times))
    tick_nums = tick_nums[(tick_nums >= xmin) & (tick_nums <= xmax)]
    if len(tick_nums) < 2:
        return
    frac_positions = np.clip((tick_nums - xmin) / span, 0.0, 1.0)
    lat_vals = np.interp(tick_nums, t_num_all, np.asarray(lats, dtype=float))
    lon_vals = np.interp(tick_nums, t_num_all, np.asarray(lons, dtype=float))

    labels = []
    for lat, lon in zip(lat_vals, lon_vals):
        lat_hem = "N" if lat >= 0 else "S"
        lon_hem = "E" if lon >= 0 else "W"
        labels.append(f"{abs(lat):.2f}°{lat_hem}\n{abs(lon):.2f}°{lon_hem}")

    ax_top = ax.twiny()
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_xticks(frac_positions)
    ax_top.set_xticklabels(labels, fontsize=_TIME_LABEL_FONTSIZE)
    ax_top.tick_params(axis="x")


@dataclass
class _QuicklookWindow:
    """A wider, display-only slice of the full A-EBD file, centered on the
    reference point's closest profile -- independent of the (much narrower,
    profile-count-bounded) analysis window the retrieval itself runs on, so
    the quicklook keeps some context around it. Unlike the retrieval window,
    no quality control is applied: this is the file's own raw backscatter,
    exactly as the research quicklook notebook plots it."""

    height_agl_m: np.ndarray  # (n_levels, n_profiles)
    backscatter: np.ndarray   # (n_levels, n_profiles)
    latitude: np.ndarray
    longitude: np.ndarray
    time: np.ndarray
    center_index: int


def _build_quicklook_window(aebd: AEBDData, center_global_index: int, half_width_seconds: float) -> _QuicklookWindow:
    """Slice ``aebd`` (the full, already-in-memory A-EBD file) to +/-
    ``half_width_seconds`` around its ``center_global_index`` profile, by
    time rather than by profile count, so the quicklook shows more along-
    track context than the narrower analysis window."""
    center_time = pd.Timestamp(aebd.time[center_global_index])
    deltas = np.abs((pd.DatetimeIndex(aebd.time) - center_time).total_seconds())
    in_window = np.where(deltas <= half_width_seconds)[0]
    i0, i1 = int(in_window.min()), int(in_window.max()) + 1

    height_agl = aebd.height_asl_m[i0:i1, :] - aebd.elevation_m[i0:i1, np.newaxis]
    backscatter = aebd.backscatter[i0:i1, :].astype(float)

    return _QuicklookWindow(
        height_agl_m=height_agl.T,
        backscatter=backscatter.T,
        latitude=aebd.latitude[i0:i1],
        longitude=aebd.longitude[i0:i1],
        time=aebd.time[i0:i1],
        center_index=center_global_index - i0,
    )


def _plot_quicklook_panel(
    ax, window: _QuicklookWindow, case_id: str, orbit_frame: str | None, max_height_m: float
) -> None:
    """ESA-quicklook-style curtain around the reference point: log color
    scale, dual lat/lon top axis, dual UTC/LST bottom axis, and a dashed line
    at the reference point's closest profile (in place of ESA-quicklook's
    "overpass" line, which marks the same thing). ``max_height_m`` is a fixed
    display bound (6 km by default), not derived from the data, matching the
    research quicklook notebook's own fixed ``YLIM_M``."""
    height_grid = np.linspace(0.0, max_height_m, _QUICKLOOK_N_HEIGHT_POINTS)
    field = _interpolate_to_height_grid(window.height_agl_m, window.backscatter, height_grid)

    cmap = calipso_backscatter_cmap()
    cmap.set_under("white")
    norm = mcolors.LogNorm(vmin=_QUICKLOOK_VMIN, vmax=_QUICKLOOK_VMAX)

    mesh = ax.pcolormesh(window.time, height_grid, field, cmap=cmap, norm=norm, shading="nearest", zorder=10)
    cbar = ax.figure.colorbar(mesh, ax=ax, pad=0.01)
    cbar.set_label(r"Mie Att. Bsc. @ 355nm ($m^{-1}\,sr^{-1}$)", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    t_ref = window.time[window.center_index]
    ax.axvline(t_ref, color=_PALETTE["overpass_line"], linestyle="--", linewidth=2.2,
               label=f"Reference point, {pd.Timestamp(t_ref).strftime('%H:%M:%S')}", zorder=150)

    tick_times = _add_dual_time_axis(ax, window.time, window.longitude, center_time=t_ref)
    _add_lat_lon_top_axis(ax, window.time, window.latitude, window.longitude, tick_times)

    ax.text(0.01, 0.97, f" {case_id} \n Orbit {orbit_frame or 'n/a'} ", transform=ax.transAxes,
            fontsize=12, fontweight="bold", color="white", va="top", ha="left", zorder=35,
            path_effects=[patheffects.withStroke(linewidth=1.5, foreground="black")])

    ax.set_ylabel("Height a.g.l. (m)", fontsize=11)
    ax.set_ylim(0, height_grid[-1])
    ax.tick_params(axis="y", labelsize=_TIME_LABEL_FONTSIZE)
    legend = ax.legend(loc="upper right", facecolor="white", framealpha=1, fontsize=9)
    legend.set_zorder(40)


def _plot_candidate_profile_panel(
    ax, window: OverpassWindow, smoothed: np.ndarray, representative_column: int, selected: ConsensusCandidate
) -> None:
    """The diffusion-smoothed profile at the consensus-selected column, with
    every layer the variance-gradient diagnostic detected on it marked, and
    the one picked as PBLH drawn as a reference line."""
    height = window.height_agl_m[:, representative_column]
    profile = smoothed[:, representative_column]
    valid = np.isfinite(height) & np.isfinite(profile)
    height_v = height[valid]
    profile_v = _shift_profile_to_touch_zero(profile[valid])

    ax.plot(profile_v, height_v, color=_PALETTE["profile"], linewidth=2.2, label=r"Smoothed $\beta_{att}$", zorder=50)

    for layer_height in selected.detected_heights_m:
        x = _profile_value_at_height(height_v, profile_v, layer_height)
        ax.plot(x, layer_height, marker="o", markersize=7, color=_PALETTE["candidate"],
                markeredgecolor="#34495E", markeredgewidth=0.8, linestyle="None", zorder=80)
    if selected.detected_heights_m:
        ax.plot([], [], marker="o", color=_PALETTE["candidate"], markeredgecolor="#34495E",
                 linestyle="None", label="Detected candidate layers")

    ax.axhline(selected.height_m, color=_PALETTE["selected"], linestyle="-.", linewidth=2.0,
               label=f"Selected PBLH: {selected.height_m:.0f} m", zorder=90)

    ax.set_xlabel(r"Att. Bsc. ($m^{-1}\,sr^{-1}$)", fontsize=10)
    ax.set_ylabel("Height a.g.l. (m)", fontsize=11)
    ax.set_title("Candidate layers\n(consensus-selected profile)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="best", fontsize=8)
    _style_axis(ax)


def _plot_mc_boxplot_panel(
    ax,
    height_agl_m: np.ndarray,
    clean_profile: np.ndarray,
    noisy_profiles_m: np.ndarray,
    pbl_median_m: float,
    n_height_levels: int = 12,
    x_axis_margin_factor: float = 1.5,
) -> None:
    """Monte Carlo spread as horizontal boxplots at coarse height levels, with
    the deterministic (noise-free) smoothed profile on top. Boxplots chosen
    over one line per realization (illegible "spaghetti" at n_simulations
    ~50-300) or a continuous percentile band (washes out at this sample size)."""
    valid = np.isfinite(height_agl_m) & np.isfinite(clean_profile)
    if not np.any(valid) or noisy_profiles_m.size == 0:
        ax.text(0.5, 0.5, "No Monte Carlo data", ha="center", va="center", transform=ax.transAxes, fontsize=10)
        _style_axis(ax)
        return

    height_v = height_agl_m[valid]
    zero_shift = float(clean_profile[valid][np.argmin(np.abs(clean_profile[valid]))])
    clean_v = clean_profile[valid] - zero_shift
    noisy_stack = noisy_profiles_m[:, valid] - zero_shift

    n_box_levels = min(n_height_levels, noisy_stack.shape[1])
    level_idx = np.unique(np.linspace(0, noisy_stack.shape[1] - 1, n_box_levels).astype(int))
    box_pos = height_v[level_idx]
    box_data = [noisy_stack[np.isfinite(noisy_stack[:, i]), i] for i in level_idx]
    box_width = float(np.median(np.diff(box_pos))) * 0.6 if len(box_pos) > 1 else 50.0

    whisker_max = whisker_min = 0.0
    for d in box_data:
        if d.size:
            stats = boxplot_stats(d)[0]
            whisker_max = max(whisker_max, float(stats["whishi"]))
            whisker_min = min(whisker_min, float(stats["whislo"]))

    clean_max = float(np.nanmax(clean_v)) if clean_v.size else 0.0
    candidates = [v for v in (clean_max * x_axis_margin_factor, whisker_max * 1.05) if v > 0]
    x_upper = max(candidates) if candidates else None
    x_lower = whisker_min * 1.05 if whisker_min < 0 else 0.0

    if any(d.size for d in box_data):
        ax.boxplot(
            box_data, positions=box_pos, vert=False, widths=box_width,
            patch_artist=True, showfliers=False, zorder=2, manage_ticks=False,
            boxprops=dict(facecolor=_PALETTE["candidate"], edgecolor="#5D6D7E", alpha=0.75),
            medianprops=dict(color="#5D6D7E", linewidth=1.5),
            whiskerprops=dict(color="#5D6D7E"), capprops=dict(color="#5D6D7E"),
        )
        ax.plot([], [], color=_PALETTE["candidate"], linewidth=8, alpha=0.75, label="Monte Carlo spread")

    ax.plot(clean_v, height_v, color=_PALETTE["profile"], linewidth=2.2, label=r"Smoothed $\beta_{att}$", zorder=4)
    if np.isfinite(pbl_median_m):
        ax.axhline(pbl_median_m, color=_PALETTE["selected"], linestyle="-", linewidth=2.0,
                   label="Monte Carlo PBLH", zorder=3)

    ax.set_xlabel(r"Att. Bsc. ($m^{-1}\,sr^{-1}$)", fontsize=10)
    ax.set_title("Monte Carlo spread\n(consensus-selected profile)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="best", fontsize=8)
    ax.set_xlim(x_lower, x_upper)
    _style_axis(ax)


def _plot_mc_histogram_panel(
    ax, pblh_values_m: np.ndarray, median_m: float, lower_m: float, upper_m: float, bins: int = 15
) -> None:
    """Histogram of Monte Carlo PBLH estimates, with the median and a shaded
    band spanning the requested percentile interval of the distribution."""
    values = pblh_values_m[np.isfinite(pblh_values_m)]
    if values.size == 0:
        ax.text(0.5, 0.5, "No Monte Carlo data", ha="center", va="center", transform=ax.transAxes, fontsize=10)
        _style_axis(ax)
        return

    counts, bin_edges, _ = ax.hist(
        values, bins=bins, color=_PALETTE["hist_fill"], edgecolor=_PALETTE["hist_edge"],
        linewidth=0.8, alpha=0.85, orientation="horizontal", zorder=2,
    )

    if values.size >= 3 and np.ptp(values) > 0:
        try:
            kde = gaussian_kde(values)
            y_kde = np.linspace(values.min(), values.max(), 200)
            bin_width = float(np.mean(np.diff(bin_edges)))
            ax.plot(kde(y_kde) * values.size * bin_width, y_kde, color=_PALETTE["kde"], linewidth=2.0,
                    label="Density (KDE)", zorder=4)
        except np.linalg.LinAlgError:
            pass

    if np.isfinite(median_m):
        ax.axhline(median_m, color=_PALETTE["selected"], linestyle="-", linewidth=2,
                   label=f"Median: {median_m:.0f} m", zorder=5)
    if np.isfinite(lower_m) and np.isfinite(upper_m):
        ax.axhspan(lower_m, upper_m, color=_PALETTE["ci_band"], alpha=0.8,
                   label=f"Percentile: [{lower_m:.0f}, {upper_m:.0f}] m", zorder=1)

    ax.set_xlabel("Nº simulations", fontsize=10)
    ax.set_title("PBLH distribution\n(Monte Carlo)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="best", fontsize=8)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.0f}"))
    _style_axis(ax)


def save_case_summary_figure(
    case_id: str,
    orbit_frame: str | None,
    aebd: AEBDData,
    window: OverpassWindow,
    smoothed: np.ndarray,
    representative_column: int,
    selected: ConsensusCandidate,
    monte_carlo: MonteCarloResult,
    output_dir: str | Path,
    quicklook_half_width_seconds: float = 60.0,
    quicklook_max_height_m: float = 6000.0,
    dpi: int = 200,
) -> Path:
    """Build and save the one-case summary figure: quicklook curtain on top,
    the consensus-selected profile's candidate layers, its Monte Carlo spread
    and its PBLH distribution below. Returns the saved file's path.

    The quicklook is built from ``aebd`` (the full A-EBD file, already in
    memory) rather than ``window`` (the narrower, profile-count-bounded
    analysis window), so it shows +/- ``quicklook_half_width_seconds`` of
    along-track context around the reference point instead of just the
    analysis window itself.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profile_time = window.time[representative_column]
    date_token = pd.Timestamp(profile_time).strftime("%Y%m%dT%H%M%S")
    out_path = output_dir / f"summary_figure_case_{date_token}.png"

    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=(1.15, 1.0), hspace=0.55, wspace=0.35)

    center_global_index = window.idx_start + window.center_index
    quicklook_window = _build_quicklook_window(aebd, center_global_index, quicklook_half_width_seconds)
    ax_quicklook = fig.add_subplot(gs[0, :])
    _plot_quicklook_panel(ax_quicklook, quicklook_window, case_id, orbit_frame, quicklook_max_height_m)

    ax_profile = fig.add_subplot(gs[1, 0])
    _plot_candidate_profile_panel(ax_profile, window, smoothed, representative_column, selected)

    ax_mc_profile = fig.add_subplot(gs[1, 1], sharey=ax_profile)
    _plot_mc_boxplot_panel(
        ax_mc_profile,
        window.height_agl_m[:, representative_column],
        smoothed[:, representative_column],
        monte_carlo.noisy_profiles_m,
        monte_carlo.median_m,
    )

    ax_mc_hist = fig.add_subplot(gs[1, 2], sharey=ax_mc_profile)
    _plot_mc_histogram_panel(
        ax_mc_hist, monte_carlo.pblh_values_m, monte_carlo.median_m,
        monte_carlo.lower_percentile_m, monte_carlo.upper_percentile_m,
    )

    fig.suptitle(f"{case_id} | {pd.Timestamp(profile_time).strftime('%Y-%m-%d %H:%M:%S')}",
                 fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
