"""
Grouped-data mini-batch clustering visualization.
==================================================

Plots a mini-batch clustering instance (built by data.make_instance). This module
ONLY visualizes data; it does not generate or solve anything.

  - visualize(instance)              -> plot/instance.png
  - visualize_batches_gif(instance)  -> plot/instance_batches.gif
  - visualize_solution_gif(instance, solution) -> plot/{method}_solution.gif + .png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from data import GroupedClusteringInstance
from parallel_online_minibatch_dp_means import Solution

PLOT_DIR = Path("plot")
FIGURE_SIZE = (5.2, 5.0)
FIGURE_DPI = 130
POINT_COLOR = "#4477AA"
# Minimal padding around the data extent (fraction of span).
AXIS_DATA_MARGIN = 0.02
# Outer figure padding when saving stills (inches).
SAVE_PAD_INCHES = 0.0


def plot_path(filename: str) -> Path:
    """Return ``plot/{filename}``, creating ``plot/`` if needed."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    return PLOT_DIR / filename


def _safe_plot_stem(name: str) -> str:
    """Filesystem-safe stem from a display name (spaces → underscores)."""
    return "_".join(name.split())


def _marker_size(number_of_points: int) -> float:
    return 1.0 if number_of_points > 5_000 else 55.0


def _savefig_kwargs(figure: plt.Figure, *, tight: bool = True) -> dict:
    """Save options; ``tight`` crops unused border (prefer for PNG, not GIF frames)."""
    kw: dict = {"facecolor": figure.get_facecolor()}
    if tight:
        kw["bbox_inches"] = "tight"
        kw["pad_inches"] = SAVE_PAD_INCHES
    return kw


def _layout_plot(figure: plt.Figure, *, n_legend_cols: int = 0, title_lines: int = 2) -> None:
    """Pack axes + optional outside legend with minimal unused figure chrome."""
    left = 0.10
    bottom = 0.09
    top = max(0.84, 0.97 - 0.05 * title_lines)
    right = 0.99 if n_legend_cols <= 0 else max(0.62, 0.99 - 0.12 * n_legend_cols)
    figure.subplots_adjust(left=left, right=right, top=top, bottom=bottom)


def _gif_progress_callback(label: str, total_frames: int):
    """Return a matplotlib ``Animation.save`` progress callback with stdout updates."""
    # Print every frame for short GIFs; otherwise about 20 updates.
    step = 1 if total_frames <= 40 else max(1, total_frames // 20)
    last_printed = -1

    def callback(current_frame: int, total: int | None) -> None:
        nonlocal last_printed
        n = int(total) if total is not None else total_frames
        # matplotlib reports 0-based frame index after each frame is written
        done = current_frame + 1
        if done != n and done - last_printed < step:
            return
        last_printed = done
        pct = 100.0 * done / max(n, 1)
        print(f"  [{label}] frame {done}/{n} ({pct:5.1f}%)", flush=True)

    return callback


def _gif_frame_indices(number_of_batches: int, max_frames: int) -> list[int]:
    """Evenly spaced batch indices to animate (always includes first and last)."""
    if number_of_batches <= max_frames:
        return list(range(number_of_batches))
    # Inclusive endpoints via linspace, unique int indices.
    indices = np.unique(np.linspace(0, number_of_batches - 1, num=max_frames, dtype=int))
    return indices.tolist()


def compute_feature_axis_limits(instance: GroupedClusteringInstance, margin: float = AXIS_DATA_MARGIN) -> tuple[tuple[float, float], tuple[float, float]]:
    """Fixed square x/y limits from the full dataset (shared by PNG and GIF frames)."""
    points = np.array(list(instance.features.values()))
    lowest, highest = points.min(axis=0), points.max(axis=0)
    span = np.maximum(highest - lowest, 1e-6)
    padding = margin * span
    x0, x1 = float(lowest[0] - padding[0]), float(highest[0] + padding[0])
    y0, y1 = float(lowest[1] - padding[1]), float(highest[1] + padding[1])
    # Square limits avoid equal-aspect letterboxing inside the axes.
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half = 0.5 * max(x1 - x0, y1 - y0)
    return (cx - half, cx + half), (cy - half, cy + half)


def _style_axes(axes: plt.Axes, horizontal_limits: tuple[float, float], vertical_limits: tuple[float, float]) -> None:
    axes.set_xlim(horizontal_limits)
    axes.set_ylim(vertical_limits)
    axes.set_aspect("equal")
    axes.grid(alpha=0.3)
    axes.set_xlabel("feature dimension 1")
    axes.set_ylabel("feature dimension 2")
    axes.tick_params(labelsize=8, pad=1)
    axes.xaxis.labelpad = 2
    axes.yaxis.labelpad = 2


def _solution_scatter_arrays(instance: GroupedClusteringInstance, step_labels: dict[int, int], colors: dict[int, tuple[float, float, float, float]], through_batch: int) -> tuple[np.ndarray, np.ndarray]:
    keys: list[int] = []
    for batch_index in range(through_batch + 1):
        keys.extend(instance.batches[batch_index])
    points = np.array([instance.features[key] for key in keys], dtype=float)
    facecolors = np.array([colors[step_labels[key]] for key in keys], dtype=float)
    return points, facecolors


def _draw_gaussian_contours(axes: plt.Axes, instance: GroupedClusteringInstance) -> None:
    """Draw 1/2/3 sigma disks for each ``make_blobs`` component center (gray)."""
    for mean in instance.component_centers:
        for sigma_multiplier, alpha in [(1, 0.15), (2, 0.08), (3, 0.04)]:
            radius = sigma_multiplier * instance.cluster_std
            axes.add_patch(Circle((mean[0], mean[1]), radius, fill=True, facecolor="0.4", edgecolor="0.3", alpha=alpha, linewidth=0.3, zorder=0))


def visualize(instance: GroupedClusteringInstance, path: str | Path | None = None) -> None:
    """Plot the instance: observations in R^2."""
    output = Path(path) if path is not None else plot_path("instance.png")
    figure, axes = plt.subplots(figsize=FIGURE_SIZE)
    horizontal_limits, vertical_limits = compute_feature_axis_limits(instance)
    marker_size = _marker_size(len(instance.features))

    _draw_gaussian_contours(axes, instance)

    points = np.array(list(instance.features.values()))
    axes.scatter(points[:, 0], points[:, 1], marker="o", s=marker_size, color=POINT_COLOR, edgecolor="none", alpha=0.85)

    axes.set_title(f"make_blobs Gaussian mixture (train split)\nobservations={len(instance.features)}, components={len(instance.component_centers)}, batches={len(instance.batches)} (batch size={instance.batch_size})", fontsize=10)
    _layout_plot(figure, n_legend_cols=0, title_lines=2)
    _style_axes(axes, horizontal_limits, vertical_limits)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=FIGURE_DPI, **_savefig_kwargs(figure))
    print(f"Saved figure -> {output}", flush=True)


def visualize_batches_gif(instance: GroupedClusteringInstance, path: str | Path | None = None, frames_per_second: float = 0.6, *, max_frames: int = 80) -> None:
    """Animate the batched reveal; newest batch highlighted.

    For large batch counts, frames are subsampled up to ``max_frames`` so the
    GIF stays practical; progress is printed during save.
    """
    output = Path(path) if path is not None else plot_path("instance_batches.gif")
    number_of_batches = len(instance.batches)
    marker_size = _marker_size(len(instance.features))
    frame_indices = _gif_frame_indices(number_of_batches, max_frames)
    number_of_frames = len(frame_indices)

    # Precompute cumulative point arrays once (avoids per-frame dict lookups).
    batch_points = [np.array([instance.features[key] for key in batch], dtype=float) for batch in instance.batches]

    figure, axes = plt.subplots(figsize=FIGURE_SIZE)
    horizontal_limits, vertical_limits = compute_feature_axis_limits(instance)
    _layout_plot(figure, n_legend_cols=0, title_lines=2)

    def draw(frame: int) -> None:
        step = frame_indices[frame]
        axes.clear()
        _style_axes(axes, horizontal_limits, vertical_limits)

        _draw_gaussian_contours(axes, instance)

        if step > 0:
            older = np.concatenate(batch_points[:step], axis=0)
            axes.scatter(older[:, 0], older[:, 1], marker="o", s=marker_size, color=POINT_COLOR, edgecolor="none", alpha=0.55, zorder=2)
        newest = batch_points[step]
        axes.scatter(newest[:, 0], newest[:, 1], marker="o", s=marker_size, color=POINT_COLOR, edgecolor="none", alpha=1.0, zorder=3)
        points_seen = sum(len(batch_points[i]) for i in range(step + 1))

        axes.set_title(f"Mini-batch reveal (cumulative)\nstep = {step + 1}/{number_of_batches}   |  newest batch (size {len(instance.batches[step])})  |  points so far: {points_seen}", fontsize=10)

    animation = FuncAnimation(figure, draw, frames=number_of_frames, interval=1000.0 / max(frames_per_second, 1e-6))
    output.parent.mkdir(parents=True, exist_ok=True)
    if number_of_frames < number_of_batches:
        print(f"Saving animation -> {output}  ({number_of_frames} of {number_of_batches} batches @ {frames_per_second} fps)", flush=True)
    else:
        print(f"Saving animation -> {output}  ({number_of_frames} frames @ {frames_per_second} fps)", flush=True)
    animation.save(output, writer=PillowWriter(fps=frames_per_second), dpi=FIGURE_DPI, savefig_kwargs=_savefig_kwargs(figure, tight=False), progress_callback=_gif_progress_callback(output.name, number_of_frames))
    plt.close(figure)
    print(f"Saved animation -> {output}  ({number_of_frames} frames @ {frames_per_second} fps)", flush=True)


# Full-spectrum continuous map (red → orange → yellow → green → cyan → blue → violet).
CLUSTER_CMAP = plt.colormaps["turbo"]


def cluster_color_map(cluster_ids: list[int]) -> dict[int, tuple[float, float, float, float]]:
    """Split the colormap into one equal bin per cluster and sample each bin center."""
    ordered = sorted(set(cluster_ids))
    count = len(ordered)
    if count == 0:
        return {}
    bin_centers = (np.arange(count, dtype=float) + 0.5) / count
    rgba = CLUSTER_CMAP(bin_centers)
    return {cluster_id: tuple(rgba[index]) for index, cluster_id in enumerate(ordered)}


def make_cluster_legend_handles(colors: dict[int, tuple[float, float, float, float]]):
    return [plt.Line2D([0], [0], linestyle="", marker="o", color=colors[cluster_id], markeredgecolor="none", label=f"cluster {cluster_id}") for cluster_id in sorted(colors)]


# Max legend entries per column; further clusters continue in the next column (e.g. from cluster 30).
LEGEND_ROWS_PER_COLUMN = 30


def _solution_figsize(n_clusters: int) -> tuple[float, float, int]:
    """Compact square plot area plus only as much width as the legend needs."""
    n_legend_cols = max(1, (n_clusters + LEGEND_ROWS_PER_COLUMN - 1) // LEGEND_ROWS_PER_COLUMN) if n_clusters else 0
    legend_rows = min(n_clusters, LEGEND_ROWS_PER_COLUMN) if n_clusters else 0
    plot = 4.8
    # Short legends need little extra width; tall multi-col legends need more.
    legend_w = 0.95 * n_legend_cols if n_clusters <= LEGEND_ROWS_PER_COLUMN else 1.15 * n_legend_cols
    fig_w = plot + (legend_w if n_legend_cols else 0.1)
    fig_h = max(plot + 0.45, 0.16 * legend_rows + 1.0) if legend_rows else plot + 0.45
    return fig_w, fig_h, n_legend_cols


def _place_cluster_legend(axes: plt.Axes, colors: dict[int, tuple[float, float, float, float]], cluster_ids: list[int]) -> None:
    """Legend outside the axes; wrap to a new column every ``LEGEND_ROWS_PER_COLUMN`` entries."""
    handles = make_cluster_legend_handles({cluster_id: colors[cluster_id] for cluster_id in cluster_ids})
    if not handles:
        return
    n_cols = max(1, (len(handles) + LEGEND_ROWS_PER_COLUMN - 1) // LEGEND_ROWS_PER_COLUMN)
    legend_kwargs = {"loc": "upper left", "bbox_to_anchor": (1.01, 1.0), "borderaxespad": 0.0, "fontsize": 7, "frameon": False, "title": "clusters", "title_fontsize": 8, "labelspacing": 0.2, "handletextpad": 0.3, "borderpad": 0.2}
    if n_cols == 1:
        axes.legend(handles=handles, **legend_kwargs)
        return

    # Pad so matplotlib's column-major layout keeps 30 rows in the first column.
    n_rows = LEGEND_ROWS_PER_COLUMN
    blank = plt.Line2D([], [], linestyle="none", marker="none", label=" ")
    padded = list(handles) + [blank] * (n_rows * n_cols - len(handles))
    axes.legend(handles=padded, ncol=n_cols, columnspacing=1.2, **legend_kwargs)


def visualize_solution_gif(instance: GroupedClusteringInstance, solution: Solution, *, method: str = "parallel_online_minibatch_dp_means", path: str | Path | None = None, png_path: str | Path | None = None, frames_per_second: float = 0.4, save_gif: bool = True, max_frames: int = 80) -> None:
    """Animate clustering solution; also save the terminal frame as a PNG."""
    gif_path = Path(path) if path is not None else plot_path(f"{_safe_plot_stem(method)}_solution.gif")
    still_path = Path(png_path) if png_path is not None else plot_path(f"{_safe_plot_stem(method)}_solution.png")
    number_of_batches = len(instance.batches)
    marker_size = _marker_size(len(instance.features))
    frame_indices = _gif_frame_indices(number_of_batches, max_frames)
    number_of_frames = len(frame_indices)

    all_cluster_ids = sorted({cluster_id for step in solution.steps for cluster_id in step.labels.values()})
    fig_w, fig_h, n_legend_cols = _solution_figsize(len(all_cluster_ids))
    figure, axes = plt.subplots(figsize=(fig_w, fig_h))
    horizontal_limits, vertical_limits = compute_feature_axis_limits(instance)
    _layout_plot(figure, n_legend_cols=n_legend_cols, title_lines=2)
    colors = cluster_color_map(all_cluster_ids)

    def draw(frame: int) -> None:
        step = frame_indices[frame]
        axes.clear()
        _style_axes(axes, horizontal_limits, vertical_limits)

        step_labels = solution.steps[step].labels
        cluster_ids = sorted(set(step_labels.values()))
        _draw_gaussian_contours(axes, instance)

        points, facecolors = _solution_scatter_arrays(instance, step_labels, colors, step)
        axes.scatter(points[:, 0], points[:, 1], s=marker_size, c=facecolors, marker="o", edgecolors="none")
        # Full final cluster set keeps legend height fixed across GIF frames.
        _place_cluster_legend(axes, colors, all_cluster_ids)

        points_seen = sum(len(instance.batches[batch_index]) for batch_index in range(step + 1))

        axes.set_title(f"Clustering ({method}, cumulative)\nstep = {step + 1}/{number_of_batches}   |  newest batch (size {len(instance.batches[step])})  |  points so far: {points_seen}  |  centroids: {len(cluster_ids)}", fontsize=10)

    still_path.parent.mkdir(parents=True, exist_ok=True)
    if save_gif:
        animation = FuncAnimation(figure, draw, frames=number_of_frames, interval=1000.0 / max(frames_per_second, 1e-6))
        if number_of_frames < number_of_batches:
            print(f"Saving animation -> {gif_path}  ({number_of_frames} of {number_of_batches} batches @ {frames_per_second} fps)", flush=True)
        else:
            print(f"Saving animation -> {gif_path}  ({number_of_frames} frames @ {frames_per_second} fps)", flush=True)
        animation.save(gif_path, writer=PillowWriter(fps=frames_per_second), dpi=FIGURE_DPI, savefig_kwargs=_savefig_kwargs(figure, tight=False), progress_callback=_gif_progress_callback(gif_path.name, number_of_frames))
        print(f"Saved animation -> {gif_path}  ({number_of_frames} frames @ {frames_per_second} fps)", flush=True)
    draw(number_of_frames - 1)
    figure.savefig(still_path, dpi=FIGURE_DPI, **_savefig_kwargs(figure, tight=True))
    plt.close(figure)
    print(f"Saved figure -> {still_path}", flush=True)
