#!/usr/bin/env python3
"""Plot median GPU bandwidth for full-buffer pointer-chase reads and writes."""

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd


ARTIFACTS = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ARTIFACTS / "data" / "microbenchs-data"
    / "single-device-gpu-pointer-chase_128MiB-32GiB"
    / "single_device" / "spark_cuda_memory_bench.csv"
)
DEFAULT_OUTPUT = ARTIFACTS / "figures" / "gpu_full_buffer_pointer_chase_128MiB-32GiB.pdf"
ALLOCATORS = (
    ("malloc", "malloc", "#4C78A8", "o"),
    ("cudaMalloc", "cudaMalloc", "#F58518", "s"),
    ("cudaHostAlloc", "cudaHostAlloc (default)", "#54A24B", "^"),
    ("cudaMallocManaged", "cudaMallocManaged", "#E45756", "D"),
    ("mallocPlusCudaHostRegistered", "malloc+cudaHostRegister", "#B279A2", "v"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Merged raw benchmark CSV.")
    parser.add_argument("--output", type=Path, help="Destination PDF.")
    parser.add_argument(
        "--bandwidth-scale",
        choices=("linear", "log"),
        default="linear",
        help="Bandwidth axis scale (default: linear). Log figures get a _log filename suffix.",
    )
    parser.add_argument(
        "--mode-vertical",
        action="store_true",
        help="Stack the panels for a single column, with random read on top.",
    )
    args = parser.parse_args()

    source = args.input.resolve()
    output = args.output
    if output is None:
        output = DEFAULT_OUTPUT
        if args.mode_vertical:
            output = output.with_stem(f"{output.stem}_vertical")
        if args.bandwidth_scale == "log":
            output = output.with_stem(f"{output.stem}_log")
    source_description = source.relative_to(ARTIFACTS) if source.is_relative_to(ARTIFACTS) else source

    sizes = [2**power for power in range(27, 36)]
    titles = {"random_read": "(a) Random read", "random_write": "(b) Random write"}
    raw = pd.read_csv(source)
    measured = raw.loc[
        raw["experiment_mode"].eq("single_device")
        & raw["access_device"].eq("GPU")
        & raw["random_kernel"].eq("pointer_chase")
        & raw["access_pattern"].isin(titles)
        & raw["pointer_chase_chains"].eq(98304)
        & raw["touch_mode"].eq("warm")
        & raw["managed_policy"].eq("no_prefetch")
        & raw["access_repeats"].eq(1)
        & raw["random_seed"].eq(12345)
        & raw["size_bytes"].isin(sizes)
        & ~raw["warmup"]
        & raw["status"].eq("ok")
    ]
    bandwidth = measured.groupby(["access_pattern", "allocator", "size_bytes"])["bandwidth_gb_s"]
    expected = pd.MultiIndex.from_product(
        [titles, [key for key, *_ in ALLOCATORS], sizes],
        names=["access_pattern", "allocator", "size_bytes"],
    )
    if len(measured) != 5 * len(expected) or not bandwidth.count().reindex(expected).eq(5).all():
        raise ValueError("Expected five successful measurements per operation, allocator, and buffer size.")
    medians = bandwidth.median()
    if args.bandwidth_scale == "log" and not medians.gt(0).all():
        raise ValueError("Logarithmic bandwidth requires strictly positive medians.")

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pointer-chase-matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox

    vertical = args.mode_vertical
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 8.5 if vertical else 10,
        "axes.titlesize": 10 if vertical else 12,
        "axes.labelsize": 9 if vertical else 10.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })

    if vertical:
        fig, axes = plt.subplots(2, 1, figsize=(3.33, 4.0), sharey=True)
        fig.subplots_adjust(left=0.15, right=0.979, bottom=0.14, top=0.84, hspace=0.22)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.95), sharey=True)
        fig.subplots_adjust(left=0.075, right=0.992, bottom=0.245, top=0.76, wspace=0.043)
    sizes_gib = [size / 2**30 for size in sizes]
    tick_labels = ["128", "256", "512", "1", "2", "4", "8", "16", "32"]

    for panel, (ax, (operation, title)) in enumerate(zip(axes, titles.items())):
        for key, label, color, marker in ALLOCATORS:
            values = medians.loc[(operation, key)].reindex(sizes)
            ax.plot(sizes_gib, values, label=label, color=color, marker=marker,
                    markersize=3.8 if vertical else 4.6, linewidth=1.5)
        ax.set_title(title, pad=5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes_gib, tick_labels)
        ax.set_xlim(sizes_gib[0] / 1.12, sizes_gib[-1] * 1.12)
        ax.set_yscale(args.bandwidth_scale)
        if args.bandwidth_scale == "log":
            ax.set_ylim(0.02, 20)
        else:
            ax.set_yticks([0, 5, 10, 15])
            ax.set_ylim(0, 18)
        show_x = not vertical or operation == "random_write"
        show_y = vertical or panel == 0
        ax.tick_params(axis="x", labelbottom=show_x, bottom=True, pad=2, length=3)
        ax.tick_params(axis="y", labelleft=show_y, left=show_y, pad=2, length=3)
        if show_y:
            ax.set_ylabel("Effective bandwidth (GB/s)", labelpad=3)
        ax.grid(True, alpha=0.25, linewidth=0.7)
        ax.set_axisbelow(True)

        if not show_x:
            continue
        for unit, start, stop in [("MiB", 0, 2), ("GiB", 3, 8)]:
            left = sizes_gib[start] / 1.09
            right = sizes_gib[stop] * 1.09
            transform = ax.get_xaxis_transform()
            ax.plot([left, right], [-0.145, -0.145], transform=transform, color="black",
                    linewidth=0.65, clip_on=False)
            ax.text((left * right)**0.5, -0.165, unit, transform=transform,
                    ha="center", va="top", fontsize=8 if vertical else 9)

    if vertical:
        axes[-1].set_xlabel("Buffer size")
        axes[-1].xaxis.set_label_coords(0.5, -0.285)
        legend_rows = [([0, 1, 3], 0.99), ([2, 4], 0.94)]
    else:
        fig.supxlabel("Buffer size", x=(0.075 + 0.992) / 2, y=0.055, fontsize=10.5)
        legend_rows = [([0, 1, 2], 0.99), ([3, 4], 0.92)]

    handles, labels = axes[0].get_legend_handles_labels()
    legends = [
        fig.legend(
            [handles[index] for index in indices], [labels[index] for index in indices],
            loc="upper center", bbox_to_anchor=(0.54 if vertical else 0.53, y),
            ncol=len(indices), frameon=False, fontsize=8.3 if vertical else 10.5,
            columnspacing=0.85 if vertical else 1.45, handlelength=1.5 if vertical else 1.8,
            borderaxespad=0, borderpad=0.1,
        )
        for indices, y in legend_rows
    ]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert legends[0].get_window_extent(renderer).y0 > legends[1].get_window_extent(renderer).y1
    assert legends[1].get_window_extent(renderer).y0 > max(
        ax.title.get_window_extent(renderer).y1 for ax in axes
    )
    assert sum(len(legend.get_texts()) for legend in legends) == 5
    if vertical:
        plot_left = min(ax.yaxis.label.get_window_extent(renderer).x0 for ax in axes)
        plot_right = max(ax.bbox.x1 for ax in axes)
        to_figure = fig.transFigure.inverted()
        padding = 2.5 * fig.dpi / 72
        legend_bounds = Bbox.union([legend.get_window_extent(renderer) for legend in legends]).padded(padding)
        legend_center = to_figure.transform((plot_right - legend_bounds.width / 2, 0))[0]
        for legend, (_, anchor_y) in zip(legends, legend_rows):
            legend.set_bbox_to_anchor((legend_center, anchor_y), transform=fig.transFigure)

        legend_bounds = Bbox.union([legend.get_window_extent(renderer) for legend in legends]).padded(padding)
        assert plot_left <= legend_bounds.x0 and abs(legend_bounds.x1 - plot_right) < 1e-6
        x, y, width, height = legend_bounds.transformed(to_figure).bounds
        fig.add_artist(Rectangle(
            (x, y), width, height, transform=fig.transFigure, clip_on=False,
            facecolor="white", edgecolor="0.4", linewidth=0.65, zorder=4,
        ))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.018, metadata={
        "Title": "Full-buffer GPU pointer-chase bandwidth",
        "Subject": (
            "Median effective GPU payload bandwidth over five measured repetitions per point. "
            "Global pointer chase with 98,304 chains, warm initialization, and no prefetch. "
            f"Bandwidth axis: {args.bandwidth_scale}. "
            f"Source: {source_description}"
        ),
    })
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
