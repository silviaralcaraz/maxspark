#!/usr/bin/env python3
"""Reproduce the single-GPU bandwidth and allocation-time paper figures."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path


ARTIFACTS = Path(__file__).resolve().parents[1]
SUMMARY = (
    ARTIFACTS / "data" / "microbenchs-data" / "single-device-gpu_until_32GiB"
    / "single_device" / "summary_memory_bench.csv"
)
BANDWIDTH_PDF = "gpu_single_device_bandwidth_1GiB_onward_sequential.pdf"
ALLOCATION_PDF = "gpu_allocation_deallocation_vs_size.pdf"
COMBINED_PDF = "gpu_sequential_bandwidth_and_allocation_times.pdf"
SIZES = (1, 2, 4, 8, 16, 32)
READ, WRITE = "sequential_read", "sequential_write"
NOMINAL_BW_GB_S = 273.0
ALLOCATORS = {
    "malloc": ("malloc", "#4C78A8", "o"),
    "cudaMalloc": ("cudaMalloc", "#F58518", "s"),
    "cudaHostAlloc": ("cudaHostAlloc (default)", "#54A24B", "^"),
    "cudaMallocManaged": ("cudaMallocManaged", "#E45756", "D"),
    "mallocPlusCudaHostRegistered": ("malloc+cudaHostRegister", "#B279A2", "v"),
}
ALLOCATION_DRAW_ORDER = (
    "cudaMallocManaged", "cudaMalloc", "malloc", "mallocPlusCudaHostRegistered",
    "cudaHostAlloc",
)
SELECTION = {
    "experiment_mode": "single_device",
    "access_device": "GPU",
    "touch_mode": "warm",
    "managed_policy": "no_prefetch",
    "cpu_threads": "0",
    "access_repeats": "1",
}
TEX_STYLE = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
}
BANDWIDTH_STYLE = {**TEX_STYLE, "axes.grid": True, "grid.alpha": 0.25}
BANDWIDTH_LEGEND_STYLE = {
    "ncol": 2, "frameon": True, "fancybox": True, "framealpha": 0.9,
    "edgecolor": "0.7", "fontsize": 6.5, "alignment": "center", "handlelength": 1.1,
    "handletextpad": 0.2, "columnspacing": 0.25, "labelspacing": 0.2,
}
ALLOCATION_STYLE = {
    **TEX_STYLE, "font.size": 9, "axes.labelsize": 9, "axes.linewidth": 0.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42,
}


def load_summary(path, patterns):
    """Index the measured medians by access pattern, allocator, and size."""
    sizes_by_label = {f"{size}GiB": size for size in SIZES}
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            pattern = row["access_pattern"]
            size = sizes_by_label.get(row["size_label"])
            if size is None or pattern not in patterns:
                continue
            if any(row[key] != value for key, value in SELECTION.items()):
                continue
            key = (pattern, row["allocator"], size)
            if key in rows or int(row["reps"]) != 5 or float(row["prefetch_median_us"]) != 0:
                raise ValueError(f"Unexpected repetitions, prefetch, or duplicate row for {key}")
            rows[key] = row

    expected = {(pattern, allocator, size)
                for pattern in patterns for allocator in ALLOCATORS for size in SIZES}
    if rows.keys() != expected:
        raise ValueError(f"Unexpected allocator/size coverage in {path}")
    return rows


def draw_bandwidth_panels(axes, rows):
    """Adapt the 1 GiB onward sequential panels in analyze_microbenchmarks.ipynb."""
    titles = ("(a) Sequential read", "(b) Sequential write")
    for ax, pattern, title in zip(axes, (READ, WRITE), titles):
        max_bandwidth = NOMINAL_BW_GB_S
        for allocator, (label, color, marker) in ALLOCATORS.items():
            values = [float(rows[pattern, allocator, size]["bandwidth_median_gb_s"])
                      for size in SIZES]
            max_bandwidth = max(max_bandwidth, max(values))
            ax.plot(SIZES, values, marker=marker, linewidth=1.0, markersize=3.2,
                    color=color, label=label)
        ax.axhline(NOMINAL_BW_GB_S, color="black", linestyle="--", linewidth=0.9,
                   label="273 GB/s nominal" if pattern == READ else None)
        ax.set_title(title, fontsize=8.5, pad=4)
        ax.set_xlabel("Buffer size (GiB)", fontsize=7.5)
        ax.set_ylim(0, max_bandwidth * 1.08)
        ax.set_xscale("log")
        ax.set_xticks(SIZES, labels=[str(size) for size in SIZES], fontsize=6.5)
        ax.set_xlim(SIZES[0] / 1.12, SIZES[-1] * 1.12)
        ax.tick_params(axis="both", labelsize=6.5, pad=1)
    axes[0].set_ylabel("Effective bandwidth (GB/s)", fontsize=7.5)


def add_bandwidth_legend(legend_ax, read_ax, *, anchor=(-0.07, 0, 1.06, 1)):
    legend_ax.axis("off")
    return legend_ax.legend(
        *read_ax.get_legend_handles_labels(), loc="center",
        bbox_to_anchor=anchor, mode="expand", borderaxespad=0,
        **BANDWIDTH_LEGEND_STYLE,
    )


def plot_bandwidth(plt, rows, output):
    with plt.rc_context(BANDWIDTH_STYLE):
        fig = plt.figure(figsize=(3.4, 2.6))
        grid = fig.add_gridspec(
            2, 2, height_ratios=(0.55, 1), left=0.16, right=0.99,
            bottom=0.16, top=0.98, hspace=0.02, wspace=0.28,
        )
        axes = [fig.add_subplot(grid[1, col]) for col in range(2)]
        draw_bandwidth_panels(axes, rows)
        add_bandwidth_legend(fig.add_subplot(grid[0, :]), axes[0])
        fig.savefig(output, bbox_inches="tight")
        plt.close(fig)


def draw_allocation_panels(axes, rows, titles, *, log_deallocation=False):
    """Adapt the horizontal panels in plot_gpu_allocation_deallocation_scaling.py."""
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator

    for ax, metric, title in zip(axes, ("alloc_median_us", "free_median_us"), titles):
        for allocator in ALLOCATION_DRAW_ORDER:
            label, color, marker = ALLOCATORS[allocator]
            values_ms = [float(rows[READ, allocator, size][metric]) / 1e6 * 1000
                         for size in SIZES]
            ax.plot(SIZES, values_ms, color=color, marker=marker, markersize=3.2,
                    linewidth=1.0, label=label)
        ax.set_xscale("log")
        ax.set_xlim(0.9, 35)
        ax.set_xticks(SIZES, labels=[str(size) for size in SIZES])
        ax.set_xlabel("Buffer size (GiB)", fontsize=7.5, labelpad=1.5)
        ax.tick_params(axis="both", labelsize=6.5, pad=1.1, length=2.2, width=0.45)
        ax.set_axisbelow(True)
        ax.grid(color="0.87", linewidth=0.4)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        ax.set_title(title, fontsize=8.5, pad=3)

    allocation, deallocation = axes
    allocation.set_yscale("log")
    allocation.set_ylim(0.008, 12000)
    allocation.yaxis.set_major_locator(FixedLocator([0.01, 1, 100, 10000]))
    allocation.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    allocation.yaxis.set_minor_locator(NullLocator())
    allocation.set_ylabel("Time (ms, log scale)", fontsize=7.5, labelpad=1.5)
    if log_deallocation:
        deallocation.set_yscale("log")
        deallocation.set_ylim(5, 5000)
        deallocation.yaxis.set_major_locator(FixedLocator([10, 100, 1000]))
        deallocation.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        deallocation.yaxis.set_minor_locator(NullLocator())
    else:
        deallocation.set_ylim(0, 3150)
        deallocation.set_yticks([0, 1000, 2000, 3000])
        deallocation.set_ylabel("Time (ms)", fontsize=7.5, labelpad=1.5)


def plot_allocation_times(plt, rows, output):
    with plt.rc_context(ALLOCATION_STYLE):
        width, height = 3.4, 2.60
        fig = plt.figure(figsize=(width, height))
        axes = [fig.add_axes([left / width, 0.34 / height, 1.24 / width, 1.55 / height])
                for left in (0.44, 2.14)]
        draw_allocation_panels(axes, rows, ("(a) Allocation", "(b) Deallocation"))

        handles = dict(zip(ALLOCATION_DRAW_ORDER, axes[0].get_lines()))
        legend = fig.legend(
            [handles[allocator] for allocator in ALLOCATORS],
            [label for label, _, _ in ALLOCATORS.values()],
            loc="center", ncol=2, mode="expand",
            bbox_to_anchor=(0.32 / width, 0.81, 2.94 / width, 0.18),
            frameon=True, fancybox=True, framealpha=0.9, edgecolor="0.7",
            alignment="center", handlelength=1.1, handletextpad=0.2, fontsize=6.5,
            borderaxespad=0, borderpad=0.35, columnspacing=0.25, labelspacing=0.2,
        )
        legend.get_frame().set_linewidth(0.45)
        fig.savefig(output)
        plt.close(fig)


def plot_one_figure(plt, rows, output):
    with plt.rc_context(ALLOCATION_STYLE):
        fig = plt.figure(figsize=(3.4, 3.75), layout="constrained")
        # Size the gaps from the rendered labels and ticks with a small pad.
        fig.get_layout_engine().set(w_pad=2 / 72, h_pad=1.5 / 72, wspace=0, hspace=0)
        grid = fig.add_gridspec(3, 2, height_ratios=(0.28, 1, 1))
        time_axes = [fig.add_subplot(grid[2, col]) for col in range(2)]
        draw_allocation_panels(
            time_axes, rows, ("(c) Allocation", "(d) Deallocation"), log_deallocation=True,
        )
        with plt.rc_context(BANDWIDTH_STYLE):
            bandwidth_axes = [fig.add_subplot(grid[1, col], sharex=time_axes[col])
                              for col in range(2)]
            draw_bandwidth_panels(bandwidth_axes, rows)
            for ax in bandwidth_axes:
                ax.set_xlim(0.9, 35)
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelbottom=False)
            legend = add_bandwidth_legend(
                fig.add_subplot(grid[0, :]), bandwidth_axes[0], anchor=(0, 0, 1, 1),
            )
            frame = legend.get_frame()
            frame.set_boxstyle("square", pad=0)
            frame.set(edgecolor="0.4", linewidth=0.65, alpha=1)
        fig.savefig(output)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SUMMARY,
                        help="Sequential GPU summary_memory_bench.csv file.")
    parser.add_argument("--plot-bandwidth", action="store_true",
                        help="Generate the sequential read and write bandwidth PDF.")
    parser.add_argument("--plot-allocation-times", action="store_true",
                        help="Generate the allocation and deallocation time PDF.")
    parser.add_argument("--one-figure", action="store_true",
                        help="Generate one four-panel PDF with a shared bandwidth legend.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS / "figures",
                        help="Output directory (default: figures).")
    args = parser.parse_args()
    if not (args.plot_bandwidth or args.plot_allocation_times or args.one_figure):
        parser.error("select --plot-bandwidth, --plot-allocation-times, or --one-figure")

    patterns = (READ, WRITE) if args.plot_bandwidth or args.one_figure else (READ,)
    rows = load_summary(args.input, patterns)
    if args.one_figure:
        jobs = [(plot_one_figure, args.output_dir / COMBINED_PDF)]
    else:
        jobs = []
        if args.plot_bandwidth:
            jobs.append((plot_bandwidth, args.output_dir / BANDWIDTH_PDF))
        if args.plot_allocation_times:
            jobs.append((plot_allocation_times, args.output_dir / ALLOCATION_PDF))
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "spark-paper-matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for plot, output in jobs:
        plot(plt, rows, output)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
