#!/usr/bin/env python3
"""Generate the paper's H2D/D2H copy-time ratio panel as a PDF."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

STEM = "explicit_copy_spark_l2"


def compact_layout(fig, axes, xlabel, ylabel, legend):
    """Fit the page around the plot grid without resizing the panels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_bounds = [ax.get_tightbbox(renderer) for ax in axes.flat]
    grid_left = axes[0, 0].bbox.x0
    grid_right = axes[0, -1].bbox.x1
    grid_bottom = axes[-1, 0].bbox.y0
    grid_top = axes[0, 0].bbox.y1
    left_of_grid = (grid_left - min(box.x0 for box in text_bounds)) / fig.dpi
    below_grid = (grid_bottom - min(box.y0 for box in text_bounds)) / fig.dpi
    above_grid = (max(box.y1 for box in text_bounds) - grid_top) / fig.dpi
    xlabel_height = xlabel.get_window_extent(renderer).height / fig.dpi
    ylabel_width = ylabel.get_window_extent(renderer).width / fig.dpi
    legend_height = legend.get_window_extent(renderer).height / fig.dpi

    page_pad = 3 / 72
    label_gap = 4 / 72
    ylabel_gap = 7 / 72
    left = page_pad + ylabel_width + ylabel_gap + left_of_grid
    trim_left = grid_left / fig.dpi - left
    old_width = fig.get_figwidth()
    width = old_width - trim_left
    right = grid_right / fig.dpi - trim_left
    bottom = page_pad + xlabel_height + label_gap + below_grid
    top = bottom + (grid_top - grid_bottom) / fig.dpi
    height = top + above_grid + label_gap + legend_height + page_pad
    fig.set_size_inches(width, height)
    fig.subplots_adjust(left=left / width, right=right / width, bottom=bottom / height, top=top / height)
    xlabel.set_x((xlabel.get_position()[0] * old_width - trim_left) / width)
    xlabel.set_y(page_pad / height)
    ylabel.set_x(page_pad / width)
    legend.set_bbox_to_anchor(((0.54 * old_width - trim_left) / width, 1 - page_pad / height))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spark-run", type=Path, default=DEFAULTS["Spark"])
    parser.add_argument("--l4-run", type=Path, default=DEFAULTS["L4"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    for executable in ("latex", "dvipng"):
        if shutil.which(executable) is None:
            parser.error(
                f"{executable} is required for LaTeX fonts. See the repository README.md."
            )
    summary, campaigns = [], {}
    for system, directory in (("Spark", args.spark_run), ("L4", args.l4_run)):
        _, selected, audit = load_modes(system, directory.resolve())
        summary.extend(selected)
        campaigns[system] = audit
    ratios = []
    for mode in MODES:
        ratios.extend({"copy_buffer_mode": mode, **row} for row in build_ratios(
            [row for row in summary if row["copy_buffer_mode"] == mode]))
    if max(row["l4_to_spark_time_ratio"] for row in ratios) > 4.1:
        raise ValueError("Ratio exceeds the panel scale")
    sizes = sorted({row["size_bytes"] for row in ratios})
    expected = {(mode, direction, size) for mode in MODES for direction in DIRECTIONS for size in sizes}
    if {(row["copy_buffer_mode"], row["direction"], row["size_bytes"]) for row in ratios} != expected:
        raise ValueError("Panel cells need identical successful byte sizes")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "explicit-h2d-matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "explicit-h2d-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif",
        "font.serif": ["Computer Modern Roman"], "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.5, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "copy-modes-panel", "hatch.linewidth": 0.45,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.25), sharex=True, sharey=True)
    titles = {"cold": r"\textbf{Cold}", "pretouched": r"\textbf{Pre-touch}", "pinned": r"\textbf{Pinned}"}
    for col, mode in enumerate(MODES):
        for row_index, direction in enumerate(DIRECTIONS):
            ax = axes[row_index, col]
            selected = sorted((r for r in ratios if r["copy_buffer_mode"] == mode and r["direction"] == direction),
                              key=lambda r: r["size_bytes"])
            values = [r["l4_to_spark_time_ratio"] for r in selected]
            bars = ax.bar(range(len(values)), values, width=0.72,
                          color=["#0072B2" if v >= 1 else "#D55E00" for v in values],
                          edgecolor="#252525", linewidth=0.3, zorder=3)
            for bar, value in zip(bars, values):
                if value < 1:
                    bar.set_hatch("///")
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=6.5, rotation=90,
                         padding=1.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0}, zorder=5)
            ax.axhline(1, color="#333333", linestyle="--", linewidth=0.65, zorder=4)
            ax.set_ylim(0, 4.5)
            ax.set_yticks([0, 1, 2, 3, 4])
            ax.set_xlim(-0.6, len(values) - 0.4)
            ax.set_xticks(range(len(values)), [r["size_label"].split()[0] for r in selected])
            ax.tick_params(axis="x", length=0, pad=3, labelsize=7.5, labelbottom=row_index == 1)
            ax.tick_params(axis="y", length=2 if col == 0 else 0, width=0.5, pad=2, labelsize=8)
            if col:
                ax.spines["left"].set_visible(False)
            if row_index == 1:
                plt.setp(ax.get_xticklabels(), rotation=0, ha="center", va="top", linespacing=1.0)
                unit_groups = {}
                for i, item in enumerate(selected):
                    unit = item["size_label"].split()[1]
                    unit_groups.setdefault(unit, [i, i])[1] = i
                for unit, (first, last) in unit_groups.items():
                    ax.plot([first - 0.35, last + 0.35], [-0.19, -0.19],
                            transform=ax.get_xaxis_transform(), color="#555555", linewidth=0.4, clip_on=False)
                    ax.text((first + last) / 2, -0.22, unit, transform=ax.get_xaxis_transform(),
                            fontsize=7.5, ha="center", va="top", clip_on=False)
            ax.grid(axis="y", color="#dddddd", linewidth=0.4)
            ax.set_axisbelow(True)
            if row_index == 0:
                ax.set_title(titles[mode], fontsize=9, fontweight="bold", pad=4)
            if col == 0:
                ax.text(0.025, 0.94, r"\textbf{" + direction.upper() + "}", transform=ax.transAxes,
                        fontsize=9, fontweight="bold", va="top", ha="left")
    ylabel = fig.supylabel("Copy-time ratio (L4 / Spark)", fontsize=9)
    xlabel = fig.supxlabel("Buffer size", fontsize=9)
    legend = fig.legend(
        handles=[Patch(facecolor="#0072B2", edgecolor="#252525", linewidth=0.3, label="Spark faster"),
                 Patch(facecolor="#D55E00", edgecolor="#252525", linewidth=0.3, hatch="///", label="L4 faster")],
        loc="upper center", ncol=2, frameon=False,
        fontsize=8.5, handlelength=1.2, columnspacing=1.0, borderaxespad=0, borderpad=0,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.18, top=0.845, wspace=0.05, hspace=0.08)
    compact_layout(fig, axes, xlabel, ylabel, legend)
    fig.savefig(output / f"{STEM}.pdf", metadata={
        "Title": "Copy-time ratios by mode: H2D top, D2H bottom",
        "Subject": "Cold, pretouched, pinned; ratio of median L4 and DGX Spark times",
        "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)
    print(f"Wrote {output / f'{STEM}.pdf'}")



# Standalone input validation and ratio calculations.

"""Data selection and median ratios for the paper's explicit-copy panel.

Extracted without changing the calculations from scripts/analyze_explicit_h2d.py,
plot_explicit_copy_modes.py, and plot_explicit_copy_ratios.py.
Uses only the Python standard library; paths are relative to this artifact.
"""
import csv
import hashlib
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "microbenchs-data"
DEFAULTS = {
    "Spark": DATA / "explicit-copy-spark" / "explicit_copy",
    "L4": DATA / "explicit-copy-l4" / "explicit_copy",
}
MODES = {"cold": "Cold", "pretouched": "First-touched / initialized", "pinned": "Pinned"}
DIRECTIONS = ("h2d", "d2h")


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def size_label(size: int) -> str:
    for unit, factor in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if size >= factor and size % factor == 0:
            return f"{size // factor} {unit}"
    return f"{size:,} B"


def metadata(path: Path) -> dict:
    text = path.read_text()
    header = text.split("=== benchmark command ===")[0]
    values = dict(line.split("=", 1) for line in header.splitlines() if "=" in line)
    for line in reversed(text.splitlines()):
        if len(line) == 40 and all(c in "0123456789abcdef" for c in line):
            values["git_head"] = line
            break
    values["git_status_excerpt"] = (
        text.split("=== git status ===", 1)[-1].split("=== git rev-parse HEAD ===")[0].strip()
        if "=== git status ===" in text else "unavailable"
    )
    return values


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_ratios(summary):
    indexed = {(r["system"], r["direction"], r["size_bytes"]): r for r in summary}
    if len(indexed) != len(summary):
        raise ValueError("Duplicate system/direction/size summaries")
    ratios = []
    for direction in DIRECTIONS:
        spark_sizes = {size for system, d, size in indexed if system == "Spark" and d == direction}
        l4_sizes = {size for system, d, size in indexed if system == "L4" and d == direction}
        if not spark_sizes or spark_sizes != l4_sizes:
            raise ValueError(f"{direction}: systems need the same successful byte sizes")
        for size in sorted(spark_sizes):
            spark = indexed[("Spark", direction, size)]
            l4 = indexed[("L4", direction, size)]
            ratios.append({
                "direction": direction, "size_bytes": size, "size_label": size_label(size),
                "spark_median_ms": spark["median_time_ms"], "l4_median_ms": l4["median_time_ms"],
                "l4_to_spark_time_ratio": l4["median_time_ms"] / spark["median_time_ms"],
                "spark_repetitions": spark["repetitions"], "l4_repetitions": l4["repetitions"],
            })
    return ratios


def load_modes(system, directory):
    source = directory / "spark_cuda_memory_bench.csv"
    meta_path = directory / "metadata.txt"
    meta = metadata(meta_path)
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"experiment_mode", "allocator", "access_pattern", "copy_buffer_mode",
                    "size_bytes", "repetition", "warmup", "status", "cpu_threads", "h2d_time_us", "d2h_time_us"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{source}: missing columns {sorted(missing)}")
        rows = list(reader)
    grouped, seen, samples = defaultdict(list), set(), []
    for line, row in enumerate(rows, start=2):
        if row["experiment_mode"] != "explicit_copy" or row["allocator"] != "cudaMalloc":
            continue
        if row["access_pattern"] not in ("copy_h2d", "copy_d2h"):
            continue
        mode = row["copy_buffer_mode"]
        if mode not in MODES:
            raise ValueError(f"{source}:{line}: unexpected buffer mode {mode}")
        direction = row["access_pattern"].removeprefix("copy_")
        flag = row["warmup"].lower()
        size, repetition = int(row["size_bytes"]), int(row["repetition"])
        key = (mode, direction, size, flag, repetition)
        if flag not in ("true", "false") or size <= 0 or repetition < 0 or key in seen:
            raise ValueError(f"{source}:{line}: invalid or duplicate observation {key}")
        seen.add(key)
        grouped[(mode, direction, size)].append(row)
        value = float(row[f"{direction}_time_us"]) if row["status"] == "ok" else None
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{source}:{line}: invalid successful copy duration")
        if flag == "false":
            samples.append({
                "system": system, "copy_buffer_mode": mode, "direction": direction,
                "size_bytes": size, "size_label": size_label(size),
                "cpu_threads_recorded": row["cpu_threads"], "repetition": repetition,
                "status": row["status"], "copy_time_us": value if value is not None else "",
                "source_csv": display_path(source), "source_row": line,
            })
    if not grouped:
        raise ValueError(f"{source}: no standalone copy cases")
    sizes = {key[2] for key in grouped}
    expected = {(mode, direction, size) for mode in MODES for direction in DIRECTIONS for size in sizes}
    if set(grouped) != expected:
        raise ValueError(f"{source}: incomplete mode/direction/size coverage")
    summary = []
    for (mode, direction, size), group in sorted(grouped.items()):
        for flag, count_name in (("true", "warmup"), ("false", "repetitions")):
            ids = sorted(int(row["repetition"]) for row in group if row["warmup"].lower() == flag)
            if ids != list(range(int(meta[count_name]))):
                raise ValueError(f"{system}/{mode}/{direction}/{size}: incomplete {count_name}")
        thread_labels = {row["cpu_threads"] for row in group}
        if len(thread_labels) != 1:
            raise ValueError(f"{system}/{mode}/{direction}/{size}: multiple run configurations; do not pool")
        measured = [row for row in group if row["warmup"].lower() == "false"]
        if any(row["status"] != "ok" for row in measured):
            raise ValueError(f"{system}/{mode}/{direction}/{size}: failed measurements; review before plotting")
        values = [float(row[f"{direction}_time_us"]) for row in measured]
        summary.append({
            "system": system, "copy_buffer_mode": mode, "direction": direction,
            "size_bytes": size, "size_label": size_label(size),
            "cpu_threads_recorded": next(iter(thread_labels)),
            "repetitions": len(values), "warmups": int(meta["warmup"]),
            "median_time_ms": stats.median(values) / 1000,
            "min_time_ms": min(values) / 1000, "max_time_ms": max(values) / 1000,
            "cv_percent": 100 * stats.stdev(values) / stats.mean(values) if len(values) > 1 else "",
        })
    return samples, summary, {
        "source_csv": display_path(source), "csv_sha256": sha(source), "metadata_sha256": sha(meta_path),
        "metadata": meta, "raw_rows": len(rows), "selected_measured_rows": len(samples),
        "selected_rows_including_warmups": len(seen), "excluded_rows": len(rows) - len(seen),
        "measured_status_counts": dict(Counter(row["status"] for row in samples)),
    }


if __name__ == "__main__":
    main()
