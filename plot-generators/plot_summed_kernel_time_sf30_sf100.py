#!/usr/bin/env python3
"""Generate a stacked, two-panel PDF of summed TPC-H kernel times.

Run from any directory with:
    python /path/to/plot-generators/plot_summed_kernel_time_sf30_sf100.py
    python /path/to/plot-generators/plot_summed_kernel_time_sf30_sf100.py --speedups
    python /path/to/plot-generators/plot_summed_kernel_time_sf30_sf100.py --speedups --width 8.2

The script reads the processed kernel trace Parquet and writes one PDF under
figures. It requires DuckDB and a LaTeX installation with
PGFPlots, TikZ patterns, and Latin Modern.
With --speedups, write a separate *_with_speedups.pdf with vertical labels
T_cudaMalloc / T_allocator above each managed-mode bar and a red label
T_fastest_managed / T_cudaMalloc above each cudaMalloc bar. The CSV contains
the managed-mode ratios.
The original PDF is not replaced by this option.
The speedup figure defaults to an 8.2-inch canvas, matching the DuckDB figure.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import duckdb


ANALYSIS = Path(__file__).resolve().parents[1]
KERNELS_FILE = (
    ANALYSIS / "data" / "maximus-data" / "processed-spark-direct-mem-sf30-sf100" / "kernels.parquet"
)
OUTPUT_DIR = ANALYSIS / "figures"
OUTPUT_FILE = OUTPUT_DIR / "summed_kernel_time_sf30_sf100_stacked.pdf"
SPEEDUPS_OUTPUT_FILE = OUTPUT_DIR / "summed_kernel_time_sf30_sf100_stacked_with_speedups.pdf"

SCALE_FACTORS = (30, 100)
ALLOCATION_MODES = (
    "cudaMalloc",
    "cudaMallocManaged",
    "cudaMallocManagedMemset",
)

# Full-width panels and wide bars keep query groups distinct at paper scale.
PANEL_WIDTH = "6.55in"
PANEL_HEIGHT = "1.45in"
TOP_PANEL_Y = "1.15in"
LEGEND_Y = "2.20in"
BAR_WIDTH = "4.5pt"
SHARED_Y_LABEL_AT = "(-0.36in,0.845in)"
PLOT_STYLES = (
    ("cudaMalloc", "cbblue", "north east lines", "-5.4pt"),
    ("cudaMallocManaged", "cborange", "crosshatch", "0pt"),
    ("cudaMallocManagedMemset", "cbgreen", "dots", "5.4pt"),
)
SPEEDUPS_WIDTH = 8.2
SPEEDUPS_LEFT = 0.42
SPEEDUPS_RIGHT = 0.035


def bar_layout(*, speedups: bool, width: float):
    """Keep a 4.5 pt gap between query groups as the annotated canvas widens."""
    if not speedups:
        return BAR_WIDTH, PLOT_STYLES
    query_pitch_pt = (width - SPEEDUPS_LEFT - SPEEDUPS_RIGHT) * 72.27 / 22.2
    step_pt = (query_pitch_pt - 4.5) / (2 + 0.94)
    styles = tuple((mode, color, pattern, f"{(i - 1) * step_pt:.4f}pt")
                   for i, (mode, color, pattern, _) in enumerate(PLOT_STYLES))
    return f"{step_pt * 0.94:.4f}pt", styles


def load_kernel_times(kernels_file=KERNELS_FILE) -> dict[tuple[int, int, str], float]:
    """Sum duration (ns) for the single profiled trace of each query and mode."""
    if not kernels_file.is_file():
        raise FileNotFoundError(f"Kernel Parquet file not found: {kernels_file}")

    path = kernels_file.as_posix().replace("'", "''")
    connection = duckdb.connect()
    try:
        rows = connection.execute(
            f"""
            SELECT sf, query, allocation_mode, tag,
                   SUM(duration) / 1e6 AS kernel_time_ms
            FROM read_parquet('{path}')
            WHERE sf IN (30, 100)
              AND allocation_mode IN (
                  'cudaMalloc', 'cudaMallocManaged', 'cudaMallocManagedMemset'
              )
            GROUP BY sf, query, allocation_mode, tag
            ORDER BY sf, query, allocation_mode, tag
            """
        ).fetchall()
    finally:
        connection.close()

    times: dict[tuple[int, int, str], float] = {}
    for sf, query, mode, _tag, kernel_time_ms in rows:
        key = (sf, query, mode)
        if key in times:
            raise ValueError(
                f"Multiple profile traces found for {key}; choose a per-trace "
                "statistic before generating one bar per query."
            )
        if not math.isfinite(kernel_time_ms) or kernel_time_ms <= 0:
            raise ValueError(f"Non-positive summed kernel time for {key}.")
        times[key] = kernel_time_ms

    expected = {
        (sf, query, mode)
        for sf in SCALE_FACTORS
        for query in range(1, 23)
        for mode in ALLOCATION_MODES
    }
    missing = expected - times.keys()
    if missing:
        raise ValueError(f"Missing query/mode traces: {sorted(missing)}")

    return times


def make_plot_blocks(
    sf: int,
    times: dict[tuple[int, int, str], float],
    *, speedups: bool = False, width: float = SPEEDUPS_WIDTH,
) -> str:
    blocks = []
    bar_width, styles = bar_layout(speedups=speedups, width=width)
    for mode, color, pattern, shift in styles:
        coordinates = " ".join(
            f"({query},{math.log10(times[(sf, query, mode)]):.7f})"
            for query in range(1, 23)
        )
        blocks.append(
            rf"""\addplot+[
ybar,bar width={bar_width},bar shift={shift},
draw={color}!85!black,line width=0.35pt,fill={color}!18,
postaction={{pattern={pattern},pattern color={color}!85!black}},
] coordinates {{{coordinates}}};"""
        )
        if speedups:
            label_color = "red!80!black" if mode == "cudaMalloc" else "black"
            for query in range(1, 23):
                bar_time = times[sf, query, mode]
                if mode == "cudaMalloc":
                    fastest_managed = min(times[sf, query, managed] for managed in ALLOCATION_MODES[1:])
                    ratio = fastest_managed / bar_time
                else:
                    ratio = times[sf, query, "cudaMalloc"] / bar_time
                label = r"<0.01\times" if ratio < 0.005 else rf"{ratio:.2f}\times"
                blocks.append(
                    rf"\node[rotate=90,anchor=west,inner sep=0pt,font=\fontsize{{6}}{{7}}\selectfont,text={label_color}] "
                    rf"at ([xshift={shift},yshift=2pt]axis cs:{query},{math.log10(bar_time):.7f}) {{$ {label} $}};"
                )
    return "\n".join(blocks)


def make_figure_source(
    times: dict[tuple[int, int, str], float],
    *, speedups: bool = False, width: float = SPEEDUPS_WIDTH,
) -> str:
    ticks = ",".join(str(query) for query in range(1, 23))
    axes = []
    axis_layout = (
        f"scale only axis,width={width - SPEEDUPS_LEFT - SPEEDUPS_RIGHT:.4f}in,height=1.08in"
        if speedups else f"width={PANEL_WIDTH},height={PANEL_HEIGHT}"
    )
    legend_y = "2.87in" if speedups else LEGEND_Y
    shared_y_label_at = "(0.055in,1.575in)" if speedups else SHARED_Y_LABEL_AT
    # The extra upper margin is for vertical labels; retain the original ticks.
    y_max = 6 if speedups else 5
    panel_specs = (
        ((100, f"({SPEEDUPS_LEFT}in,0.30in)"),
         (30, f"({SPEEDUPS_LEFT}in,1.77in)")) if speedups else
        ((100, "(0,0)"), (30, f"(0,{TOP_PANEL_Y})"))
    )
    tick_labels = "{" + ",".join(str(query) for query in range(1, 23)) + "}"
    tick_style = (r"font=\fontsize{6.5}{7}\selectfont,rotate=45,anchor=east,inner sep=1pt"
                  if speedups else r"font=\tiny,inner sep=1pt")
    y_tick_style = r"font=\fontsize{6.5}{7}\selectfont" if speedups else r"font=\tiny"
    legend_at = f"({width / 2:.4f}in,{legend_y})" if speedups else f"(3.275in,{legend_y})"
    x_min, x_max = (0.4, 22.6) if speedups else (0.45, 22.55)
    enlarge_x = "0" if speedups else "0.01"
    shared_ylabel = (
        rf"\node[rotate=90] at {shared_y_label_at} "
        r"{\scriptsize Sum. kernel time (ms, log scale)};"
    )

    for sf, at in panel_specs:
        # Phantom labels align the panels; one shared title is drawn separately.
        ylabel_options = (r"% Shared y label drawn separately." if speedups else
                          r"ylabel={\phantom{Sum. kernel time (ms, log scale)}},ylabel style={font=\scriptsize},")
        axes.append(
            rf"""\begin{{axis}}[
at={{{at}}},anchor=south west,
{axis_layout},ybar,
xmin={x_min},xmax={x_max},xtick={{{ticks}}},xticklabels={tick_labels},
xticklabel style={{{tick_style}}},
xlabel={{TPC-H query (SF={sf})}},xlabel style={{font=\scriptsize,yshift=1pt}},
{ylabel_options}
ymin=0,ymax={y_max},ytick={{0,1,2,3,4,5}},
yticklabels={{$10^0$,$10^1$,$10^2$,$10^3$,$10^4$,$10^5$}},
yticklabel style={{{y_tick_style}}},
ymajorgrids=true,grid style={{gray!32,line width=0.3pt}},
axis lines=left,axis line style={{black,line width=0.4pt}},
enlarge x limits={enlarge_x},clip=false,legend style={{draw=none,fill=none}},
]
{make_plot_blocks(sf, times, speedups=speedups, width=width)}
\end{{axis}}"""
        )

    swatches = "\\hspace{0.10in}".join(
        rf"\modelegend{{{mode}}}{{{color}}}{{{pattern}}}"
        for mode, color, pattern, _shift in PLOT_STYLES
    )
    template = r"""\documentclass[border=__BORDER__]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\usetikzlibrary{patterns}
\pgfplotsset{compat=1.18}
\definecolor{cbblue}{HTML}{0072B2}
\definecolor{cborange}{HTML}{E69F00}
\definecolor{cbgreen}{HTML}{009E73}
\newcommand{\modelegend}[3]{%
  \tikz[baseline=0pt]\path[draw=#2!85!black,line width=0.35pt,
    fill=#2!18,postaction={pattern=#3,pattern color=#2!85!black}]
    (0,0) rectangle (0.12in,0.075in);%
  \hspace{2pt}\texttt{#1}}
\begin{document}
\begin{tikzpicture}
__CANVAS__
\node[__LEGEND_FRAME__,fill=white,line width=0.4pt,inner sep=__LEGEND_PADDING__]
  at __LEGEND_AT__ {__LEGEND_FONT__ __LEGEND__};
__AXES__
__SHARED_YLABEL__
\end{tikzpicture}
\end{document}
"""
    return (
        template.replace("__LEGEND_AT__", legend_at)
        .replace("__BORDER__", "0pt" if speedups else "2pt")
        .replace("__CANVAS__", rf"\path[use as bounding box] (0,0) rectangle ({width}in,2.94in);" if speedups else "")
        .replace("__LEGEND_FRAME__", "draw=none" if speedups else "draw=black")
        .replace("__LEGEND_PADDING__", "0pt" if speedups else "3pt")
        .replace("__LEGEND_FONT__", r"\fontsize{7.5}{8.5}\selectfont" if speedups else r"\fontsize{6}{7}\selectfont")
        .replace("__LEGEND__", swatches)
        .replace("__AXES__", "\n".join(axes))
        .replace("__SHARED_YLABEL__", shared_ylabel)
    )


def export_pdf(times: dict[tuple[int, int, str], float], *, speedups: bool = False,
               width: float = SPEEDUPS_WIDTH) -> Path:
    if shutil.which("pdflatex") is None:
        raise RuntimeError(
            "pdflatex is required; install TeX Live with PGFPlots and Latin Modern."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = SPEEDUPS_OUTPUT_FILE if speedups else OUTPUT_FILE
    with tempfile.TemporaryDirectory(prefix="summed_kernel_sf30_sf100_") as temp_dir:
        temp_path = Path(temp_dir)
        (temp_path / "figure.tex").write_text(make_figure_source(times, speedups=speedups, width=width))
        result = subprocess.run(
            ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "figure.tex"],
            cwd=temp_path,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(f"LaTeX compilation failed:\n{result.stdout[-5000:]}")
        shutil.copy2(temp_path / "figure.pdf", output)
    if speedups:
        with output.with_suffix(".csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sf", "query", "allocation_mode", "cudaMalloc_kernel_ms",
                             "allocator_kernel_ms", "speedup_vs_cudaMalloc"])
            for sf in SCALE_FACTORS:
                for query in range(1, 23):
                    baseline = times[sf, query, "cudaMalloc"]
                    for mode in ALLOCATION_MODES[1:]:
                        allocator = times[sf, query, mode]
                        writer.writerow([sf, query, mode, baseline, allocator, baseline / allocator])
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", type=Path, default=KERNELS_FILE,
                        help="Kernel events Parquet file.")
    parser.add_argument("--speedups", action="store_true",
                        help="Generate a separate PDF with cudaMalloc-relative speedup labels and a ratio CSV.")
    parser.add_argument("--width", type=float,
                        help="Canvas width in inches for --speedups (default: 8.2, matching the DuckDB figure; minimum: 6).")
    args = parser.parse_args()
    if args.width is not None:
        if not args.speedups:
            parser.error("--width requires --speedups")
        if not math.isfinite(args.width) or args.width < 6:
            parser.error("--width must be finite and at least 6 inches")
    times = load_kernel_times(args.parquet)
    print(f"Loaded {len(times)} query/mode traces from {args.parquet}.")
    print(
        "Each bar is the summed kernel-event duration from one trace; it is not "
        "a median across repeated traces."
    )
    if args.speedups:
        print("Managed speedup = cudaMalloc time / managed time.")
        print("cudaMalloc speedup (red) = fastest managed time / cudaMalloc time. Above 1 is faster.")
    width = args.width if args.width is not None else SPEEDUPS_WIDTH
    print(f"Saved {export_pdf(times, speedups=args.speedups, width=width)}")


if __name__ == "__main__":
    main()
