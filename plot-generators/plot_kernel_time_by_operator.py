#!/usr/bin/env python3
"""Generate operator-segmented TPC-H kernel-time plots for SF30 or SF100.

From the repository root:
    pixi run --locked plot-kernel-time-by-operator --sf 30
    pixi run --locked plot-kernel-time-by-operator --sf 100 --legend
    pixi run --locked plot-kernel-time-by-operator --sf 100 --no-legend

The script reads kernels.parquet and nsys_operators.parquet from
data/maximus-data/processed-spark-direct-mem-sf30-sf100/.
It writes figures/kernels_time_TPCH_SF<sf>_operators.pdf.
Each invocation replaces that scale factor's PDF. Use --no-legend to hide the legend.
SF30 compares cudaMalloc (stripes) with cudaMallocManagedMemset (dots), uses
a 3-by-3 legend, wider bars in a compact layout, rotated numeric query labels,
and caps the time axis at 2000 ms. SF100 retains all three modes.

Requires DuckDB and pdflatex with PGFPlots, TikZ patterns, and Latin Modern.
Each kernel must match one containing Nsight operator span. Bar tops encode
summed kernel duration on a log scale; colored segments encode operator shares
of that total, rather than separately log-transformed operator durations.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import duckdb


ANALYSIS = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ANALYSIS / "data" / "maximus-data" / "processed-spark-direct-mem-sf30-sf100"
KERNELS_FILE = PROCESSED_DIR / "kernels.parquet"
NSYS_OPERATORS_FILE = PROCESSED_DIR / "nsys_operators.parquet"
OUTPUT_DIR = ANALYSIS / "figures"


ALLOCATION_MODES = (
    "cudaMalloc",
    "cudaMallocManaged",
    "cudaMallocManagedMemset",
)
PLOT_WIDTH = "6.95in"
PLOT_HEIGHT = "2.2in"
Y_MIN = 0
Y_MAX = 5
OPERATOR_STYLES = (
    ("FILTER", "opsky", "56B4E9"),
    ("GROUP_BY", "oporange", "E69F00"),
    ("HASH_JOIN", "opgreen", "009E73"),
    ("LIMIT", "opvermillion", "D55E00"),
    ("LOCAL_BROADCAST", "oppurple", "CC79A7"),
    ("ORDER_BY", "opyellow", "F0E442"),
    ("PROJECT", "opblue", "0072B2"),
)
ALLOCATION_STYLES = (
    ("cudaMalloc", None, -0.23),
    ("cudaMallocManaged", "north east lines", 0.0),
    ("cudaMallocManagedMemset", "dots", 0.23),
)
SF30_ALLOCATION_STYLES = (
    ("cudaMalloc", "north east lines", -0.18),
    ("cudaMallocManagedMemset", "dots", 0.18),
)


def allocation_styles(scale_factor: int):
    return SF30_ALLOCATION_STYLES if scale_factor == 30 else ALLOCATION_STYLES


def load_operator_components(scale_factor: int, kernels_file=KERNELS_FILE,
                             operators_file=NSYS_OPERATORS_FILE):
    """Attribute each kernel event to its containing Nsight operator span."""
    if not kernels_file.is_file():
        raise FileNotFoundError(f"Kernel Parquet file not found: {kernels_file}")
    if not operators_file.is_file():
        raise FileNotFoundError(
            f"Nsight operator Parquet file not found: {operators_file}"
        )

    kernels_path = kernels_file.as_posix().replace("'", "''")
    operators_path = operators_file.as_posix().replace("'", "''")
    allocation_modes = tuple(mode for mode, _, _ in allocation_styles(scale_factor))
    mode_literals = ", ".join(f"'{mode}'" for mode in allocation_modes)
    connection = duckdb.connect()
    try:
        rows = connection.execute(
            f"""
            WITH kernel_events AS (
                SELECT
                    row_number() OVER (
                        ORDER BY sf, query, allocation_mode, tag, start, "end", duration
                    ) AS event_id,
                    sf, query, allocation_mode, tag, start, "end", duration
                FROM read_parquet('{kernels_path}')
                WHERE sf = {scale_factor}
                  AND allocation_mode IN ({mode_literals})
            ), assignments AS (
                SELECT
                    k.event_id, k.sf, k.query, k.allocation_mode, k.tag, k.duration,
                    COUNT(o.region_id) AS operator_match_count,
                    MIN(o.operator_type) AS operator_type
                FROM kernel_events k
                LEFT JOIN read_parquet('{operators_path}') o
                  ON k.sf = o.sf
                 AND k.query = o.query
                 AND k.allocation_mode = o.allocation_mode
                 AND k.tag = o.tag
                 AND k.start >= o.start
                 AND k."end" <= o."end"
                GROUP BY k.event_id, k.sf, k.query, k.allocation_mode,
                         k.tag, k.duration
            )
            SELECT sf, query, allocation_mode, tag, duration,
                   operator_match_count, operator_type
            FROM assignments
            ORDER BY sf, query, allocation_mode, tag, event_id
            """
        ).fetchall()
    finally:
        connection.close()

    operator_types = {operator for operator, _, _ in OPERATOR_STYLES}
    components = {}
    totals = {}
    event_counts = {}
    trace_tags = {}
    bad_matches = []

    for sf, query, mode, tag, duration_ns, match_count, operator_type in rows:
        key = (sf, query, mode)
        if match_count != 1:
            bad_matches.append((sf, query, mode, tag, match_count))
            continue
        if operator_type not in operator_types:
            raise ValueError(
                f"Unexpected operator type {operator_type!r} in {key}; "
                f"known types are {sorted(operator_types)}."
            )

        components.setdefault(key, {operator: 0.0 for operator in operator_types})
        totals[key] = totals.get(key, 0.0) + duration_ns / 1e6
        components[key][operator_type] += duration_ns / 1e6
        event_counts[key] = event_counts.get(key, 0) + 1
        trace_tags.setdefault(key, set()).add(tag)

    if bad_matches:
        raise ValueError(
            "Each kernel event must match exactly one Nsight operator span; "
            f"first mismatches: {bad_matches[:5]}"
        )

    expected = {
        (scale_factor, query, mode)
        for query in range(1, 23)
        for mode in allocation_modes
    }
    missing = expected - components.keys()
    if missing:
        raise ValueError(f"Missing operator-attributed traces: {sorted(missing)}")

    multiple_traces = {key: tags for key, tags in trace_tags.items() if len(tags) != 1}
    if multiple_traces:
        raise ValueError(
            "This figure expects one profile trace per query/mode; multiple traces "
            f"found for: {list(multiple_traces)[:5]}"
        )

    return components, totals, event_counts


def make_operator_figure_source(
    sf: int, components, totals, *, legend: bool = True
) -> str:
    """Build a segmented view preserving total log-height and operator shares."""
    styles = allocation_styles(sf)
    y_max = math.log10(2000) if sf == 30 else Y_MAX
    y_ticks = range(Y_MIN, math.floor(y_max) + 1)
    bar_half_width = 0.16 if sf == 30 else 0.10
    plot_width = "6.65in" if sf == 30 else PLOT_WIDTH
    label_font = r"\fontsize{8}{9}\selectfont" if sf == 30 else r"\scriptsize"
    plot_blocks = []
    for mode, pattern, x_offset in styles:
        pattern_style = (
            f",postaction={{pattern={pattern},pattern color=black!38}}"
            if pattern
            else ""
        )
        for query in range(1, 23):
            key = (sf, query, mode)
            total_ms = totals[key]
            log_height = math.log10(total_ms)
            if not Y_MIN <= log_height <= y_max:
                raise ValueError(f"Kernel time {total_ms} ms for {key} exceeds axis range.")
            y_bottom = 0.0
            x_center = query + x_offset
            # Draw each mode's stack independently. The segment proportions
            # encode operator shares while the combined height encodes total.
            for operator_type, color, _hex in OPERATOR_STYLES:
                operator_share = components[key][operator_type] / total_ms
                y_top = y_bottom + log_height * operator_share
                if y_top > y_bottom:
                    plot_blocks.append(
                        rf"""\path[
draw={color}!85!black,line width=0.25pt,fill={color}!48{pattern_style},
] (axis cs:{x_center - bar_half_width:.3f},{y_bottom:.8f})
  rectangle (axis cs:{x_center + bar_half_width:.3f},{y_top:.8f});"""
                    )
                y_bottom = y_top

    legend_commands = []
    if legend:
        def legend_item(width: str, command: str, swatch: str, label: str) -> str:
            return rf"\makebox[{width}\linewidth][l]{{{command}{{{swatch}}}{{{label}}}}}"

        columns = 3 if sf == 30 else 4
        column_width = f"{1 / columns:.6f}"
        entries = [
            legend_item(column_width, r"\operatorlegend", color, operator_type.replace("_", r"\_"))
            for operator_type, color, _hex in OPERATOR_STYLES
        ]
        if sf != 30:
            entries.append(r"\makebox[0.25\linewidth][l]{}")
        entries.extend(
            legend_item(
                column_width,
                r"\modelegend",
                f",postaction={{pattern={pattern},pattern color=black!55}}" if pattern else "",
                mode,
            )
            for mode, pattern, _offset in styles
        )
        legend_rows = ("".join(entries[i:i + columns]) for i in range(0, len(entries), columns))
        legend_body = "\\\\[2pt]\n".join(
            rf"\noindent\hbox to \linewidth{{{row}\hfil}}" for row in legend_rows
        )
        legend_commands.append(
            rf"""\path let \p1=(rel axis cs:0,0), \p2=(rel axis cs:1,0) in
  \pgfextra{{\xdef\LegendPlotWidth{{\the\dimexpr\x2-\x1\relax}}}};
\node[draw=black,fill=white,line width=0.45pt,inner xsep=2pt,inner ysep=2pt,
minimum width=\LegendPlotWidth,anchor=south west,yshift=4pt]
at (rel axis cs:0,1.04) {{%
\begin{{minipage}}{{\dimexpr\LegendPlotWidth-4pt\relax}}
{label_font}
{legend_body}
\end{{minipage}}}};"""
        )
    legend_options = r"legend style={draw=none,fill=none},"

    color_definitions = "\n".join(
        rf"\definecolor{{{color}}}{{HTML}}{{{hex_color}}}"
        for _, color, hex_color in OPERATOR_STYLES
    )
    xticks = ",".join(str(query) for query in range(1, 23))
    xticklabels = ",".join(str(query) if sf == 30 else f"Q{query}" for query in range(1, 23))
    xtick_rotation = ",rotate=25,anchor=east" if sf == 30 else ""

    template = r"""\documentclass[border=2pt]{standalone}
\usepackage{lmodern}
\usepackage{pagecolor}
\usepackage{pgfplots}
\usetikzlibrary{calc,patterns}
\pgfplotsset{compat=1.18}
\pagecolor{white}
\newcommand{\operatorlegend}[2]{%
  \tikz[baseline=-0.55ex]\path[draw=#1!85!black,line width=0.25pt,fill=#1!48]
    (0,0) rectangle (0.11in,0.07in);\hspace{1.5pt}\texttt{#2}}
\newcommand{\modelegend}[2]{%
  \tikz[baseline=-0.55ex]\path[draw=black!70,line width=0.25pt,fill=gray!16#1]
    (0,0) rectangle (0.11in,0.07in);\hspace{1.5pt}\texttt{#2}}
__COLOR_DEFINITIONS__
\begin{document}
\begin{tikzpicture}
\begin{axis}[
width=__WIDTH__,height=__HEIGHT__,
xtick={__XTICKS__},xticklabels={__XTICKLABELS__},
xmin=0.45,xmax=22.55,
xticklabel style={font=__LABEL_FONT____XTICK_ROTATION__},
xlabel={TPC-H query},xlabel style={font=\small,yshift=1pt},
ylabel={Summed kernel time (ms; log scale)},ylabel style={font=\small},
ymin=__YMIN__,ymax=__YMAX__,ytick={__YTICKS__},
yticklabels={__YTICKLABELS__},
tick label style={font=__LABEL_FONT__},
ymajorgrids=true,grid style={gray!32,line width=0.3pt},
axis lines=left,axis line style={black,line width=0.4pt},
enlarge x limits=0.01,clip=false,
__LEGEND_OPTIONS__
]
__PLOT_BLOCKS__
__LEGEND_COMMANDS__
\end{axis}
\end{tikzpicture}
\end{document}
"""
    return (
        template.replace("__COLOR_DEFINITIONS__", color_definitions)
        .replace("__WIDTH__", plot_width)
        .replace("__HEIGHT__", PLOT_HEIGHT)
        .replace("__LABEL_FONT__", label_font)
        .replace("__XTICK_ROTATION__", xtick_rotation)
        .replace("__XTICKS__", xticks)
        .replace("__XTICKLABELS__", xticklabels)
        .replace("__YMIN__", str(Y_MIN))
        .replace("__YMAX__", str(y_max))
        .replace("__YTICKS__", ",".join(str(tick) for tick in y_ticks))
        .replace("__YTICKLABELS__", ",".join(rf"$10^{{{tick}}}$" for tick in y_ticks))
        .replace("__LEGEND_OPTIONS__", legend_options)
        .replace("__PLOT_BLOCKS__", "\n".join(plot_blocks))
        .replace("__LEGEND_COMMANDS__", "\n".join(legend_commands))
    )


def export_operator_pdf(
    sf: int, components, totals, *, legend: bool = True
) -> Path:
    if shutil.which("pdflatex") is None:
        raise RuntimeError("pdflatex is required with PGFPlots and Latin Modern.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"kernels_time_TPCH_SF{sf}_operators.pdf"
    with tempfile.TemporaryDirectory(prefix=f"kernel_operators_sf{sf}_") as temp_dir:
        temp_path = Path(temp_dir)
        source = make_operator_figure_source(sf, components, totals, legend=legend)
        (temp_path / "figure.tex").write_text(source)
        result = subprocess.run(
            ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "figure.tex"],
            cwd=temp_path,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"LaTeX compilation failed for operator figure SF{sf}:\n"
                f"{result.stdout[-5000:]}"
            )
        shutil.copy2(temp_path / "figure.pdf", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--kernels", type=Path, default=KERNELS_FILE,
                        help="Kernel events Parquet file.")
    parser.add_argument("--operators", type=Path, default=NSYS_OPERATORS_FILE,
                        help="Nsight operator spans Parquet file.")
    parser.add_argument(
        "--sf", type=int, choices=(30, 100), default=30,
        help="TPC-H scale factor (default: 30).",
    )
    parser.add_argument(
        "--legend", action=argparse.BooleanOptionalAction, default=True,
        help="Show or hide the boxed legend (default: show).",
    )
    args = parser.parse_args()
    components, totals, event_counts = load_operator_components(args.sf, args.kernels, args.operators)
    print(
        f"SF{args.sf}: attributed {sum(event_counts.values())} kernel events "
        f"across {len(totals)} query/mode traces; every event matched one operator."
    )
    output = export_operator_pdf(args.sf, components, totals, legend=args.legend)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
