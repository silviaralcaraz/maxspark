#!/usr/bin/env python3
"""Generate the SF30 operator kernel-time figure with DuckDB comparison crosses.

From the repository root:
    pixi run --locked plot-kernel-time-duckdb

Reads GPU kernel and NVTX ranges from spark-profilers-pool and DuckDB's
archived queries.csv. Requires DuckDB, pdflatex, PGFPlots, TikZ patterns,
and Latin Modern.

Both CUDA allocators use a memory pool. Colored segments show operator
shares of the total log-height. A red cross marks queries where both
kernel totals exceed DuckDB's best complete query time.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import duckdb

from plot_kernel_time_by_operator import OPERATOR_STYLES
from plot_maximus_executor_transfer_shares import (
    PROFILES, profile_runs, read_parquet, require, select_repetition,
)

ANALYSIS = Path(__file__).resolve().parents[1]
DUCKDB_CSV = ANALYSIS / "data" / "duckdb-data" / "queries.csv"
OUTPUT_FILE = ANALYSIS / "figures/kernels_time_TPCH_SF30_operators_duckdb_kernel_crosses.pdf"
MARKER_REFERENCE_QUERY = 21
MARKER_REFERENCE_HEIGHT_MS = 2500
POOLED_ALLOCATION_STYLES = (
    ('cudaMalloc', 'allocatorstripes', -.18),
    ('cudaMallocManaged', 'allocatordots', .18),
)
OPERATOR = re.compile(r'OPERATOR_\d+_\d+_GPU_CUDF_(.+)')
OPERATORS = tuple(name for name, _, _ in OPERATOR_STYLES)
LABELS = {
    "FILTER": "Filter", "GROUP_BY": "Group by", "HASH_JOIN": "Hash join",
    "LIMIT": "Limit", "LOCAL_BROADCAST": "Broadcast", "ORDER_BY": "Order by",
    "PROJECT": "Project",
}


def pooled_repetitions(con, run, mode):
    with (run / 'instrumentation.log').open() as stream:
        config = json.loads(next(stream))['config']
    status = json.loads((run / 'benchmark-log.json').read_text())['log'][-1]['status']
    require(status == 'SUCCESS' and config['rmm_pool_mode'] == 'pool'
            and config['rmm_allocation_type'] == mode, f'Unexpected pool capture: {run}')
    trace = run / 'profile_pqtdir'
    nvtx = con.execute('''
        SELECT n.start, n."end", coalesce(n.text, s.value), n.globalTid
        FROM read_parquet(?) n LEFT JOIN read_parquet(?) s ON n.textId = s.id
        WHERE n."end" IS NOT NULL
    ''', [str(trace / 'NVTX_EVENTS.parquet'), str(trace / 'StringIds.parquet')]).fetchall()
    selected, _ = select_repetition(nvtx, run)
    kernels = read_parquet(con, trace / 'CUPTI_ACTIVITY_KIND_KERNEL.parquet', 'start,"end"')
    records = {}
    for rep in range(1, 5):
        [(begin, finish, tid)] = [(a, b, thread) for a, b, label, thread in nvtx
                                  if label == f'Repetition_{rep}']
        [(start, end)] = [(a, b) for a, b, label, thread in nvtx if thread == tid
                          and label == 'Executor::execute' and begin <= a < b <= finish]
        regions = [(a, b, match[1]) for a, b, label, _ in nvtx
                   if start <= a < b <= end and (match := OPERATOR.fullmatch(label or ''))]
        active = [(a, b) for a, b in kernels if a < end and b > start]
        require(active, f'No executor kernels in {run.name}, repetition {rep}')
        totals = dict.fromkeys(OPERATORS, 0)
        for a, b in active:
            require(start <= a < b <= end, f'Kernel crosses executor boundary in {run.name}')
            matches = [op for lo, hi, op in regions if lo <= a < b <= hi]
            require(len(matches) == 1 and matches[0] in totals,
                    f'Unexpected operator for kernel {a}–{b} in {run.name} rep {rep}: {matches}')
            totals[matches[0]] += b - a
        components = {op: ns / 1e6 for op, ns in totals.items()}
        records[rep] = (components, sum(totals.values()) / 1e6, len(active))
    return selected, records


def load_duckdb_best(path=DUCKDB_CSV):
    samples = {q: [] for q in range(1, 23)}
    seen = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            query, repeat = int(row["query"]), int(row["repeat"])
            milliseconds = float(row["seconds"]) * 1000
            key = (query, repeat)
            if (query not in samples or repeat not in range(1, 6) or key in seen
                    or not math.isfinite(milliseconds) or milliseconds <= 0):
                raise ValueError(f"Invalid DuckDB measurement: {row}")
            seen.add(key)
            samples[query].append(milliseconds)
    if any(len(values) != 5 for values in samples.values()):
        raise ValueError("Expected five DuckDB measurements for each of 22 queries.")
    return {query: min(values) for query, values in samples.items()}


def marked_queries(totals, duckdb_best, allocation_styles=POOLED_ALLOCATION_STYLES):
    return [query for query in range(1, 23)
            if all(totals[30, query, mode] > duckdb_best[query]
                   for mode, _, _ in allocation_styles)]


def marker_coordinates(totals, marked, allocation_styles):
    """Use Q21's previous visual gap above each query's taller bar."""
    def tallest(query):
        return max(totals[30, query, mode] for mode, _, _ in allocation_styles)

    # An equal offset in log coordinates gives an equal distance on the page.
    gap = math.log10(MARKER_REFERENCE_HEIGHT_MS / tallest(MARKER_REFERENCE_QUERY))
    return {query: math.log10(tallest(query)) + gap for query in marked}


def comparison_legend(*, compact=False):
    commands = []

    def item(x, y, label, color, pattern=None):
        style = (
            rf"draw=black!70,line width=0.22pt,fill=white,postaction={{pattern={pattern},pattern color=black!80}}"
            if pattern else rf"draw={color}!85!black,line width=0.22pt,fill={color}!48"
        )
        commands.append(rf"\path[{style}] ({x:.4f},{y - .033:.4f}) rectangle ({x + .10:.4f},{y + .033:.4f});")
        commands.append(rf"\node[anchor=west,inner sep=0pt,font=\fontsize{{8}}{{9}}\selectfont] at ({x + .14:.4f},{y:.4f}) {{{label}}};")

    if compact:
        columns = (.08, 1.05, 2.03, 3.12, 4.65)
        for index, (operator, color, _) in enumerate(OPERATOR_STYLES):
            row, column = divmod(index, len(columns))
            item(columns[column], .17 - row * .106, LABELS[operator], color)
        item(columns[2], .064, r"\texttt{cudaMalloc}", "white", "allocatorstripes")
        item(columns[3], .064, r"\texttt{cudaMallocManaged}", "white", "allocatordots")
        cross_x = columns[-1] + .05
        commands.append(rf"\draw[red,line width=0.45pt] ({cross_x - .029:.3f},.035) -- ({cross_x + .029:.3f},.093) ({cross_x - .029:.3f},.093) -- ({cross_x + .029:.3f},.035);")
        commands.append(rf"\node[anchor=west,inner sep=0pt,font=\fontsize{{8}}{{9}}\selectfont] at ({columns[-1] + .14:.3f},.064) {{$T_{{\mathrm{{kernels}}}} > T_{{\mathrm{{DuckDB}}}}$}};")
        commands.append(r"\path[use as bounding box] (0,0) rectangle (6.525,.224);")
        return "\n".join(commands)

    for index, (operator, color, _) in enumerate(OPERATOR_STYLES):
        row, column = divmod(index, 4)
        item(.10 + column * 1.70, 1.705 - row * .115, LABELS[operator], color)
    item(.10, 1.47, r"\texttt{cudaMalloc}", "white", "allocatorstripes")
    item(1.80, 1.47, r"\texttt{cudaMallocManaged}", "white", "allocatordots")
    commands.append(r"\node[text=red,inner sep=0pt,font=\fontsize{10}{10}\selectfont] at (3.55,1.47) {$\times$};")
    commands.append(r"\node[anchor=west,inner sep=0pt,font=\fontsize{8}{9}\selectfont] at (3.64,1.47) {$T_{\mathrm{kernels}} > T_{\mathrm{DuckDB}}$};")
    return "\n".join(commands)


def make_figure_source(components, totals, marked, *,
                       allocation_styles=POOLED_ALLOCATION_STYLES, compact=True):
    rectangles = []
    for mode, _, offset in allocation_styles:
        hatch = "allocatorstripes" if mode == "cudaMalloc" else "allocatordots"
        for query in range(1, 23):
            key = (30, query, mode)
            total_ms = totals[key]
            if not 1 <= total_ms <= 2000:
                raise ValueError(f"Kernel time outside the plotted range: {key}: {total_ms}")
            bottom = 0.0
            for operator, color, _ in OPERATOR_STYLES:
                top = bottom + math.log10(total_ms) * components[key][operator] / total_ms
                if top > bottom:
                    center = query + offset
                    rectangles.append(rf"\path[draw={color}!85!black,line width=0.18pt,fill={color}!48,postaction={{pattern={hatch},pattern color=black!80}}] (axis cs:{center - .16:.4f},{bottom:.8f}) rectangle (axis cs:{center + .16:.4f},{top:.8f});")
                bottom = top
    markers = "\n".join(
        rf"\node[text=red,inner sep=0pt,font=\fontsize{{10}}{{10}}\selectfont] at (axis cs:{query},{coordinate:.8f}) {{$\times$}};"
        for query, coordinate in marker_coordinates(totals, marked, allocation_styles).items()
    )
    definitions = "\n".join(rf"\definecolor{{{color}}}{{HTML}}{{{hex_color}}}"
                            for _, color, hex_color in OPERATOR_STYLES)
    ticks = ",".join(map(str, range(1, 23)))
    bars = "\n".join(rectangles)
    height = 1.61 if compact else 1.80
    legend_node = (r"\node[anchor=south west,inner sep=0pt] at (0.39,1.365)" if compact else
                   r"\node[anchor=center,inner sep=0pt] at ($(kernelaxis.north)+(0,0.30in)$)")
    return rf"""\documentclass[border=0pt]{{standalone}}
\usepackage{{lmodern}}
\usepackage{{pagecolor}}
\usepackage{{pgfplots}}
\usetikzlibrary{{patterns.meta,calc}}
\pgfplotsset{{compat=1.18}}
\pgfdeclarepattern{{name=allocatorstripes,type=uncolored,bottom left={{\pgfpoint{{0pt}}{{0pt}}}},top right={{\pgfpoint{{2.8pt}}{{2.8pt}}}},tile size={{\pgfpoint{{2.8pt}}{{2.8pt}}}},code={{\pgfsetlinewidth{{0.38pt}}\pgfpathmoveto{{\pgfpoint{{-0.1pt}}{{-0.1pt}}}}\pgfpathlineto{{\pgfpoint{{2.9pt}}{{2.9pt}}}}\pgfusepath{{stroke}}}}}}
\pgfdeclarepattern{{name=allocatordots,type=uncolored,bottom left={{\pgfpoint{{0pt}}{{0pt}}}},top right={{\pgfpoint{{2.8pt}}{{2.8pt}}}},tile size={{\pgfpoint{{2.8pt}}{{2.8pt}}}},code={{\pgfpathcircle{{\pgfpoint{{1.4pt}}{{1.4pt}}}}{{0.45pt}}\pgfusepath{{fill}}}}}}
{definitions}
\pagecolor{{white}}
\begin{{document}}
\begin{{tikzpicture}}[x=1in,y=1in]
\path[use as bounding box] (0,0) rectangle (6.95,{height:.2f});
\begin{{axis}}[
name=kernelaxis,
at={{(0.3900in,0.3100in)}},anchor=south west,scale only axis,
width=6.5250in,height=0.9800in,
xmin=0.35,xmax=22.65,
xtick={{{ticks}}},xticklabels={{{ticks}}},
xticklabel style={{font=\fontsize{{7.5}}{{8}}\selectfont,rotate=30,anchor=east}},
ymin=0,ymax={math.log10(2000)},ytick={{0,1,2,3}},
yticklabels={{$10^0$,$10^1$,$10^2$,$10^3$}},
yticklabel style={{font=\fontsize{{7.5}}{{8}}\selectfont}},
ymajorgrids=true,grid style={{gray!23,line width=0.25pt}},
axis lines=left,axis line style={{line width=0.35pt}},
tick style={{line width=0.3pt}},major tick length=1.5pt,
clip=false,
]
{bars}
{markers}
\end{{axis}}
\node[font=\fontsize{{8}}{{9}}\selectfont,anchor=south,inner sep=0pt] at (3.6525,0.0250) {{TPC-H query}};
\node[rotate=90,font=\fontsize{{8}}{{9}}\selectfont,inner sep=0pt] at (0.055,0.8000) {{Kernel time (ms)}};
{legend_node} {{%
\begin{{tikzpicture}}[x=1in,y=1in]
{comparison_legend(compact=compact)}
\end{{tikzpicture}}}};
\end{{tikzpicture}}
\end{{document}}
"""


def export_pdf(source, output):
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise RuntimeError("pdflatex with PGFPlots, TikZ patterns, and Latin Modern is required.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sf30-operator-kernels-duckdb-") as directory:
        work = Path(directory)
        (work / "figure.tex").write_text(source)
        result = subprocess.run(
            [pdflatex, "-halt-on-error", "-interaction=nonstopmode", "-no-shell-escape", "figure.tex"],
            cwd=work, capture_output=True, text=True, timeout=180,
        )
        if result.returncode or "Overfull" in result.stdout:
            raise RuntimeError("LaTeX rendering failed:\n" + result.stdout[-6000:])
        shutil.copyfile(work / "figure.pdf", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", type=Path, default=PROFILES,
                        help="Directory with the SF30 pooled Nsight captures.")
    parser.add_argument("--duckdb-csv", type=Path, default=DUCKDB_CSV,
                        help="DuckDB CPU queries.csv file.")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE,
                        help="Output PDF path (default: figures/).")
    args = parser.parse_args()
    components, totals = {}, {}
    kernel_count = 0
    with duckdb.connect() as con:
        for (query, mode), run in profile_runs(args.profiles).items():
            selected, records = pooled_repetitions(con, run, mode)
            component, total, count = records[selected]
            key = (30, query, mode)
            components[key], totals[key] = component, total
            kernel_count += count
    marked = marked_queries(totals, load_duckdb_best(args.duckdb_csv))
    print(f"Loaded {len(totals)} pooled traces and {kernel_count} attributed kernel events.")
    print(f"Kernel time exceeds DuckDB for both plotted modes on queries {marked}.")
    print(f"Saved {export_pdf(make_figure_source(components, totals, marked), args.output)}")


if __name__ == "__main__":
    main()
