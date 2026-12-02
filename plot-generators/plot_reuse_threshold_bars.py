#!/usr/bin/env python3
"""Generate the compact SF30 and SF100 allocator reuse figures for the paper.

Run from the repository root with pixi run --locked plot-cost-model-per-query.
Requires pdflatex with PGFPlots, TikZ patterns, and Latin Modern.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path


ANALYSIS = Path(__file__).resolve().parents[1]
INPUT = ANALYSIS / "data" / "maximus-data" / "cost-model" / "break_even.csv"
OUTPUT_DIR = ANALYSIS / "figures"
TOLERANCE = 0.01


def make_source(rows, show_legend=True, legend_columns=1, compact=False, sf=None):
    ticks = ",".join(str(q) for q in range(1, 23))
    labels = ",".join(str(q) if compact else f"Q{q}" for q in range(1, 23))
    tex = r"""\documentclass[border=3pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{pgfplots}
\usetikzlibrary{patterns}
\pgfplotsset{compat=1.18}
\definecolor{deviceblue}{HTML}{0072B2}
\definecolor{managedorange}{HTML}{D55E00}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
width=3.45in,height=2.65in,
xmin=0.3,xmax=22.7,ymode=log,ymin=1,ymax=100,
ytick={1,10,100},
font=\small,tick label style={font=\scriptsize},
axis lines=left,axis line style={line width=0.4pt},
ymajorgrids=true,grid style={gray!25,line width=0.3pt},
xticklabel style={rotate=60,anchor=east,font=\tiny},
xlabel={TPC-H query},ylabel={Num. of Reuses $R$ (log scale)},
legend style={at={(0.5,1.05)},anchor=south,draw=black,fill=white,
font=\fontsize{6}{7.2}\selectfont,inner sep=2.5pt,row sep=1pt},
legend cell align=left,
"""
    tex += f"xtick={{{ticks}}},xticklabels={{{labels}}}]\n"
    for row in rows:
        q, r = row["query"], row["R"]
        if r is not None and r > 1:
            # Explicit rectangles start at R=1; zero is undefined on a log axis.
            tex += (r"\addplot[draw=deviceblue,line width=0.4pt,fill=deviceblue!15,"
                    r"forget plot] coordinates {"
                    + f"({q-.30:.2f},1) ({q+.30:.2f},1) "
                    + f"({q+.30:.2f},{r:.12g}) ({q-.30:.2f},{r:.12g})"
                    + r"} \closedcycle;" + "\n")
            tex += (r"\addplot[draw=none,pattern=north east lines,"
                    r"pattern color=deviceblue!65,forget plot] coordinates {"
                    + f"({q-.30:.2f},1) ({q+.30:.2f},1) "
                    + f"({q+.30:.2f},{r:.12g}) ({q-.30:.2f},{r:.12g})"
                    + r"} \closedcycle;" + "\n")
        elif r is not None and r < 1:
            tex += (r"\node[anchor=south,inner sep=0pt,outer sep=0pt,text=deviceblue,"
                    r"font=\fontsize{7}{8}\selectfont\bfseries] at "
                    + f"(axis cs:{q},1.07)" + r" {D};" + "\n")
            if compact:
                annotation = r"\approx" if abs(row["penalty"]) < TOLERANCE else "+"
                tex += (r"\node[anchor=south,inner sep=0pt,outer sep=0pt,text=deviceblue,"
                        r"font=\fontsize{6}{7}\selectfont,yshift=7pt] at "
                        + f"(axis cs:{q},1.07)" + " {$" + annotation + "$};\n")

        elif r is not None:
            # Exact equality at R=1 does not imply a strict device win at first use.
            tex += (r"\node[anchor=south,inner sep=0pt,text=deviceblue,font=\scriptsize]"
                    + f" at (axis cs:{q},1.07)" + r" {$=$};" + "\n")
        else:
            annotation = r"\approx" if abs(row["penalty"]) < TOLERANCE else "+"
            tex += (r"\node[anchor=south,inner sep=0pt,outer sep=0pt,text=managedorange,"
                    r"font=\fontsize{7}{8}\selectfont\bfseries] at "
                    + f"(axis cs:{q},1.07)" + r" {M};" + "\n")
            tex += (r"\node[anchor=south,inner sep=0pt,outer sep=0pt,text=managedorange,"
                    r"font=\fontsize{6}{7}\selectfont,yshift=7pt] at "
                    + f"(axis cs:{q},1.07)" + " {$" + annotation + "$};\n")
    tex += r"""\addlegendimage{area legend,draw=deviceblue,fill=deviceblue!15,
pattern=north east lines,pattern color=deviceblue!65}
\addlegendentry{Reuse threshold for \texttt{cudaMalloc} ($R^*>1$)}
\addlegendimage{legend image code/.code={
\path[draw=none] (0cm,-0.13cm) rectangle (0.6cm,0.13cm);
\node[anchor=center,inner sep=0pt,text=deviceblue,font=\bfseries] at (0.3cm,0cm) {D};}}
\addlegendentry{\texttt{cudaMalloc} preferred from first use}
\addlegendimage{legend image code/.code={
\path[draw=none] (0cm,-0.13cm) rectangle (0.6cm,0.13cm);
\node[anchor=center,inner sep=0pt,text=managedorange,font=\bfseries] at (0.3cm,-0.04cm) {M};
\node[anchor=center,inner sep=0pt,text=managedorange,font=\tiny] at (0.3cm,0.13cm) {$\approx$};}}
\addlegendentry{Copy not amortized; similar kernel times}
\addlegendimage{legend image code/.code={
\path[draw=none] (0cm,-0.13cm) rectangle (0.6cm,0.13cm);
\node[anchor=center,inner sep=0pt,text=managedorange,font=\bfseries] at (0.3cm,-0.04cm) {M};
\node[anchor=center,inner sep=0pt,text=managedorange,font=\tiny] at (0.3cm,0.13cm) {$+$};}}
\addlegendentry{Copy not amortized; managed advantage}
\end{axis}
\end{tikzpicture}
\end{document}
"""
    if not show_legend or legend_columns == 2:
        start = tex.index(r"\addlegendimage")
        end = tex.index(r"\end{axis}", start)
        tex = tex[:start] + tex[end:]
    if show_legend and legend_columns == 2:
        # Measure the axes including the Y label, then span exactly that width.
        tex = tex.replace(r"\begin{document}",
                          r"\newlength{\LegendWidth}" + "\n" + r"\begin{document}")
        legend = r"""
\pgfextractx{\LegendWidth}{\pgfpointdiff
{\pgfpointanchor{current bounding box}{south west}}
{\pgfpointanchor{current bounding box}{north east}}}
\node[anchor=south west,draw=black,fill=white,inner sep=3pt,outer sep=0pt,
font=\fontsize{5.6}{6.8}\selectfont]
at ([yshift=6pt]current bounding box.north west) {%
\renewcommand{\arraystretch}{1.1}%
\begin{tabular*}{\dimexpr\LegendWidth-6.4pt\relax}{@{\extracolsep{\fill}}l@{\hspace{2pt}}l@{}}
\makebox[12pt][c]{\tikz[baseline=-0.5ex]\draw[deviceblue,fill=deviceblue!15,
pattern=north east lines,pattern color=deviceblue!65] (0,0) rectangle (0.16,0.10);}
Reuse threshold ($R^*>1$)
&
\makebox[12pt][c]{\color{managedorange}\shortstack{$\approx$\\[-2pt]\textbf{M}}}
Copy not amortized; similar kernel times
\\[1pt]
\makebox[12pt][c]{\textcolor{deviceblue}{\textbf{D}}}
Device wins at first use
&
\makebox[12pt][c]{\color{managedorange}\shortstack{$+$\\[-2pt]\textbf{M}}}
Copy not amortized; managed advantage
\end{tabular*}};
"""
        tex = tex.replace(r"\end{tikzpicture}", legend + r"\end{tikzpicture}")
    if compact:
        if show_legend and legend_columns == 2:
            start = tex.index(r"\pgfextractx")
            end = tex.index(r"\end{tikzpicture}", start)
            tex = tex[:start] + '\\pgfextractx{\\LegendWidth}{\\pgfpointdiff\n{\\pgfpointanchor{current bounding box}{south west}}\n{\\pgfpointanchor{current bounding box}{north east}}}\n\\node[anchor=south west,draw=black,fill=white,inner sep=3pt,outer sep=0pt,\nfont=\\fontsize{7}{8.4}\\selectfont]\nat ([yshift=3pt]current bounding box.north west) {%\n\\renewcommand{\\arraystretch}{1.05}%\n\\begin{tabular*}{\\dimexpr\\LegendWidth-6.4pt\\relax}{@{\\extracolsep{\\fill}}l@{\\hspace{2pt}}l@{}}\n\\makebox[12pt][c]{\\tikz[baseline=-0.5ex]\\draw[deviceblue,fill=deviceblue!15,\npattern=north east lines,pattern color=deviceblue!65] (0,0) rectangle (0.16,0.10);}\nReuse threshold\n&\n\\makebox[12pt][c]{$\\approx$} Similar kernel times\n\\\\[1pt]\n\\makebox[12pt][c]{\\textcolor{deviceblue}{\\textbf{D}}}\nDevice advantage from first use\n&\n\\makebox[12pt][c]{$+$} Kernel-time advantage\n\\\\[1pt]\n\\makebox[12pt][c]{\\textcolor{managedorange}{\\textbf{M}}}\nCopy not amortized\n&\n\\end{tabular*}};\n' + tex[end:]
        tex = tex.replace("border=3pt", "border=2pt")
        # The longer M definition spans both legend columns.
        tex = tex.replace(
            r"\makebox[12pt][c]{\textcolor{managedorange}{\textbf{M}}}"
            + "\nCopy not amortized\n&\n",
            r"\multicolumn{2}{@{}l@{}}{\makebox[12pt][c]{"
            r"\textcolor{managedorange}{\textbf{M}}}"
            r" Managed preferred (copy not amortized)}" + "\n")
        # Larger legend type with shorter entries preserves a single-column width.
        tex = tex.replace(r"\fontsize{5.6}{6.8}", r"\fontsize{7}{8.4}")
        tex = tex.replace("Reuse threshold ($R^*>1$)", "Threshold ($R^*>1$)")
        tex = tex.replace("Device wins at first use", "Device: first use")
        tex = tex.replace("Copy not amortized; similar kernel times",
                          "No amortization; similar times")
        tex = tex.replace("Copy not amortized; managed advantage",
                          "No amortization; managed advantage")

        tex = tex.replace("width=3.45in,height=2.65in", "width=3.45in,height=1.75in")
        tex = tex.replace(
            r"font=\small,tick label style={font=\scriptsize}",
            r"font=\fontsize{8}{9}\selectfont,tick label style={font=\fontsize{6.5}{7.5}\selectfont}")
        tex = tex.replace(
            r"xticklabel style={rotate=60,anchor=east,font=\tiny}",
            r"xticklabel style={rotate=60,anchor=east,font=\fontsize{6}{7}\selectfont},xticklabel shift=-1pt")
        tex = tex.replace(
            r"xlabel={TPC-H query},ylabel={Num. of Reuses $R$ (log scale)}",
            r"xlabel={TPC-H query (SF=" + str(sf) + r")},ylabel={Reuses $R$ (log scale)}")
        tex = tex.replace("yshift=6pt", "yshift=3pt")
        tex = tex.replace(r"\arraystretch}{1.1}", r"\arraystretch}{1.0}")
    return tex


def load_thresholds(path=INPUT):
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {
                "sf": int(row["sf"]),
                "query": int(row["query"]),
                "R": float(row["break_even_R"]) if row["break_even_R"] else None,
                "penalty": float(row["kernel_penalty_fraction"]),
            }
            for row in csv.DictReader(stream)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT,
                        help="Cost-model break_even.csv file.")
    args = parser.parse_args()
    if shutil.which("pdflatex") is None:
        raise SystemExit("pdflatex with PGFPlots and Latin Modern is required.")
    rows = load_thresholds(args.input)
    with tempfile.TemporaryDirectory(prefix="cost-model-per-query-") as temp_dir:
        build = Path(temp_dir)
        figures = []
        for sf in (30, 100):
            subset = sorted((row for row in rows if row["sf"] == sf), key=lambda row: row["query"])
            if [row["query"] for row in subset] != list(range(1, 23)):
                raise ValueError(f"Expected exactly Q1–Q22 for SF{sf} in {args.input}.")
            source = build / f"cost_model_per_query_bars_sf{sf}.tex"
            source.write_text(
                make_source(subset, show_legend=sf == 30, legend_columns=2, compact=True, sf=sf),
                encoding="utf-8",
            )
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                 "-no-shell-escape", source.name],
                cwd=build, capture_output=True, text=True,
            )
            if result.returncode:
                raise RuntimeError(f"LaTeX failed for SF{sf}:\n{result.stdout[-5000:]}{result.stderr}")
            figures.append(source.with_suffix(".pdf"))

        OUTPUT_DIR.mkdir(exist_ok=True)
        for figure in figures:
            target = OUTPUT_DIR / figure.name
            shutil.copyfile(figure, target)
            print(f"Created {target}")


if __name__ == "__main__":
    main()
