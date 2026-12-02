# Generate figures

The scripts in this folder regenerate the paper figures from the [data provided](../data/README.md). Run the commands below from the repository root, which contains `pixi.toml`. The locked environment supports:

- Linux aarch64
- Apple Silicon macOS

## Requirements

- Install Pixi [Pixi installation guide](https://pixi.prefix.dev/latest/installation/)
   ```bash
   curl -fsSL https://pixi.sh/install.sh | sh
   ```
- Since the figures use LaTeX font, you need to install MacTeX in macOS ([MacTeX](https://ctan.org/pkg/mactex)) or TeX Live in Linux ([TeX Live](https://ctan.org/pkg/texlive)). Make `pdflatex`, `latex`, and `dvipng` available on `PATH`. If you use a minimal TeX installation, include PGFPlots, TikZ with `patterns` and `patterns.meta`, the `standalone` class, Latin Modern, Computer Modern, `type1cm`, and `cm-super` (for `type1ec`). 
   ```bash
   # macOS
   brew install --cask mactex-no-gui
   # Debian-based Linux
   sudo apt update
   sudo apt install texlive-full
   # Check installation:
   command -v pdflatex latex dvipng
   ```

## Run all figures
 
From the repository root, run:

   ```sh
   unzip data/spark-data.zip -d data
   pixi run --locked figures
   ```

   Pixi installs the locked Python environment on the first run. The plots use
   the measurements in `data` and run on the CPU. The command writes 10 PDFs to [`figures/`](../figures/), replacing existing PDFs with matching names. Some scripts also generate auxiliary files.

## Run one task/figure(s)

Run `pixi run --locked TASK` with a task name from the table. Options:

| Task | Output |
| --- | --- |
| `plot-cost-model-per-query` | SF30 and SF100 per-query reuse thresholds |
| `plot-paper-sf30` | SF30 DuckDB CPU versus pooled Maximus GPU latency, with speedups |
| `plot-summed-kernel-time` | Summed SF30 and SF100 kernel times, with allocator speedups |
| `plot-kernel-time-by-operator` | Original SF30 kernel-time breakdown by operator |
| `plot-kernel-time-duckdb` | SF30 operator breakdown with DuckDB comparison crosses |
| `plot-maximus-executor-shares` | SF30 Maximus executor activity breakdown |
| `plot-explicit-copy-panel` | `explicit_copy_spark_l2.pdf` |
| `plot-gpu-microbenchmarks` | `gpu_sequential_bandwidth_and_allocation_times.pdf` |
| `plot-full-buffer-pointer-chase` | `gpu_full_buffer_pointer_chase_128MiB-32GiB_vertical_log.pdf` |

For  separate sequential bandwidth and allocation-time PDFs (as we did in the paper), run:

```sh
pixi run --locked python plot-generators/plot_gpu_microbenchmarks.py --plot-bandwidth --plot-allocation-times
```

## Generator options

All generators use the repository's `data/` directory by default. Custom
inputs must have the same columns and directory structure as the bundled
measurements. Input and output paths below are relative to the repository
root.

Append options to an individual Pixi task to modify the default ones. Each generator also accepts `-h` or `--help`. View a script's help to see all the available options through
Python in the Pixi environment.
