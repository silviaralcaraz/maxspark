# Reproduce the DuckDB CPU TPC-H SF30 benchmark

This package reproduces the benchmark configuration used for the measurements in [data/duckdb-data/](../data/duckdb-data/) on the CPU of an NVIDIA DGX Spark. The archived run used Linux ARM64, Python 3.12.16, DuckDB 2.0.0, 20 DuckDB threads, and an 80 GB DuckDB memory budget.

## Files included

- `bench_tpch.py`: benchmark runner from the project.
- `pixi.toml` and `pixi.lock`: benchmark environment files.

## Requirements

- DGX Spark Box (the benchmark can work on any Linux ARM64 machine, `aarch64`, but the DGX Spark is necessary for achieving similar results).
- Pixi with support for the included version 7 lockfile. See the [Pixi installation guide](https://pixi.sh/latest/installation/).
- Internet access on first use if the Pixi packages or DuckDB `tpch` extension are missing from their local caches.

## Execution

From the repository root, enter the benchmark folder.

```bash
cd duckdb-tpch
```

Optionally verify the setup with a small run:

   ```bash
   pixi run --locked bench --sf 0.01 --repeats 1
   ```

Run the full SF30 benchmark:

   ```bash
   pixi run --locked bench --sf 30 --threads 20 --repeats 5 --memory-limit 80GB
   ```

   These are the defaults, so `pixi run --locked bench` runs the same configuration. DuckDB generates the tables in memory, with disk spilling disabled, then runs Q1–Q22 sequentially once to warm up and five times to measure. The query timer includes SQL execution and fetching all rows into Python. Data generation and the warmup are outside the measured runs.

## Check the output

The script prints the new output path, `results/spark_cpu_duckdb_sf30_DD-MM-YYYY_HH-MM/`, with the timestamp in UTC. Use `--output /path/to/results` to use a different output directory. 

*If the same SF30 run already started in that directory this minute, wait until the next minute or choose another output directory.

**Output files**
- `queries.csv` has 110 measured rows plus a header, with repetition, query number, elapsed seconds, and returned row count.
- `summary.json` records the software versions, settings, query and suite medians, peak RSS, and changes in the system swap counters.
