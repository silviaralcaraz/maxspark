# Data

Measurements used by the paper's figure generators.

Extract [spark-data.zip](spark-data.zip) from the repository root before generating the figures.

```sh
unzip data/spark-data.zip -d data
```

This creates `data/duckdb-data/`, `data/maximus-data/`, and
`data/microbenchs-data/` with the directory structure expected by the generators.

| Folder | Data |
| --- | --- |
| [`duckdb-data/`](duckdb-data/) | `queries.csv` records five SF30 DuckDB CPU measurements per query. `summary.json` records the run configuration. Used for latency and operator comparisons. |
| [`maximus-data/cost-model/`](maximus-data/cost-model/) | `break_even.csv` contains the prepared SF30 and SF100 reuse thresholds used by the cost-model plots. |
| [`maximus-data/processed-spark-direct-mem-sf30-sf100/`](maximus-data/processed-spark-direct-mem-sf30-sf100/) | `kernels.parquet` contains GPU kernel timings and counters. `nsys_operators.parquet` contains operator spans. Used for summed kernel times and the original operator breakdown. |
| [`maximus-data/spark-caliper-pool/`](maximus-data/spark-caliper-pool/) | Timings, instrumentation, status, metadata, and stdout from 220 pooled `cudaMalloc` and `cudaMallocManaged` runs used for Maximus SF30 GPU latency measurements. |
| [`maximus-data/spark-profilers-pool/`](maximus-data/spark-profilers-pool/) | Nsight event tables exported as Parquet, with instrumentation and run metadata from 44 SF30 runs. Used for the executor breakdown and operator comparison with DuckDB. |
| [`microbenchs-data/explicit-copy-spark/`](microbenchs-data/explicit-copy-spark/) | DGX Spark copy measurements in `explicit_copy/spark_cuda_memory_bench.csv`, with `metadata.txt`. Covers cold, pre-touch, and pinned buffers, with ten measurements per case after five warmups. |
| [`microbenchs-data/explicit-copy-l4/`](microbenchs-data/explicit-copy-l4/) | NVIDIA L4 copy measurements and metadata with the same buffer modes and repetition counts. The plot shows median L4 time divided by median Spark time for H2D and D2H copies. |
| [`microbenchs-data/single-device-gpu_until_32GiB/`](microbenchs-data/single-device-gpu_until_32GiB/) | Merged raw measurements, metadata, and `single_device/summary_memory_bench.csv`. The sequential bandwidth and allocation/deallocation plots use medians of five measurements for five allocators at sizes from 1 to 32 GiB. |
| [`microbenchs-data/single-device-gpu-pointer-chase_128MiB-32GiB/`](microbenchs-data/single-device-gpu-pointer-chase_128MiB-32GiB/) | Raw and summarized random GPU read/write measurements. The plot reads `single_device/spark_cuda_memory_bench.csv` and uses five successful measurements per point with 98,304 chains, warm initialization, and no prefetch, from 128 MiB to 32 GiB. |
