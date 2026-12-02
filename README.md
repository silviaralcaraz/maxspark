# MaxSpark

Artifacts of the paper "Not Only Big Memory GPUs: Efficient Data Analytics on Resource-Constrained GPUs".

## Clone the repository

Clone this repository together with its code submodules:

```bash
git clone --recurse-submodules https://github.com/silviaralcaraz/maxspark.git
cd maxspark
```

Initialize the submodules from the repository root:

```bash
git submodule update --init --recursive
```

The `maximus` submodule is pinned to commit
[`a4e4eab90652cf95cfb1a0b8e5ee306780495dcb`](https://gitlab.inf.ethz.ch/PUB-SYSTEMS/eth-dataprocessing/Maximus/-/tree/a4e4eab90652cf95cfb1a0b8e5ee306780495dcb),
the revision used for the paper's experiments.

The `spark-mem-microbench` submodule tracks the
[`vldb2027` branch](https://github.com/silviaralcaraz/spark-mem-microbench/tree/vldb2027).
Git initially checks out the commit recorded in this artifact repository. To get
the latest version of `vldb2027`, run the following command after cloning and
whenever you want to update the microbenchmark code:

```bash
git submodule update --init --remote spark-mem-microbench
```

This updates only `spark-mem-microbench`. Maximus stays at its pinned revision.

## Structure of the Artifacts

- `spark-mem-microbench` provides the microbenchmark source code and campaign scripts for measuring memory allocation, sequential and random GPU access, and explicit CPU–GPU copies.
- `maximus` provides the query engine and TPC-H benchmark code used to evaluate GPU memory allocation strategies and collect execution profiles.
- [`duckdb-tpch/`](duckdb-tpch/) contains the benchmark runner and Pixi environment for collecting DuckDB TPC-H CPU measurements.
- [`data/`](data/) contains [spark-data.zip](data/spark-data.zip), which packages the microbenchmark measurements, Maximus TPC-H results, and DuckDB CPU timings used to reproduce the paper figures. See the [dataset descriptions](data/README.md).
- [`plot-generators/`](plot-generators/) contains the Python scripts and [instructions](plot-generators/README.md) for generating the figures from the bundled measurements.
- [`figures/`](figures/) contains the PDF figures used in the paper, which can be reproduced with the plotting scripts and provided data.

From the repository root, extract the datasets before generating figures.

```sh
unzip data/spark-data.zip -d data
```

## Reproduce the Experiments

The following instructions describe how to reproduce our experiments. To obtain comparable results, use an NVIDIA DGX Spark* with the configuration described in the paper. 
The explicit-copy comparison included in the microbenchmarks also requires a PCIe-based system with an NVIDIA L4 GPU.
*Access to a DGX Spark can be provided to artifact evaluators under request. If access cannot be arranged, the authors compromise to work with the evaluators to find an alternative way to demonstrate successful execution of the artifacts.

### Microbenchmarks 

Check in `spark-mem-microbench` how to compile the code. Then execute:

- GPU sequential read/write
   ```bash
   MODES=single_device CAMPAIGN_NAME=gpu-shuffle_4KiB-32GiB \
   DEVICE=gpu ALLOCATOR=all ACCESS_PATTERN=sequential ACCESS_OP=read,write \
   TOUCH=all MANAGED_POLICY=no_prefetch \
   WARMUP=1 REPETITIONS=5 RANDOM_SEED=12345 ACCESS_REPEATS=1 LARGE_ONLY=0 \
   SIZE=4KiB,64KiB,1MiB,16MiB,24MiB,256MiB,1GiB,2GiB,4GiB,8GiB,16GiB,32GiB \
   ./scripts/run_campaigns.sh
   ```

- GPU random pointer-chase, 128 MiB–32 GiB
   ```bash
   MODES=single_device CAMPAIGN_NAME=gpu-pointer-chase_128MiB-32GiB \
   DEVICE=gpu ALLOCATOR=all ACCESS_PATTERN=random ACCESS_OP=read,write \
   RANDOM_KERNEL=pointer_chase POINTER_CHASE_LAYOUT=global POINTER_CHASE_CHAINS=98304 \
   TOUCH=warm MANAGED_POLICY=no_prefetch WARMUP=1 REPETITIONS=5 \
   RANDOM_SEED=12345 ACCESS_REPEATS=1 LARGE_ONLY=0 \
   SIZE=128MiB,256MiB,512MiB,1GiB,2GiB,4GiB,8GiB,16GiB,32GiB \
   ./scripts/run_campaigns.sh
   ```

- Explicit-copy experiments (executed on a PCIe-based system with a L4 and on NVIDIA DGX Spark)
   ```bash
   # DGX Spark
   MODES=explicit_copy CAMPAIGN_NAME=explicit-copy_20threads \
   CPU_THREADS=20 OMP_DYNAMIC=FALSE \
   COPY_DIRECTION=h2d,d2h,roundtrip COPY_BUFFER_MODE=all \
   WARMUP=5 REPETITIONS=10 RANDOM_SEED=12345 ACCESS_REPEATS=1 LARGE_ONLY=0 \
   SIZE=4KiB,64KiB,1MiB,16MiB,24MiB,256MiB,1GiB,2GiB,4GiB,8GiB,16GiB \
   ./scripts/run_campaigns.sh

   # L4 system
   MODES=explicit_copy \
   COPY_DIRECTION=h2d,d2h \
   COPY_BUFFER_MODE=all \
   SIZE=4KiB,64KiB,1MiB,16MiB,24MiB,256MiB,1GiB,2GiB,4GiB,8GiB,16GiB \
   WARMUP=5 \
   REPETITIONS=10 \
   RANDOM_SEED=12345 \
   LARGE_ONLY=0 \
   CAMPAIGN_NAME=explicit-copy-l4 \
   CPU_THREADS=20 \
   OMP_DYNAMIC=FALSE \
   MPLBACKEND=Agg \
   numactl --cpunodebind=0 --membind=0 \
   bash scripts/run_campaigns.sh
   ```

### TPC-H Study

#### Maximus

Check in `maximus` how to compile the code and generate the TPC-H data. Then, execute:

```bash
# Memory pool results 

## Normal execution (only caliper active)
python3 ../tpch-scripts/tpch.py ../results/spark-caliper-pool -bs default -sf 30 -r 5 -s 5 --datasets-path ../tests/tpch --preset gpu -sam cudaMalloc,cudaMallocManaged

## Execution with profilers (NSYS + NCU)
python3 ../tpch-scripts/tpch.py ../results/spark-profilers-pool -bs nsys,ncu,ncu_roofline -sf 30 -r 5 -s 1 --datasets-path ../tests/tpch --preset gpu -sam cudaMalloc,cudaMallocManaged


# Direct mode results

## SF30
python3 ../tpch-scripts/tpch.py ../spark-results/ -sf 30 -s 3 -sam cudaMalloc,cudaMallocManaged,cudaMallocManagedMemset

## SF100
python3 ../tpch-scripts/tpch.py ../spark-results/ -sf 100 -bs default,nsys -s 3 -sam cudaMalloc,cudaMallocManaged,cudaMallocManagedMemset
```

The Maximus profiling traces were preprocessed with Valk using its
`arxiv-artifact` branch. Follow the repository's `valk-pipeline` instructions
to convert raw measurements into a unified dataset.
[Valk preprocessing instructions](https://github.com/SvenHepkema/Valk/tree/arxiv-artifact).

#### DuckDB

See the [DuckDB TPC-H benchmark instructions](duckdb-tpch/README.md).
