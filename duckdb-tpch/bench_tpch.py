"""Measure warm, sequential TPC-H query latency on CPU-resident tables."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import resource
import statistics
import time

import duckdb


def swap_counters():
    values = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    return {key: int(values[key]) for key in ('pswpin', 'pswpout')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sf', type=float, default=30)
    parser.add_argument('--threads', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--memory-limit', default='80GB')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    if args.sf <= 0 or args.threads <= 0 or args.repeats <= 0:
        parser.error('sf, threads, and repeats must be positive')

    timestamp = datetime.now(timezone.utc).strftime('%d-%m-%Y_%H-%M')
    run_dir = args.output / f'spark_cpu_duckdb_sf{args.sf:g}_{timestamp}'
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error(f'output folder already exists: {run_dir}; '
                     'wait until the next minute or choose another --output directory')
    con = duckdb.connect(':memory:')
    con.execute(f'SET threads = {args.threads}')
    con.execute('SET memory_limit = ?', [args.memory_limit])
    con.execute("SET temp_directory = ''")
    con.execute('PRAGMA disable_profiling')
    con.execute('SET enable_progress_bar = false')
    con.execute('INSTALL tpch')
    con.execute('LOAD tpch')
    print(f'DuckDB {duckdb.__version__}: SF{args.sf:g}, {args.threads} threads, '
          'uncompressed in-memory tables, spilling disabled', flush=True)

    print('Generating tables (outside query timing)...', flush=True)
    start = time.perf_counter()
    con.execute(f'CALL dbgen(sf = {args.sf})')
    generation_seconds = time.perf_counter() - start
    print(f'Generation: {generation_seconds:.3f} s', flush=True)
    queries = con.execute(
        'SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr'
    ).fetchall()

    print('Warming up Q1–Q22 (outside measured repetitions)...', flush=True)
    for nr, sql in queries:
        start = time.perf_counter()
        con.execute(sql).fetchall()
        print(f'  Q{nr:02d}: {time.perf_counter() - start:.3f} s', flush=True)

    samples = {nr: [] for nr, _ in queries}
    suite_times = []
    swap_before = swap_counters()
    with (run_dir / 'queries.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['repeat', 'query', 'seconds', 'result_rows'])
        for repeat in range(1, args.repeats + 1):
            round_rows = []
            suite_start = time.perf_counter()
            for nr, sql in queries:
                start = time.perf_counter()
                result = con.execute(sql).fetchall()
                elapsed = time.perf_counter() - start
                samples[nr].append(elapsed)
                round_rows.append((repeat, nr, elapsed, len(result)))
            suite_seconds = time.perf_counter() - suite_start
            suite_times.append(suite_seconds)
            writer.writerows([f'{v:.4f}' if isinstance(v, float) else v for v in row] for row in round_rows)
            stream.flush()
            print(f'Round {repeat}: Q1–Q22 = {suite_seconds:.3f} s', flush=True)
    swap_after = swap_counters()
    swap_delta = {key: swap_after[key] - swap_before[key] for key in swap_before}
    summary = {
        'duckdb_version': duckdb.__version__,
        'python_version': platform.python_version(),
        'platform': platform.platform(),
        'cpu_affinity': sorted(__import__('os').sched_getaffinity(0)),
        'scale_factor': args.sf,
        'threads': args.threads,
        'storage': 'uncompressed in-memory',
        'memory_limit': args.memory_limit,
        'duckdb_spilling': False,
        'warmup_suites': 1,
        'repeats': args.repeats,
        'generation_seconds': generation_seconds,
        'suite_seconds': suite_times,
        'suite_median_seconds': statistics.median(suite_times),
        'per_query_median_seconds': {nr: statistics.median(v) for nr, v in samples.items()},
        'process_peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        'system_swap_page_delta_during_measurement': swap_delta,
        'timing': 'SQL execute plus fetchall; suite also includes Python loop overhead; '
                  'excludes generation, warmup, CSV writes, and console output',
    }
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    con.close()
    print(f"Median Q1–Q22: {summary['suite_median_seconds']:.3f} s")
    print(f"Peak process RSS: {summary['process_peak_rss_gib']:.2f} GiB")
    if any(swap_delta.values()):
        print(f'WARNING: system swap activity during measurements: {swap_delta}. '
              'Check for swapping before treating this as RAM-only performance.')
    print(f'Results: {run_dir}')


if __name__ == '__main__':
    main()
