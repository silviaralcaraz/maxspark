"""Plot kernel and copy-direction shares of Maximus executor time."""

import argparse
import json
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
PROFILES = ANALYSIS / 'data' / 'maximus-data' / 'spark-profilers-pool'
OUTPUT = ANALYSIS / 'figures'
NAME = 'tpch_sf30_maximus_executor_kernel_copy_shares_pool'
MODES = ('cudaMalloc', 'cudaMallocManaged')
HOST_MEMCPY = 'cudaMemcpyAsync'
HOST_SYNC = 'Synchronization'
COMPONENTS = ('Kernels', 'H2D', 'D2H', 'D2D', 'Other copies', HOST_MEMCPY, HOST_SYNC, 'Other')
# Explicit Other intervals are GPU memsets. They take priority over host API calls.
ACTIVITY_PRIORITY = ('Kernels', 'H2D', 'D2H', 'D2D', 'Other copies', 'Other',
                     HOST_SYNC, HOST_MEMCPY)
COLORS = {
    'Kernels': '#4477AA',
    'H2D': '#EE9944',
    'D2H': '#66BBAA',
    'D2D': '#AA6699',
    'Other copies': '#997700',
    HOST_MEMCPY: '#88CCEE',
    HOST_SYNC: '#DDCC77',
    'Other': '#D0D0D0',
}
COPY_COMPONENT = {
    1: 'H2D', 11: 'H2D',
    2: 'D2H', 12: 'D2H',
    8: 'D2D', 13: 'D2D',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_parquet(con, path, columns):
    if not path.exists():
        return []
    return con.read_parquet(str(path)).select(columns).fetchall()


def interval_shares(interval_start, interval_end, spans):
    """Partition one executor interval, counting overlapping activity once."""
    events = [(interval_start, None, 0), (interval_end, None, 0)]
    for start, end, component in spans:
        start, end = max(start, interval_start), min(end, interval_end)
        if start < end:
            events.append((start, component, 1))
            events.append((end, component, -1))
    events.sort(key=lambda event: (event[0], event[2]))
    active = {component: 0 for component in COMPONENTS}
    duration = {component: 0 for component in COMPONENTS}
    previous = interval_start
    for timestamp, component, change in events:
        if timestamp > previous:
            current = next((name for name in ACTIVITY_PRIORITY if active[name]), 'Other')
            duration[current] += timestamp - previous
            previous = timestamp
        if component is not None:
            active[component] += change
            require(active[component] >= 0, 'Invalid activity interval ordering')
    require(previous == interval_end, 'Executor interval was not fully partitioned')
    require(sum(duration.values()) == interval_end - interval_start,
            'Activity components do not sum to executor time')
    return duration


def profile_runs(profiles):
    runs = {}
    for run in sorted(profiles.glob('benchmark_tpch_nsys_*')):
        metadata = json.loads((run / 'benchmark-metadata.json').read_text())
        mode = metadata['allocation_mode']
        if mode not in MODES:
            continue
        query = metadata['query']
        require(metadata['profiler'] == 'nsys' and metadata['sf'] == 30
                and metadata['preset'] == 'gpu' and metadata['repetitions'] == 5,
                f'Unexpected source run: {run}')
        key = (query, mode)
        require(key not in runs, f'Duplicate Nsight profile for Q{query} {mode}')
        runs[key] = run
    expected = {(query, mode) for query in range(1, 23) for mode in MODES}
    require(runs.keys() == expected,
            f'Expected one SF30 Nsight profile per query and allocator under {profiles}')
    return runs


def select_repetition(nvtx, run):
    ranges = {}
    for start, end, text, tid in nvtx:
        if text in ('Repetition_1', 'Repetition_2', 'Repetition_3', 'Repetition_4'):
            rep_id = int(text.rsplit('_', 1)[1])
            require(rep_id not in ranges and end is not None and start < end,
                    f'Unexpected repetition range: {run} rep {rep_id}')
            ranges[rep_id] = (start, end, tid)
    require(ranges.keys() == {1, 2, 3, 4}, f'Missing warm repetition ranges: {run}')
    return min(ranges.items(), key=lambda item: (item[1][1] - item[1][0], item[0]))


def extract(profiles):
    import duckdb

    runs = profile_runs(profiles)
    with duckdb.connect() as con:
        return {(query, mode): extract_run(con, query, mode, run)
                for (query, mode), run in runs.items()}


def extract_run(con, query, mode, run):
    log_path = run / 'benchmark-log.json'
    config_path = run / 'instrumentation.log'
    status = json.loads(log_path.read_text())['log'][-1]['status']
    require(status == 'SUCCESS', f'Unsuccessful source run: {run}')
    configs = [row['config'] for line in config_path.read_text().splitlines()
               if line.startswith('{') and 'config' in (row := json.loads(line))]
    require(len(configs) == 1 and configs[0]['rmm_pool_mode'] == 'pool'
            and configs[0]['rmm_allocation_type'] == mode,
            f'Unexpected allocation configuration: {run}')
    trace = run / 'profile_pqtdir'
    nvtx_path = trace / 'NVTX_EVENTS.parquet'
    kernel_path = trace / 'CUPTI_ACTIVITY_KIND_KERNEL.parquet'
    memcpy_path = trace / 'CUPTI_ACTIVITY_KIND_MEMCPY.parquet'
    memset_path = trace / 'CUPTI_ACTIVITY_KIND_MEMSET.parquet'
    runtime_path = trace / 'CUPTI_ACTIVITY_KIND_RUNTIME.parquet'
    strings_path = trace / 'StringIds.parquet'
    for path in (nvtx_path, kernel_path, memcpy_path, runtime_path, strings_path):
        require(path.exists(), f'Missing required Nsight event table: {path}')

    nvtx = read_parquet(con, nvtx_path, 'start,"end",text,globalTid')
    rep_id, (rep_start, rep_end, tid) = select_repetition(nvtx, run)
    exec_matches = [(start, end) for start, end, text, event_tid in nvtx
                    if text == 'Executor::execute' and event_tid == tid
                    and rep_start <= start < end <= rep_end]
    require(len(exec_matches) == 1, f'Expected one executor range: {run} rep {rep_id}')
    exec_start, exec_end = exec_matches[0]

    spans = []
    for start, end in read_parquet(con, kernel_path, 'start,"end"'):
        if start < exec_end and end > exec_start:
            require(exec_start <= start < end <= exec_end,
                    f'Kernel crosses executor boundary: {run}')
            spans.append((start, end, 'Kernels'))

    copies = read_parquet(con, memcpy_path, 'start,"end",copyKind')
    for start, end, copy_kind in copies:
        if start < exec_end and end > exec_start:
            require(exec_start <= start < end <= exec_end,
                    f'Copy crosses executor boundary: {run}')
            spans.append((start, end, COPY_COMPONENT.get(copy_kind, 'Other copies')))

    memsets = read_parquet(con, memset_path, 'start,"end"')
    for start, end in memsets:
        if start < exec_end and end > exec_start:
            require(exec_start <= start < end <= exec_end,
                    f'Memset crosses executor boundary: {run}')
            spans.append((start, end, 'Other'))

    host_api_components = {}
    for name_id, name in read_parquet(con, strings_path, 'id,value'):
        if not name:
            continue
        api = name.split('_', 1)[0]
        if api == HOST_MEMCPY:
            host_api_components[name_id] = HOST_MEMCPY
        elif api.startswith('cu') and api.endswith('Synchronize'):
            host_api_components[name_id] = HOST_SYNC
    for start, end, api_tid, name_id in read_parquet(
            con, runtime_path, 'start,"end",globalTid,nameId'):
        component = host_api_components.get(name_id)
        if api_tid == tid and component and start < exec_end and end > exec_start:
            spans.append((start, end, component))

    duration_ns = interval_shares(exec_start, exec_end, spans)
    shares = {name: value / (exec_end - exec_start) for name, value in duration_ns.items()}
    return {
        'repetition_zero_based': rep_id,
        'duration_ms': {name: value / 1e6 for name, value in duration_ns.items()},
        'share_percent': {name: value * 100 for name, value in shares.items()},
    }


def render(records, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np

    with plt.rc_context({
        'font.family': 'cmr10', 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
        'font.size': 7.5, 'legend.fontsize': 7, 'axes.linewidth': 0.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.size': 2, 'ytick.major.size': 2,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.pad': 2, 'ytick.major.pad': 2, 'hatch.linewidth': 0.3,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    }):
        fig, ax = plt.subplots(figsize=(8.2, 1.65))
        x = np.arange(1, 23)
        bar_width = 0.40
        hatches = ('///', '..')
        shown_components = [name for name in COMPONENTS if name != 'Other copies'
                            or any(row['duration_ms'][name] > 0 for row in records.values())]
        for offset, mode, hatch in zip((-bar_width / 2, bar_width / 2), MODES, hatches):
            bottom = np.zeros(len(x))
            for component in shown_components:
                heights = np.array([records[q, mode]['share_percent'][component] for q in x])
                ax.bar(x + offset, heights, width=bar_width, bottom=bottom,
                       color=COLORS[component], edgecolor='black', linewidth=0,
                       hatch=hatch, zorder=2)
                bottom += heights
            ax.bar(x + offset, bottom, width=bar_width, facecolor='none', edgecolor='black',
                   linewidth=0.25, zorder=2)
            require(np.allclose(bottom, 100, rtol=0, atol=1e-9),
                    f'{mode} bars do not sum to 100%')

        ax.set(xlim=(0.5, 22.5), ylim=(0, 100), xlabel='TPC-H query (SF30)',
               ylabel='Executor time (%)')
        ax.set_xticks(x, [str(q) for q in x], rotation=45, ha='right', rotation_mode='anchor')
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.xaxis.labelpad = 2
        ax.yaxis.labelpad = 2
        ax.grid(axis='y', color='0.88', linewidth=0.4)
        ax.set_axisbelow(True)

        components = [Patch(facecolor=COLORS[name], edgecolor='black', linewidth=0.25,
                            label=f'{name} (host)' if name in (HOST_MEMCPY, HOST_SYNC) else name)
                      for name in shown_components]
        allocators = [Patch(facecolor='white', edgecolor='black', linewidth=0.25,
                            hatch=hatch, label=mode) for mode, hatch in zip(MODES, hatches)]
        legend = fig.legend(handles=components + allocators,
                            ncol=len(components) + len(allocators), loc='upper center',
                            bbox_to_anchor=(0.5, 0.99), borderaxespad=0, frameon=False,
                            handletextpad=0.35, columnspacing=0.9)
        fig.subplots_adjust(left=0.07, right=0.996, bottom=0.23, top=0.86)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        legend_bottom = legend.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y0
        pad_x = 2 / (72 * fig.get_figwidth())
        pad_y = 2 / (72 * fig.get_figheight())
        fig.subplots_adjust(left=fig.subplotpars.left + pad_x - bounds.x0,
                            right=1 - pad_x,
                            bottom=fig.subplotpars.bottom + pad_y - bounds.y0,
                            top=legend_bottom - 2 * pad_y)

        path = output / f'{NAME}.pdf'
        fig.savefig(path, dpi=300)
        plt.close(fig)
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', type=Path, default=PROFILES,
                        help='Directory with the SF30 pooled Nsight captures')
    parser.add_argument('--output', type=Path, default=OUTPUT,
                        help='Directory for the generated PDF')
    args = parser.parse_args()
    records = extract(args.profiles)
    args.output.mkdir(parents=True, exist_ok=True)
    path = render(records, args.output)
    print(f'Validated {len(records)} executor intervals and wrote {path}')


if __name__ == '__main__':
    main()
