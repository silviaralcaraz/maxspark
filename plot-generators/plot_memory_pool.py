"""Plot SF30 DuckDB CPU and Maximus GPU pool timings from archived runs."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter
import numpy as np

ANALYSIS = Path(__file__).resolve().parents[1]
ROOT = ANALYSIS
DATA = ANALYSIS / "data"
MAXIMUS_DATA = DATA / "maximus-data"

ENGINES = ('duckdb_2_0_0_cpu', 'maximus_gpu')
LABELS = ('DuckDB 2.0.0 (CPU)', 'Maximus (GPU, cudaMalloc pool)')
COLORS = ('#56B4E9', '#D55E00')



def source_path(path):
    """Record input paths relative to the repository, including external inputs."""
    return Path(os.path.relpath(Path(path).resolve(), ROOT)).as_posix()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'axes.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.size': 2, 'ytick.major.size': 2,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'pdf.compression': 9,
    })


def decorate(ax):
    ax.set_xlim(0.4, 22.6)
    ax.set_xticks(range(1, 23), [str(q) for q in range(1, 23)])
    ax.set_yscale('log')
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis='y', which='major', color='0.88', linewidth=0.4)
    ax.set_axisbelow(True)


def save(fig, output, name):
    # Fixed canvas dimensions make placement in LaTeX predictable; no extra title.
    for ax in fig.axes:
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_horizontalalignment('right')
            label.set_rotation_mode('anchor')
    fig.savefig(output / f'{name}.pdf', facecolor='white')
    plt.close(fig)


def read_duckdb2(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    if summary['scale_factor'] != 30 or summary['duckdb_version'] != '2.0.0':
        raise ValueError(f'Expected DuckDB 2.0.0 SF30: {folder}')
    values = defaultdict(list)
    seen = set()
    path = folder / 'queries.csv'
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            q, repeat = int(row['query']), int(row['repeat'])
            if q not in range(1, 23) or repeat not in range(1, summary['repeats'] + 1) or (q, repeat) in seen:
                raise ValueError(f'Unexpected or duplicate DuckDB timing: {row}')
            seen.add((q, repeat))
            values[q].append(float(row['seconds']) * 1000)
    if len(seen) != 22 * summary['repeats']:
        raise ValueError('Incomplete DuckDB 2.0.0 archive')
    return values, {'summary': summary, 'source': source_path(path), 'sha256': sha256(path),
                    'timing': 'SQL execution plus Python fetchall',
                    'precision': 'Raw CSV elapsed seconds rounded to four decimal places'}


def read_maximus(folder, device, timing):
    pattern = 'benchmark_tpch_cpu_q-*' if device == 'cpu' else 'benchmark_tpch_q-*'
    values, runs = defaultdict(list), defaultdict(set)
    provenance, failures = [], []
    for run in sorted(folder.glob(pattern)):
        metadata = json.loads((run / 'benchmark-metadata.json').read_text())
        if metadata['sf'] != 30 or metadata['profiler'] != 'none':
            continue
        if device == 'gpu' and metadata['allocation_mode'] != 'cudaMalloc':
            continue
        if device == 'cpu' and metadata['device'] != 'cpu':
            raise ValueError(f'Expected Maximus CPU: {run}')
        q = metadata['query']
        if json.loads((run / 'benchmark-log.json').read_text())['log'][-1]['status'] != 'SUCCESS':
            failures.append({'query': q, 'source': source_path(run)})
            continue
        warmup = metadata.get('warmup_repetitions', 1)
        repetitions = metadata['repetitions']
        if metadata['sample'] in runs[q]:
            raise ValueError(f'Duplicate Maximus query/sample: {run}')
        runs[q].add(metadata['sample'])
        if timing == 'inclusive':
            path = run / 'benchmark-stderr.txt'
            matches = re.findall(r'^  Repetition_(\d+)\s+([\d.]+)\s+([\d.]+)', path.read_text(), re.M)
            if [int(i) for i, _, _ in matches] != list(range(repetitions)):
                raise ValueError(f'Expected all inclusive repetition timings: {run}')
            measured = [float(inclusive) * 1000 for i, _, inclusive in matches if int(i) >= warmup]
        elif device == 'cpu':
            path = run / 'timings-summary.json'
            report = json.loads(path.read_text())
            if report['timings']['query']['unit'] != 'ms' or report['warmup_repetitions'] != warmup:
                raise ValueError(f'Unexpected Maximus CPU timer units or warmup: {run}')
            measured = report['timings']['query']['measured_timings']
        else:
            path = run / 'benchmark-stdout.txt'
            matches = re.findall(r'^gpu,maximus,query,q(\d+),([^\n]+)', path.read_text(), re.M)
            if len(matches) != 1 or int(matches[0][0]) != q:
                raise ValueError(f'Unexpected Maximus GPU executor timing: {run}')
            executions = [float(v) for v in matches[0][1].split(',') if v.strip()]
            if len(executions) != repetitions:
                raise ValueError(f'Unexpected Maximus GPU repetition count: {run}')
            measured = executions[warmup:]
        if len(measured) != repetitions - warmup:
            raise ValueError(f'Incomplete measured timings: {run}')
        values[q].extend(measured)
        provenance.append({'source': source_path(path), 'sha256': sha256(path)})
    if not provenance:
        raise ValueError(f'No successful Maximus {device} measurements: {folder}')
    return values, {'sources': provenance, 'failures': failures, 'timing': timing,
                    'source_unit': 'seconds' if timing == 'inclusive' else 'milliseconds',
                    'run_counts': {str(q): len(v) for q, v in runs.items()},
                    'scope': 'inclusive repetition including scheduling' if timing == 'inclusive' else 'query executor'}


def save_compact(fig, output, name, finalize=None):
    """Fit the left margin to rendered labels, preserving the paper canvas size."""
    for ax in fig.axes:
        ax.yaxis.labelpad = 2
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_horizontalalignment('right')
            label.set_rotation_mode('anchor')
    fig.align_ylabels()
    padding = 2 * fig.dpi / 72  # Two points between the outermost label and page edge.
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        leftmost = min(ax.get_tightbbox(renderer).x0 for ax in fig.axes if ax.get_visible())
        left = fig.subplotpars.left + (padding - leftmost) / fig.bbox.width
        fig.subplots_adjust(left=max(0.001, left))
    if finalize is not None:
        finalize(fig)
    save(fig, output, name)


def read_pool(folder, allocation_mode='cudaMalloc'):
    values, seen, sources = defaultdict(list), set(), []
    for run in sorted(folder.glob('benchmark_tpch_q-*')):
        metadata_path = run / 'benchmark-metadata.json'
        log_path = run / 'benchmark-log.json'
        config_path = run / 'instrumentation.log'
        path = run / 'benchmark-stdout.txt'
        metadata = json.loads(metadata_path.read_text())
        configs = [item['config'] for line in config_path.read_text().splitlines()
                   if line.startswith('{') and 'config' in (item := json.loads(line))]
        if len(configs) != 1:
            raise ValueError(f'Expected one RMM configuration: {run}')
        if configs[0]['rmm_allocation_type'] != allocation_mode:
            continue
        q, sample = metadata['query'], metadata['sample']
        key = q, sample
        if (metadata['sf'] != 30 or metadata['profiler'] != 'none'
                or metadata['repetitions'] != 5 or metadata.get('warmup_repetitions', 1) != 1
                or q not in range(1, 23) or sample not in range(1, 6) or key in seen
                or json.loads(log_path.read_text())['log'][-1]['status'] != 'SUCCESS'):
            raise ValueError(f'Unexpected or unsuccessful pool run: {run}')
        if configs[0]['rmm_pool_mode'] != 'pool':
            raise ValueError(f'Expected {allocation_mode} RMM pool configuration: {run}')
        matches = re.findall(r'^gpu,maximus,query,q(\d+),([^\n]+)', path.read_text(), re.M)
        if len(matches) != 1 or int(matches[0][0]) != q:
            raise ValueError(f'Expected GPU executor timings: {run}')
        timings = [float(v) for v in matches[0][1].split(',') if v.strip()]
        if len(timings) != 5 or not np.all(np.isfinite(timings)) or min(timings) <= 0:
            raise ValueError(f'Expected five positive executor timings: {run}')
        seen.add(key)
        values[q].extend(timings[1:])
        sources.append({'query': q, 'sample': sample, 'config': configs[0],
                        'files': {source_path(p): sha256(p)
                                  for p in (metadata_path, log_path, config_path, path)}})
    if seen != {(q, s) for q in range(1, 23) for s in range(1, 6)}:
        raise ValueError('Expected five successful samples per query for all 22 queries')
    return values, {'source': source_path(folder), 'sources': sources, 'timing': 'query executor',
                    'units': 'milliseconds', 'warmup_repetitions_per_sample': 1,
                    'allocation_mode': allocation_mode, 'rmm_pool_mode': 'pool'}


def make_figures(samples, metadata, output, statistic, width,
                 four_engines=False, exclude_maximus_cpu=False, annotate_speedups=False):
    engines, labels, colors = ENGINES, LABELS, COLORS
    if four_engines:
        engines = ('duckdb_2_0_0_cpu', 'maximus_cpu',
                   'maximus_gpu_cudaMalloc', 'maximus_gpu_cudaMallocManaged')
        labels = ('DuckDB 2.0.0 (CPU)', 'Maximus (CPU)',
                  'Maximus (GPU, cudaMalloc)', 'Maximus (GPU, cudaMallocManaged)')
        colors = ('#0072B2', '#CC79A7', '#D55E00', '#009E73')
        if exclude_maximus_cpu:
            included = [i for i, engine in enumerate(engines) if engine != 'maximus_cpu']
            engines, labels, colors = (tuple(items[i] for i in included)
                                       for items in (engines, labels, colors))
        ratio_pairs = [(engines[0], e, colors[i], labels[i])
                       for i, e in enumerate(engines) if i > 0]
    else:
        ratio_pairs = [(engines[0], engines[1], colors[1], labels[1])]
    for engine in engines:
        expected = 5 if engine == 'duckdb_2_0_0_cpu' else 20
        if set(samples[engine]) != set(range(1, 23)):
            raise ValueError(f'Expected all 22 queries: {engine}')
        for q, values in samples[engine].items():
            if len(values) != expected or not np.all(np.isfinite(values)) or min(values) <= 0:
                raise ValueError(f'Expected {expected} positive timings: {engine} Q{q}')
    quantiles = {e: np.array([np.percentile(samples[e][q], [25, 50, 75])
                              for q in range(1, 23)]).T for e in engines}
    minima = {e: np.array([min(samples[e][q]) for q in range(1, 23)]) for e in engines}
    stats = quantiles if statistic == 'median' else {e: np.tile(minima[e], (3, 1)) for e in engines}
    ratios = {(cpu, gpu): stats[cpu][1] / stats[gpu][1] for cpu, gpu, _, _ in ratio_pairs}
    output.mkdir(parents=True, exist_ok=True)
    style()
    plt.rcParams['hatch.linewidth'] = 0.35
    hatches = {'maximus_cpu': 'xx', 'maximus_gpu_cudaMalloc': '///',
               'maximus_gpu_cudaMallocManaged': '..'}

    def bar_pattern(engine):
        hatch = hatches.get(engine, '')
        return {'hatch': hatch, 'edgecolor': 'black' if four_engines or hatch else 'white', 'linewidth': 0.25}

    x = np.arange(1, 23)

    def latency(ax):
        bar_groups = {}
        baseline = 10 ** np.floor(np.log10(min(float(np.min(v[0])) for v in stats.values()) * 0.8))
        step = 0.8 / len(engines) if four_engines else 0.25
        for i, e in enumerate(engines):
            low, mid, high = stats[e]
            bar_groups[e] = ax.bar(x + (i - (len(engines) - 1) / 2) * step, mid - baseline, bottom=baseline,
                   width=step * 0.94 if four_engines else 0.24,
                   color=colors[i], **bar_pattern(e), label=labels[i],
                   yerr=[mid-low, high-mid] if statistic == 'median' else None, capsize=1,
                   error_kw={'elinewidth': 0.5, 'capthick': 0.5, 'ecolor': '0.2'})
            if annotate_speedups and i > 0:
                for q, position, value in zip(range(1, 23), x + (i - (len(engines)-1)/2) * step, mid):
                    ratio = ratios[engines[0], e][q-1]
                    label = '<0.01×' if ratio < 0.005 else f'{ratio:.2f}×'
                    annotation = ax.annotate(label,
                        xy=(position, high[q-1] if statistic == 'median' else value),
                        xytext=(0, 2), textcoords='offset points',
                        rotation=90, ha='center', va='bottom', fontsize=6,
                        color='black', clip_on=False)
                    annotation.set_gid(f'engine-speedup-Q{q}-{e}')
        decorate(ax)
        ax.set_ylim(baseline, max(float(np.max(v[2])) for v in stats.values())
                    * (4 if annotate_speedups else 1.5))
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.set_ylabel('Query time (ms)')
        return bar_groups

    def speedup(ax):
        step = 0.8 / len(ratio_pairs) if four_engines else 0.32
        for i, (cpu, gpu, color, label) in enumerate(ratio_pairs):
            ax.bar(x + (i - (len(ratio_pairs) - 1) / 2) * step, ratios[cpu, gpu] - 1, bottom=1,
                   width=step * 0.94 if four_engines else 0.30,
                   color=color, **bar_pattern(gpu))
        decorate(ax)
        ax.axhline(1, color='0.3', linestyle='--', linewidth=0.6)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 3), numticks=12))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        combined = np.concatenate(list(ratios.values()))
        ax.set_ylim(min(float(np.min(combined)), 1) * 0.65, max(float(np.max(combined)), 1) * 1.4)
        ax.set_ylabel('GPU speedup' if exclude_maximus_cpu else
                      'Speedup over\nDuckDB CPU' if four_engines else 'CPU / GPU time')

    narrow = width < 5.5
    figure_names = {'latency': 'sf30_latency', 'speedup': 'sf30_speedup', 'overview': 'sf30_overview'}
    if exclude_maximus_cpu:
        prefix = f'tpch_sf30_duckdb_cpu_vs_maximus_gpu_{statistic}'
        figure_names = {'latency': prefix + '_latency',
                        'speedup': prefix + '_gpu_speedup',
                        'overview': prefix + '_latency_speedup'}
    elif four_engines:
        prefix = f'tpch_sf30_duckdb_vs_maximus_cpu_gpu_{statistic}'
        figure_names = {'latency': prefix + '_latency',
                        'speedup': prefix + '_speedup',
                        'overview': prefix + '_latency_speedup'}
    legend = dict(loc='upper center', bbox_to_anchor=(0.5, 0.99),
                  ncol=1 if narrow else len(engines) if four_engines else 3,
                  frameon=False, handletextpad=0.35, columnspacing=0.9, borderaxespad=0)
    if annotate_speedups:
        height = 1.65 if exclude_maximus_cpu else 1.9
        fig, ax = plt.subplots(figsize=(width, height))
        bar_groups = latency(ax)
        ax.set_xlabel('TPC-H query (SF30)')
        fig.legend(*ax.get_legend_handles_labels(), bbox_transform=fig.transFigure,
                   alignment='center', **legend)
        fig.subplots_adjust(left=0.75/width, right=1 - 2/(72*width), bottom=0.23, top=0.88)
        ax.set_xlim(right=22.46)
        name = figure_names['latency'] + ('_with_gpu_speedups' if exclude_maximus_cpu else '_with_speedups')

        def widen_bars_preserving_query_gaps(figure):
            # Preserve physical query gaps from the original 7-inch figure.
            left_inches = ax.get_position().x0 * width
            original_axis_inches = 0.995 * 7.0 - left_inches
            current_axis_inches = ax.get_position().width * width
            original_step = 0.8 / len(engines)
            original_gap = 1 - original_step * (len(engines) - 1 + 0.94)
            current_span = ax.get_xlim()[1] - ax.get_xlim()[0]
            new_gap = original_gap * original_axis_inches / current_axis_inches * current_span / 22.2
            new_step = (1 - new_gap) / (len(engines) - 1 + 0.94)
            for i, engine in enumerate(engines):
                centers = x + (i - (len(engines) - 1) / 2) * new_step
                container = bar_groups[engine]
                for bar, center in zip(container, centers):
                    bar.set_width(new_step * 0.94)
                    bar.set_x(center - bar.get_width() / 2)
                if container.errorbar is not None:
                    for cap in container.errorbar.lines[1]:
                        cap.set_xdata(centers)
                    for collection in container.errorbar.lines[2]:
                        segments = collection.get_segments()
                        for segment, center in zip(segments, centers):
                            segment[:, 0] = center
                        collection.set_segments(segments)
                for q, center in enumerate(centers, start=1):
                    for label in ax.texts:
                        if label.get_gid() == f'engine-speedup-Q{q}-{engine}':
                            label.xy = (center, label.xy[1])
            if not exclude_maximus_cpu:
                # CPU speedups can be very small; reserve room for their longer labels.
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                lower, upper = ax.get_ylim()
                log_lower = np.log10(lower)
                for label in ax.texts:
                    if not (label.get_gid() or '').startswith('engine-speedup-'):
                        continue
                    text_height = label.get_window_extent(renderer).height
                    fraction = (text_height + 4*figure.dpi/72) / ax.bbox.height
                    required_upper = 10 ** (log_lower + (np.log10(label.xy[1])-log_lower)/(1-fraction))
                    upper = max(upper, required_upper)
                ax.set_ylim(lower, upper)

        save_compact(fig, output, name, finalize=widen_bars_preserving_query_gaps)
        with (output/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['query', 'gpu_engine', 'statistic', 'cpu_ms', 'gpu_ms', 'gpu_speedup']
                            if exclude_maximus_cpu else
                            ['query', 'engine', 'statistic', 'duckdb_cpu_ms', 'maximus_ms', 'speedup'])
            for q in range(1, 23):
                for engine in engines[1:]:
                    writer.writerow([q, engine, statistic, f'{stats[engines[0]][1,q-1]:.4f}',
                        f'{stats[engine][1,q-1]:.4f}', f'{ratios[engines[0],engine][q-1]:.4f}'])
        description = (
            f'TPC-H SF30 on DGX Spark: {statistic} query times for DuckDB 2.0.0 CPU '
            + ('and Maximus GPU with pooled cudaMalloc and cudaMallocManaged allocators. '
               if exclude_maximus_cpu else
               'and Maximus CPU and GPU, using memory pools for both GPU allocators. ') +
            'Vertical labels above each Maximus bar show DuckDB CPU time divided by that engine time; '
            'above 1 favors Maximus and below 1 favors DuckDB. DuckDB is the common 1x baseline. '
            'Positive speedups that round to zero at two decimal places are shown as <0.01x. '
            'Maximus uses executor time, excluding scheduling and input preparation; '
            'DuckDB includes SQL execution and Python result fetching.\n')
        (output/(name+'_caption.txt')).write_text(description)
        (output/(name+'_manifest.json')).write_text(json.dumps({
            'statistic': statistic, 'width_inches': width, 'height_inches': height,
            'annotation_font_size_points': 6, 'annotation_rotation_degrees': 90,
            'bar_spacing': 'physical query-group gaps preserved from the original 7-inch figure',
            'engines': dict(zip(engines, labels)), 'metadata': metadata,
            'annotation': 'DuckDB CPU time / Maximus executor time, independently for each Maximus bar',
            'generator': source_path(Path(__file__)), 'generator_sha256': sha256(Path(__file__)),
            'figure_file': name+'.pdf'}, indent=2)+'\n')
        print(f'{statistic}, CPU-relative speedup labels: {output/(name+".pdf")}')
        return
    for name, draw in (('latency', latency), ('speedup', speedup)):
        fig, ax = plt.subplots(figsize=(width, 2.1 if narrow and four_engines else 1.85 if narrow else 1.65))
        draw(ax)
        ax.set_xlabel('TPC-H query (SF30)')
        if name == 'latency':
            fig.legend(*ax.get_legend_handles_labels(), bbox_transform=fig.transFigure,
                       alignment='center', **legend)
        else:
            from matplotlib.patches import Patch
            fig.legend([Patch(facecolor=c, **bar_pattern(gpu)) for _, gpu, c, _ in ratio_pairs],
                       [label for _, _, _, label in ratio_pairs], bbox_transform=fig.transFigure,
                       alignment='center', **legend)
        fig.subplots_adjust(left=0.75/width if four_engines else 0.51/width,
                            right=0.995, bottom=0.23,
                            top=0.67 if narrow and four_engines else 0.70 if narrow else
                            0.88 if four_engines else 0.83)
        save_compact(fig, output, figure_names[name])
    fig, axes = plt.subplots(2, 1, figsize=(width, 3.35 if narrow and four_engines else 3.05 if narrow else 2.8 if four_engines else 2.65), sharex=True)
    latency(axes[0])
    speedup(axes[1])
    axes[1].set_xlabel('TPC-H query (SF30)')
    fig.legend(*axes[0].get_legend_handles_labels(), bbox_transform=fig.transFigure,
               alignment='center', **legend)
    fig.subplots_adjust(left=0.75/width if four_engines else 0.51/width, right=0.995, bottom=0.145,
                        top=0.78 if narrow and four_engines else 0.80 if narrow else
                        0.92 if four_engines else 0.9,
                        hspace=0.13)
    save_compact(fig, output, figure_names['overview'])
    with (output/'plot-data.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['query', 'engine', 'n', 'q25_ms', 'median_ms', 'q75_ms', 'best_ms', 'statistic', 'plotted_ms'])
        for e in engines:
            for q in range(1, 23):
                writer.writerow([q, e, len(samples[e][q]), *(f'{v:.4f}' for v in quantiles[e][:, q-1]),
                                 f'{minima[e][q-1]:.4f}', statistic, f'{stats[e][1, q-1]:.4f}'])
    with (output/'speedups.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['query', 'numerator_engine', 'denominator_engine', 'statistic', 'time_ratio']
                        if four_engines else ['query', 'cpu_engine', 'gpu_engine', 'statistic', 'cpu_over_gpu'])
        for cpu, gpu, _, _ in ratio_pairs:
            for q in range(1, 23):
                writer.writerow([q, cpu, gpu, statistic, f'{ratios[cpu, gpu][q-1]:.4f}'])
    manifest = {'engines': dict(zip(engines, labels)), 'metadata': metadata, 'statistic': statistic,
                'width_inches': width, 'units': 'milliseconds', 'maximus_timing': 'executor',
                'hatches': {e: hatches.get(e, '') for e in engines},
                'legend_alignment': 'centered on full figure',
                'left_margin': 'fit rendered labels with 2-point outer padding; fixed figure width',
                'figure_files': {kind: name + '.pdf' for kind, name in figure_names.items()},
                'plot_style': 'bar', 'speedup': 'DuckDB 2.0.0 CPU / each Maximus engine executor time' if four_engines else
                'DuckDB CPU time / GPU time',
                'generator': source_path(Path(__file__)), 'generator_sha256': sha256(Path(__file__)),
                'matplotlib_version': matplotlib.__version__, 'numpy_version': np.__version__}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    description = ('Medians with latency whiskers showing the 25th–75th percentiles (dispersion, not confidence intervals). '
                   if statistic == 'median' else 'Independent minima per query and engine, without whiskers; these do not form one measured suite. ')
    caption = ('TPC-H SF30 on DGX Spark: DuckDB 2.0.0 CPU versus Maximus GPU. '
               'Maximus uses cudaMalloc with RMM pool mode. ' + description +
               'Upper panel: query times in milliseconds. Lower panel: '
               'DuckDB CPU time divided by Maximus GPU time; above 1 favors Maximus. '
               'Axes are logarithmic; latency bars share a positive lower-decade baseline '
               'and ratio bars extend from parity. '
               'Maximus pools 20 timings per query from five samples, discarding repetition 0. '
               'DuckDB 2.0.0 has five warm timings from one process, with 0.1 ms archived CSV precision. '
               'DuckDB times include SQL execution and Python fetchall. Maximus times are reported executor '
               'times from benchmark-stdout.txt, excluding scheduling and input preparation. Runtime-report '
               'instrumentation remains enabled. These measurements have different timing, build and residency '
               'boundaries; cross-engine query/data/result equivalence has not been validated.\n')
    if four_engines:
        caption = ('TPC-H SF30 on DGX Spark: DuckDB 2.0.0 CPU, '
                   + ('' if exclude_maximus_cpu else 'Maximus CPU, ') +
                   'Maximus GPU cudaMalloc, and Maximus GPU cudaMallocManaged. '
                   'Both GPU allocators use RMM pool mode, verified in each instrumentation.log. '
                   + description + 'Upper panel: query times in milliseconds. Lower panel: '
                   'DuckDB 2.0.0 CPU time divided by each Maximus engine time; colors match the upper panel. '
                   'Above 1 favors the corresponding Maximus engine; below 1 favors DuckDB. '
                   'Axes are logarithmic; latency bars share a positive lower-decade baseline and ratio bars extend from parity. '
                   'Each Maximus engine has 20 retained timings per query from five runs, excluding repetition 0. '
                   'DuckDB 2.0.0 has five warm timings from one process, with 0.1 ms archived CSV precision. '
                   + ('' if exclude_maximus_cpu else 'Maximus CPU uses the q13_fixed archive. ') +
                   'GPU inputs are recorded in the manifest. '
                   'Maximus uses reported query executor time as the query end-to-end metric, '
                   'excluding scheduling and input preparation. '
                   + ('' if exclude_maximus_cpu else 'Maximus CPU timings come from timings-summary.json. ') +
                   'GPU timings come from benchmark-stdout.txt. DuckDB includes SQL execution and complete Python fetchall. '
                   'Maximus runtime-report instrumentation remains enabled; Nsight captures are excluded. '
                   'Timing, build and residency boundaries differ; cross-engine query/data/result equivalence '
                   'has not been validated. All CSV floats use four decimal places.\n')
    if four_engines:
        caption += ('Color is supplemented by diagonal stripes for Maximus GPU cudaMalloc and '
                    'dots for Maximus GPU cudaMallocManaged; DuckDB is plain. '
                    'The patterns are repeated in the ratio panel and legends.\n')
        if not exclude_maximus_cpu:
            caption += 'Maximus CPU is distinguished by crosshatching.\n'
    (output/'caption.txt').write_text(caption)
    print(f'{statistic}: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--four-engines', action='store_true',
                        help='DuckDB 2.0.0, Maximus CPU, and both pooled GPU allocators, using executor times')
    parser.add_argument('--duckdb2', type=Path, default=DATA / 'duckdb-data')
    parser.add_argument('--maximus-gpu', type=Path, default=MAXIMUS_DATA / 'spark-caliper-pool')
    parser.add_argument('--maximus-cpu', type=Path, default=DATA / 'results-cpu-sf30-maximus-spark_q13_fixed')
    parser.add_argument('--exclude-maximus-cpu', action='store_true',
                        help='With --four-engines, keep only DuckDB 2.0.0 and the two pooled GPU allocators')
    parser.add_argument('--annotate-speedups', action='store_true',
                        help='With --four-engines, create only a separate wide latency PDF labeled with Maximus speedups')
    parser.add_argument('--output-root', type=Path, default=ANALYSIS / 'figures' / 'memory-pool')
    parser.add_argument('--output-dir', type=Path,
                        help='Write an annotated figure and its metadata directly to this directory')
    parser.add_argument('--statistic', choices=('median', 'best', 'both'), default='median')
    parser.add_argument('--width', type=float,
                        help='Width in inches; default 8.2/9.6 for annotated 3/4-engine plots, otherwise 7')
    args = parser.parse_args()
    if args.width is None:
        args.width = (8.2 if args.exclude_maximus_cpu else 9.6) if args.annotate_speedups else 7.0
    if not np.isfinite(args.width) or args.width < 3.3:
        parser.error('width must be finite and at least 3.3 inches')
    if args.exclude_maximus_cpu and not args.four_engines:
        parser.error('--exclude-maximus-cpu requires --four-engines')
    if args.annotate_speedups and (not args.four_engines or args.width < 5.5):
        parser.error('--annotate-speedups requires --four-engines and width >= 5.5 inches')
    if args.output_dir is not None and (not args.annotate_speedups or args.statistic == 'both'):
        parser.error('--output-dir requires --annotate-speedups and a single statistic')
    samples, metadata = {}, {}
    if args.four_engines:
        samples['duckdb_2_0_0_cpu'], metadata['duckdb_2_0_0_cpu'] = read_duckdb2(args.duckdb2)
        if not args.exclude_maximus_cpu:
            samples['maximus_cpu'], metadata['maximus_cpu'] = read_maximus(args.maximus_cpu, 'cpu', 'executor')
        for mode in ('cudaMalloc', 'cudaMallocManaged'):
            engine = 'maximus_gpu_' + mode
            samples[engine], metadata[engine] = read_pool(args.maximus_gpu, mode)
        for statistic in ('median', 'best') if args.statistic == 'both' else (args.statistic,):
            dirname = 'sf30-duckdb2-maximus-cpu-gpu-allocators-bars-executor-pool'
            if args.exclude_maximus_cpu:
                dirname = 'sf30-duckdb2-maximus-gpu-allocators-bars-executor-pool'
            if statistic == 'best':
                dirname += '-best'
            if args.width < 5.5:
                dirname += '-single-column'
            output = args.output_dir if args.output_dir is not None else args.output_root/dirname
            make_figures(samples, metadata, output, statistic, args.width,
                         four_engines=True, exclude_maximus_cpu=args.exclude_maximus_cpu,
                         annotate_speedups=args.annotate_speedups)
        return
    samples['duckdb_2_0_0_cpu'], metadata['duckdb_2_0_0_cpu'] = read_duckdb2(args.duckdb2)
    samples['maximus_gpu'], metadata['maximus_gpu'] = read_pool(args.maximus_gpu)
    for statistic in ('median', 'best') if args.statistic == 'both' else (args.statistic,):
        dirname = 'sf30-duckdb-cpu-maximus-gpu-bars-executor'
        if statistic == 'best':
            dirname += '-best'
        if args.width < 5.5:
            dirname += '-single-column'
        make_figures(samples, metadata, args.output_root/dirname, statistic, args.width)



if __name__ == '__main__':
    main()
