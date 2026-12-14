"""File and figure output for the standalone profilers."""
import csv
import json


def sorted_rows(rows, metric):
    return sorted(rows, key=lambda row: (row.get(metric) is None, -(row.get(metric) or 0)))


def display(value):
    if value is None:
        return 'N/A'
    return f'{value:.6g}' if isinstance(value, float) else str(value)


def table_text(rows, columns):
    return [' | '.join(title for title, _ in columns)] + [
        ' | '.join(display(row.get(key)) for _, key in columns) for row in rows]


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row)) or ['name']
    with path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: 'N/A' if value is None else
                             json.dumps(value, ensure_ascii=False) if isinstance(value, (tuple, list, dict))
                             else value for key, value in row.items()})


def save_profile(directory, summary, tables, figures):
    flops = 'exclusive_gflops_per_image'
    latency = 'exclusive_latency_mean_ms'
    layers = tables['layer']
    rankings = {metric: sorted_rows(layers, metric) for metric in (flops, latency)}
    for name, rows in tables.items():
        write_csv(directory / f'{name}_profile.csv', rows)
    write_csv(directory / 'layers_by_flops.csv', rankings[flops])
    write_csv(directory / 'layers_by_latency.csv', rankings[latency])
    unsupported_lines = ['Zero-FLOP profiler events per captured batch (includes wrappers):']
    unsupported_lines.extend(f'{name}: {calls}' for name, calls in summary['unsupported_ops'].items())
    if not summary['unsupported_ops']:
        unsupported_lines.append('N/A')
    (directory / 'unsupported_ops.txt').write_text('\n'.join(unsupported_lines) + '\n', encoding='utf-8')

    lines = ['[Environment]']
    lines.extend(f'{key}: {display(value)}' for key, value in summary['environment'].items())
    lines.extend(['', '[Overall]'])
    lines.extend(f'{key}: {display(value)}' for key, value in summary['overall'].items())
    columns = [('Name', 'name'), ('GFLOPs/image (exclusive)', flops),
               ('GFLOPs/image (inclusive)', 'inclusive_gflops_per_image'),
               ('Mean ms/image (exclusive)', latency),
               ('Mean ms/image (inclusive)', 'inclusive_latency_mean_ms'), ('Calls/batch', 'calls_per_batch')]
    for level in ('component', 'stage', 'resolution', 'block'):
        lines.extend(['', f'[{level.title()} Breakdown]'])
        extra = [('Output HW candidates', 'spatial_hw_nchw_candidates'),
                 ('Output C candidates', 'channels_nchw_candidates')] if level == 'stage' else []
        lines.extend(table_text(sorted_rows(tables[level], flops), columns + extra))
    lines.extend(['', '[Operator Breakdown by Family]'])
    lines.extend(table_text(tables['operator_family'], [('Name', 'name'),
                     ('FLOPs-pass calls/batch', 'flops_calls_per_batch'),
                     ('GFLOPs/image', 'gflops_per_image'),
                     ('Self CUDA ms/image', 'self_cuda_ms_per_image')]))
    for title, metric in (('FLOPs', flops), ('Latency', latency)):
        lines.extend(['', f'[Top 20 {title} Modules, exclusive]'])
        ranked = [row for row in rankings[metric] if row[metric] is not None]
        lines.extend(table_text(ranked[:20], columns) if ranked else ['N/A'])
    lines.extend(['', '[Unsupported Operations]', *unsupported_lines,
                  '', '[Profiling Limitations]', *summary['limitations']])
    (directory / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if figures:
        try:
            plot_profiles(directory, tables, rankings)
        except ImportError as exc:
            summary['figures_status'] = f'N/A: {exc}'
            with (directory / 'summary.txt').open('a', encoding='utf-8') as file:
                file.write(f'\n[Figures]\n{summary["figures_status"]}\n')
    (directory / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def plot_profiles(directory, tables, rankings):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory = directory / 'figures'
    directory.mkdir()
    flops = 'exclusive_gflops_per_image'
    latency = 'exclusive_latency_mean_ms'

    def bars(rows, key, filename, unit, limit=None, scale=1):
        items = [r for r in sorted_rows(rows, key) if r.get(key) is not None][:limit]
        height = max(3, min(35, 0.32 * len(items) + 1.4))
        fig, ax = plt.subplots(figsize=(11, height), layout='constrained')
        if items:
            ax.barh(range(len(items)), [r[key] * scale for r in items])
            ax.set_yticks(range(len(items)), [r['name'] for r in items])
            ax.invert_yaxis()
        else:
            ax.text(.5, .5, 'N/A', transform=ax.transAxes, ha='center')
        ax.set_xlabel(unit)
        ax.set_title(filename.replace('_', ' '))
        fig.savefig(directory / f'{filename}.png', dpi=150)
        plt.close(fig)

    for level in ('component', 'stage', 'resolution', 'block'):
        bars(tables[level], flops, f'{level}_flops', 'Counted GFLOPs / image (exclusive)')
        bars(tables[level], latency, f'{level}_latency', 'Mean stream span, ms / image (exclusive)')
    bars(tables['component'], 'flops_ratio', 'component_flops_ratio', '% of counted FLOPs', scale=100)
    bars(tables['component'], 'latency_ratio', 'component_latency_ratio',
         '% of instrumented exclusive stream spans', scale=100)
    bars(tables['operator_family'], 'gflops_per_image', 'operator_flops', 'Counted GFLOPs / image')
    bars(tables['operator_family'], 'self_cuda_ms_per_image', 'operator_latency', 'Self CUDA kernel ms / image')
    bars(rankings[flops], flops, 'top20_flops', 'Counted GFLOPs / image (exclusive)', 20)
    bars(rankings[latency], latency, 'top20_latency', 'Mean stream span, ms / image (exclusive)', 20)
    pairs = [(r[flops], r[latency]) for r in tables['layer']
             if r[flops] is not None and r[latency] is not None]
    fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    if pairs:
        ax.scatter(*zip(*pairs), alpha=.6)
    else:
        ax.text(.5, .5, 'N/A', transform=ax.transAxes, ha='center')
    ax.set(xlabel='Counted GFLOPs / image (exclusive)', ylabel='Mean stream ms / image (exclusive)')
    fig.savefig(directory / 'flops_vs_latency.png', dpi=150)
    plt.close(fig)
