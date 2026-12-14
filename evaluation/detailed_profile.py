"""Shared profiling engine. Invoked explicitly by either project's profile_model.py."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from itertools import chain
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from .benchmark import configure_runtime
from .efficiency_metrics import count_parameters, precision_context

PREFIX = 'profile_scope::'
REFERENCE_GFLOPS = {'DFM': 4599.3368, 'discrimination': 111.0213}


def arguments(description, dfm=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('profiling_results'))
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repetitions', '--measurement', type=int, default=100)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', '--amp-dtype', choices=('fp32', 'bf16', 'fp16'))
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--cudnn-benchmark', action='store_true')
    parser.add_argument('--allow-tf32', action='store_true')
    parser.add_argument('--mode', choices=('full', 'flops', 'latency'), default='full')
    parser.add_argument('--chrome-trace', action='store_true')
    parser.add_argument('--figures', action='store_true')
    if dfm:
        parser.add_argument('--nfe', type=int, default=1)
    args = parser.parse_args()
    if min(args.height, args.width, args.batch_size, args.repetitions, getattr(args, 'nfe', 1)) < 1 or args.warmup < 0:
        parser.error('Sizes, repetitions and NFE must be positive and warmup nonnegative')
    if args.chrome_trace and args.mode == 'flops':
        parser.error('--chrome-trace needs full or latency mode')
    if args.amp is False and args.precision in ('bf16', 'fp16'):
        parser.error('--no-amp conflicts with the specified precision')
    if args.amp and args.precision == 'fp32':
        parser.error('--amp requires bf16 or fp16')
    return args


def precision(args, default):
    if args.amp is False:
        return 'fp32'
    return args.precision or ('bf16' if args.amp and default == 'fp32' else default)


def shapes(value):
    if isinstance(value, torch.Tensor):
        return {tuple(value.shape)}
    if isinstance(value, dict):
        value = value.values()
        return set().union(*(shapes(item) for item in value))
    if isinstance(value, (tuple, list)):
        return set().union(*(shapes(item) for item in value))
    return set()


def parameter_count(module):
    return sum(param.numel() for param in module.parameters())


def spatial_shapes(value):
    """Use explicit (H, W) metadata alongside BLC features where available."""
    if not isinstance(value, (tuple, list)):
        return set()
    features = set()
    for tensor, hw in zip(value, value[1:]):
        if (isinstance(tensor, torch.Tensor) and tensor.ndim == 3
                and isinstance(hw, (tuple, list)) and len(hw) == 2
                and all(isinstance(size, int) for size in hw)
                and tensor.shape[1] == hw[0] * hw[1]):
            features.add((tensor.shape[0], tensor.shape[2], *hw))
    return features.union(*(spatial_shapes(item) for item in value))


class Scope:
    def __init__(self, name, kind, parent, module, labels):
        self.name, self.kind, self.parent = name, kind, parent
        self.labels = labels
        self.parameters = parameter_count(module) if module is not None else None
        self.inputs, self.outputs = set(), set()
        self.spatial = set()
        self.calls = 0
        self.theory = None


class Recorder:
    def __init__(self, labels, mode, device):
        self.labels, self.mode, self.device = labels, mode, device
        self.scopes = {}
        self.active = []
        self.invocations = []

    def begin(self, name, kind, inputs, module=None):
        parent = self.active[-1]['scope'] if self.active else None
        key = (parent, name)
        if key not in self.scopes:
            self.scopes[key] = Scope(name, kind, parent, module, self.labels(name, kind))
        scope = self.scopes[key]
        scope.calls += 1
        if self.mode != 'events':
            scope.inputs.update(shapes(inputs))
        call = {'scope': scope, 'parent': self.active[-1] if self.active else None}
        if self.mode in ('flops', 'operators'):
            call['marker'] = torch.profiler.record_function(PREFIX + str(id(scope)) + " " + name)
            call['marker'].__enter__()
        if self.mode == 'events':
            call['start'] = torch.cuda.Event(enable_timing=True)
            call['end'] = torch.cuda.Event(enable_timing=True)
            call['start'].record()
            self.invocations.append(call)
        self.active.append(call)

    def end(self, output, module=None):
        call = self.active.pop()
        scope = call['scope']
        if self.mode == 'events':
            call['end'].record()
        else:
            call['marker'].__exit__(None, None, None)
        if self.mode != 'events':
            scope.outputs.update(shapes(output))
            scope.spatial.update(spatial_shapes(output))
            if (self.mode == 'flops' and isinstance(output, torch.Tensor)
                    and isinstance(module, (torch.nn.Conv2d, torch.nn.Linear))):
                terms = module.weight.shape[1:].numel()
                scope.theory = (scope.theory or 0) + 2 * output.numel() * terms

    def wrapper(self, original, name, kind='Function', predicate=None):
        @wraps(original)
        def wrapped(*args, **kwargs):
            if predicate is not None and not predicate(self.active):
                return original(*args, **kwargs)
            self.begin(name, kind, (args, kwargs))
            output = None
            try:
                output = original(*args, **kwargs)
                return output
            finally:
                self.end(output)
        return wrapped

    @contextmanager
    def instrument(self, modules, functions):
        with ExitStack() as stack:
            seen = set()
            for prefix, root in modules.items():
                for path, module in root.named_modules():
                    if id(module) in seen:
                        continue
                    seen.add(id(module))
                    name = f'{prefix}.{path}' if path else prefix

                    def pre(mod, args, kwargs, name=name):
                        self.begin(name, type(mod).__name__, (args, kwargs), mod)

                    def post(mod, args, output):
                        self.end(output, mod)

                    stack.callback(module.register_forward_pre_hook(pre, with_kwargs=True).remove)
                    stack.callback(module.register_forward_hook(post).remove)
            for owner, attr, name, *conditional in functions:
                if hasattr(owner, attr):
                    wrapped = self.wrapper(getattr(owner, attr), name, predicate=conditional[0]
                                           if conditional else None)
                    stack.enter_context(patch.object(owner, attr, wrapped))
            yield self.wrapper

    def event_values(self):
        # Called after the batch-level synchronization. Subtract direct child event
        # spans on the current stream to avoid adding parent and child timings.
        elapsed = {id(call): call['start'].elapsed_time(call['end']) for call in self.invocations}
        children = Counter()
        for call in self.invocations:
            if call['parent'] is not None:
                children[id(call['parent'])] += elapsed[id(call)]
        inclusive, exclusive = Counter(), Counter()
        for call in self.invocations:
            ms = elapsed[id(call)]
            inclusive[call['scope']] += ms
            exclusive[call['scope']] += max(0.0, ms - children[id(call)])
        self.invocations.clear()
        return inclusive, exclusive


@contextmanager
def instrumented(modules, functions, labels, mode, device, infer):
    recorder = Recorder(labels, mode, device)
    with recorder.instrument(modules, functions) as wrapper:
        yield recorder, wrapper(infer, 'inference')


def get_self_cuda(event):
    field = 'self_device_time_total' if hasattr(event, 'self_device_time_total') else 'self_cuda_time_total'
    return getattr(event, field, None)


def event_owner(event, scope_ids):
    parent = event.cpu_parent
    nested_flops = False
    while parent is not None:
        if parent.name.startswith(PREFIX):
            return scope_ids.get(parent.name[len(PREFIX):].split(' ', 1)[0]), nested_flops
        nested_flops |= bool(parent.flops)
        parent = parent.cpu_parent
    return None, nested_flops


def operator_family(name):
    name = name.rsplit('::', 1)[-1].lower()
    for family, tokens in (
        ('Attention', ('attention', 'flash_attn', 'deform_attn')),
        ('Softmax', ('softmax',)),
        ('Conv2d', ('conv2d', 'convolution', 'cudnn_conv')),
        ('Linear', ('linear',)),
        ('Matrix Multiplication', ('matmul', 'addmm', 'bmm', 'mm', 'einsum')),
        ('Normalization', ('norm',)),
        ('Activation', ('relu', 'gelu', 'silu', 'sigmoid', 'tanh')),
        ('Interpolation', ('upsample', 'interpolate')),
        ('Concatenation', ('cat',)),
        ('Sampling', ('rand', 'bernoulli', 'multinomial', 'normal_')),
    ):
        if any(name == token if token in ('mm', 'cat', 'norm') else token in name for token in tokens):
            return family
    return 'Other'


def operators(profile, recorder, flops_pass):
    scopes = {str(id(scope)): scope for scope in recorder.scopes.values()}
    rows = {}
    for event in profile.events():
        if event.name.startswith(PREFIX) or event.device_type != torch.autograd.DeviceType.CPU:
            continue
        scope, nested = event_owner(event, scopes)
        if scope is None:
            continue
        key = (scope, event.name, str(event.input_shapes) if flops_pass else '')
        row = rows.setdefault(key, {'scope': scope, 'operator': event.name,
                                    'operator_family': operator_family(event.name),
                                    'input_shapes': key[2] or None, 'calls_per_batch': 0,
                                    'flops': None, 'raw_flops': None, 'zero_flop_events': 0,
                                    'cpu_us': 0.0, 'cuda_us': None})
        row['calls_per_batch'] += 1
        if flops_pass:
            if event.flops:
                row['raw_flops'] = (row['raw_flops'] or 0) + event.flops
                if not nested:
                    row['flops'] = (row['flops'] or 0) + event.flops
            else:
                row['zero_flop_events'] += 1
        else:
            row['cpu_us'] += event.self_cpu_time_total
            cuda = get_self_cuda(event)
            if cuda:
                row['cuda_us'] = (row['cuda_us'] or 0) + cuda
    return list(rows.values())


def identity(scope):
    return (*identity(scope.parent), scope.name) if scope.parent else (scope.name,)


def optional_sum(values):
    available = [value for value in values if value is not None]
    return sum(available) if available else None


def ratio(value, total):
    return value / total if value is not None and total else None


def latency_stats(samples):
    keys = ('mean_ms', 'median_ms', 'std_ms', 'p95_ms')
    if not samples:
        return dict.fromkeys(keys)
    return dict(zip(keys, map(float, (np.mean(samples), np.median(samples),
                                     np.std(samples), np.percentile(samples, 95)))))


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def wall_time(infer, device):
    synchronize(device)
    start = perf_counter()
    output = infer()
    synchronize(device)
    elapsed = (perf_counter() - start) * 1000
    del output
    return elapsed


def record_operators(infer, modules, functions, labels, device, flops_pass, trace=None):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if not flops_pass and device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    mode = 'flops' if flops_pass else 'operators'
    with instrumented(modules, functions, labels, mode, device, infer) as (recorder, wrapped):
        with torch.profiler.profile(activities=activities, record_shapes=flops_pass,
                                    with_flops=flops_pass) as profile:
            elapsed = wall_time(wrapped, device)
    if trace is not None:
        profile.export_chrome_trace(str(trace))
    return recorder, operators(profile, recorder, flops_pass), elapsed


def group_owner(scope, level):
    label = scope.labels.get(level)
    if label is not None:
        return label
    return group_owner(scope.parent, level) if scope.parent is not None else 'Other'


def scope_description(scopes):
    inputs = sorted(set().union(*(s.inputs for s in scopes)))
    outputs = sorted(set().union(*(s.outputs for s in scopes)))
    # Rank-four features use channel-first layout for the supported CNN paths.
    # Keep non-spatial tensor shapes verbatim for transformer token sequences.
    nchw = {shape for shape in outputs if len(shape) == 4}.union(*(s.spatial for s in scopes))
    return dict(input_shapes=inputs or None, output_shapes=outputs or None,
                spatial_hw_nchw_candidates=sorted({shape[2:] for shape in nchw}) or None,
                channels_nchw_candidates=sorted({shape[1] for shape in nchw}) or None)


def merge_times(samples, owners):
    if not samples or not any(any(key in sample for key in owners) for sample in samples):
        return []
    return [sum(sample.get(key, 0.0) for key in owners) for sample in samples]


def time_for_group(samples, labels, level):
    if samples is None:
        return None
    mapped = []
    for sample in samples:
        totals = Counter()
        for path, value in sample.items():
            totals[labels[level][path]] += value
        mapped.append(totals)
    return mapped


def attach_cost(row, exclusive, inclusive, theory, cpu_ms, cuda_ms,
                exclusive_samples, inclusive_samples, total_flops, total_ms,
                partition_latency_ms=None):
    exclusive_latency = latency_stats(exclusive_samples)
    inclusive_latency = latency_stats(inclusive_samples)
    row.update(exclusive_flops_per_image=exclusive, inclusive_flops_per_image=inclusive,
               exclusive_gflops_per_image=None if exclusive is None else exclusive / 1e9,
               inclusive_gflops_per_image=None if inclusive is None else inclusive / 1e9,
               theory_conv2d_linear_flops_per_image=theory,
               self_cpu_execution_ms_per_image=cpu_ms, self_cuda_execution_ms_per_image=cuda_ms,
               flops_ratio=ratio(exclusive, total_flops),
               latency_ratio=ratio(exclusive_latency['mean_ms'], partition_latency_ms),
               exclusive_effective_tflops=ratio(exclusive, (exclusive_latency['mean_ms'] or 0) * 1e9),
               inclusive_effective_tflops=ratio(inclusive, (inclusive_latency['mean_ms'] or 0) * 1e9))
    row.update({f'exclusive_latency_{key}': value for key, value in exclusive_latency.items()})
    row.update({f'inclusive_latency_{key}': value for key, value in inclusive_latency.items()})
    row['exclusive_latency_over_e2e'] = ratio(exclusive_latency['mean_ms'], total_ms)


def build_tables(scopes, flop_ops, timing_ops, incl_times, excl_times, batch, e2e_ms):
    lookup = {identity(s): s for s in scopes}
    flop_data = defaultdict(list)
    timing_data = defaultdict(list)
    for row in flop_ops:
        flop_data[identity(row['scope'])].append(row)
    for row in timing_ops:
        timing_data[identity(row['scope'])].append(row)
    flops = {path: optional_sum(row['flops'] for row in flop_data[path]) for path in lookup}
    total = optional_sum(flops.values())
    total = None if total is None else total / batch
    labels = {level: {path: group_owner(s, level) for path, s in lookup.items()}
              for level in ('component', 'stage', 'block')}
    descendants = defaultdict(list)
    for path in lookup:
        for length in range(1, len(path) + 1):
            descendants[path[:length]].append(path)
    tables = {'layer': []}

    def cost(row, paths, inclusive_paths, excl, incl, denominator=None):
        exclusive = optional_sum(flops[p] for p in paths)
        inclusive = optional_sum(flops[p] for p in inclusive_paths)
        theory = optional_sum(lookup[p].theory for p in inclusive_paths)
        cpu = optional_sum(op['cpu_us'] for p in paths for op in timing_data[p])
        cuda = optional_sum(op['cuda_us'] for p in paths for op in timing_data[p])
        attach_cost(row, *(None if value is None else value / batch for value in
                           (exclusive, inclusive, theory)),
                    None if cpu is None else cpu / (1000 * batch),
                    None if cuda is None else cuda / (1000 * batch),
                    excl, incl, total, e2e_ms, denominator)
        no_formula = sum(op['zero_flop_events'] for p in inclusive_paths for op in flop_data[p])
        row['flops_coverage'] = ('partial' if inclusive is not None and no_formula else
                                 'counted' if inclusive is not None else 'N/A')

    for path, scope in lookup.items():
        row = dict(name=scope.name, type=scope.kind, invocation_path=' > '.join(path),
                   calls_per_batch=scope.calls, parameters=scope.parameters,
                   **{level: labels[level][path] for level in labels},
                   **scope_description([scope]))
        cost(row, [path], descendants[path], merge_times(excl_times, [path]),
             merge_times(incl_times, [path]))
        if scope.theory is not None:
            counted = row['inclusive_flops_per_image']
            row['profiler_minus_conv_linear_theory_flops_per_image'] = (
                None if counted is None else counted - scope.theory / batch)
        # Layer coverage applies to inclusive FLOPs; use exclusive for additive totals.
        tables['layer'].append(row)

    partition_total = (float(np.mean([sum(sample.values()) for sample in excl_times]))
                       if excl_times else None)
    for level, owners in labels.items():
        times = time_for_group(excl_times, labels, level)
        tables[level] = []
        for label in sorted(set(owners.values())):
            paths = [path for path, owner in owners.items() if owner == label]
            entries = [path for path in paths if owners.get(path[:-1]) != label]
            # Union of invocation subtrees, so nested blocks of the same type
            # contribute once. Different inclusive groups can overlap.
            subtree = set(chain.from_iterable(descendants[path] for path in entries))
            top = [path for path in entries if not any(path[:n] in entries for n in range(1, len(path)))]
            row = dict(name=label, calls_per_batch=sum(lookup[p].calls for p in entries),
                       instances=len({lookup[p].name for p in entries}),
                       **scope_description([lookup[p] for p in entries]))
            exclusive_samples = merge_times(times, [label])
            cost(row, paths, subtree, exclusive_samples, merge_times(incl_times, top), partition_total)
            tables[level].append(row)

    # A separate resolution partition attributes counted operations to the closest
    # scope with an unambiguous rank-four output, when one exists.
    by_resolution = defaultdict(list)
    for path, scope in lookup.items():
        candidates = set()
        for n in range(len(path), 0, -1):
            owner = lookup[path[:n]]
            candidates = {s[2:] for s in owner.outputs.union(owner.spatial) if len(s) == 4}
            if candidates:
                break
        name = ' x '.join(map(str, next(iter(candidates)))) if len(candidates) == 1 else 'Unresolved'
        by_resolution[name].append(path)
    tables['resolution'] = []
    for name, paths in by_resolution.items():
        row = {'name': name}
        cost(row, paths, paths, merge_times(excl_times, paths), [], partition_total)
        tables['resolution'].append(row)
    return tables, total, partition_total


def operator_tables(flop_ops, timing_ops, batch, total):
    rows = {}
    for phase, ops in (('flops', flop_ops), ('timing', timing_ops)):
        for op in ops:
            scope = op['scope']
            key = (identity(scope), op['operator'])
            row = rows.setdefault(key, dict(name=op['operator'], type=op['operator_family'],
                                            module=scope.name, invocation_path=' > '.join(key[0]),
                                            input_shapes=[], flops_calls_per_batch=0,
                                            timing_calls_per_batch=0, zero_flop_events=0,
                                            flops_per_image=None, profiler_raw_flops_per_image=None,
                                            self_cpu_ms_per_image=None, self_cuda_ms_per_image=None))
            row[f'{phase}_calls_per_batch'] += op['calls_per_batch']
            if phase == 'flops':
                if op['input_shapes'] not in row['input_shapes']:
                    row['input_shapes'].append(op['input_shapes'])
                row['zero_flop_events'] += op['zero_flop_events']
                for key, value in (('flops_per_image', op['flops']),
                                   ('profiler_raw_flops_per_image', op['raw_flops'])):
                    if value is not None:
                        row[key] = (row[key] or 0) + value / batch
            else:
                for key, value in (('self_cpu_ms_per_image', op['cpu_us']),
                                   ('self_cuda_ms_per_image', op['cuda_us'])):
                    if value is not None:
                        row[key] = (row[key] or 0) + value / (1000 * batch)
    family = defaultdict(list)
    for row in rows.values():
        row['gflops_per_image'] = None if row['flops_per_image'] is None else row['flops_per_image'] / 1e9
        row['flops_ratio'] = ratio(row['flops_per_image'], total)
        row['flops_coverage'] = ('partial' if row['flops_per_image'] is not None and row['zero_flop_events']
                                 else 'counted' if row['flops_per_image'] is not None else 'N/A')
        family[row['type']].append(row)
    groups = []
    for name, members in family.items():
        row = {'name': name}
        for key in ('flops_calls_per_batch', 'timing_calls_per_batch', 'gflops_per_image',
                    'self_cpu_ms_per_image', 'self_cuda_ms_per_image'):
            row[key] = optional_sum(r[key] for r in members)
        groups.append(row)
    return list(rows.values()), groups


def run_profile(args, project, infer, modules, functions, labels, metadata):
    device = torch.device(args.device)
    batch = args.batch_size
    directory = args.output_dir / f'{project}_{uuid4().hex[:12]}'
    directory.mkdir(parents=True, exist_ok=False)
    flop_rec = timing_rec = event_rec = None
    flop_ops, timing_ops, e2e, hook_wall = [], [], [], []
    inclusive = exclusive = None
    memory = None
    flop_wall = operator_wall = None
    with torch.inference_mode(), precision_context(device, metadata['precision']):
        for _ in range(args.warmup):
            infer()
        synchronize(device)
        if args.mode != 'flops':
            e2e = [wall_time(infer, device) / batch for _ in range(args.repetitions)]
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
                memory_before = torch.cuda.memory_allocated(device)
                output = infer()
                synchronize(device)
                peak = torch.cuda.max_memory_allocated(device)
                memory = dict(before_mib=memory_before / 2**20, peak_mib=peak / 2**20,
                              additional_peak_mib=(peak - memory_before) / 2**20)
                del output
                inclusive, exclusive = [], []
                with instrumented(modules, functions, labels, 'events', device, infer) as (event_rec, wrapped):
                    for _ in range(args.repetitions):
                        hook_wall.append(wall_time(wrapped, device) / batch)
                        incl, excl = event_rec.event_values()
                        inclusive.append({identity(s): value / batch for s, value in incl.items()})
                        exclusive.append({identity(s): value / batch for s, value in excl.items()})
            timing_rec, timing_ops, operator_wall = record_operators(
                infer, modules, functions, labels, device, False,
                directory / 'profiler_trace.json' if args.chrome_trace else None)
        if args.mode != 'latency':
            flop_rec, flop_ops, flop_wall = record_operators(infer, modules, functions, labels, device, True)
    measured = {}
    # Prefer shapes/theory from the FLOPs pass, but keep paths seen only in
    # latency passes (including stochastic/control-flow differences).
    for recorder in (flop_rec, timing_rec, event_rec):
        if recorder is not None:
            for scope in recorder.scopes.values():
                measured.setdefault(identity(scope), scope)
    end_to_end = latency_stats(e2e)
    mean = end_to_end['mean_ms']
    tables, total, partition = build_tables(
        list(measured.values()), flop_ops, timing_ops, inclusive, exclusive, batch, mean)
    tables['operator'], tables['operator_family'] = operator_tables(flop_ops, timing_ops, batch, total)
    raw = optional_sum(op['raw_flops'] for op in flop_ops)
    reference = None
    if (args.height, args.width, batch) == (256, 512, 1):
        if project == 'DFM' and args.nfe == 1:
            reference = REFERENCE_GFLOPS[project]
        elif metadata.get('decode_head') == 'Mask2FormerHead':
            reference = REFERENCE_GFLOPS[project]
    raw_gflops = None if raw is None else raw / (batch * 1e9)
    unsupported = Counter()
    for op in flop_ops:
        if op['zero_flop_events']:
            unsupported[op['operator']] += op['zero_flop_events']
    summary = dict(
        environment={**metadata, 'project': project, 'device': str(device),
                     'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                     'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                     'pytorch': str(torch.__version__), 'cuda': torch.version.cuda,
                     'mode': args.mode, 'resolution_hw': [args.height, args.width],
                     'batch_size': batch, 'warmup': args.warmup, 'repetitions': args.repetitions,
                     'seed': args.seed, 'deterministic': args.deterministic,
                     'cudnn_benchmark': args.cudnn_benchmark, 'allow_tf32': args.allow_tf32},
        overall={**count_parameters(list(modules.values())), 'flops_per_image': total,
                 'gflops_per_image': None if total is None else total / 1e9,
                 'profiler_existing_style_gflops_per_image': raw_gflops,
                 'reference_gflops_at_256x512': reference,
                 'raw_minus_reference_gflops': None if raw_gflops is None or reference is None
                 else raw_gflops - reference,
                 'reference_is_prior_report_not_ground_truth': True,
                 'flops_coverage': 'partial' if total is not None else 'N/A',
                 'theory_conv2d_linear_flops_per_image': optional_sum(
                     s.theory / batch for s in measured.values() if s.theory is not None),
                 'end_to_end_ms_per_image': end_to_end, 'hooked_wall_ms_per_image': latency_stats(hook_wall),
                 'flops_trace_wall_ms_per_image': None if flop_wall is None else flop_wall / batch,
                 'operator_trace_wall_ms_per_image': None if operator_wall is None else operator_wall / batch,
                 'hook_overhead_ms_per_image': float(np.mean(hook_wall)) - mean if hook_wall else None,
                 'event_exclusive_partition_mean_ms_per_image': partition,
                 'event_partition_minus_e2e_ms_per_image': partition - mean if partition is not None else None,
                 'effective_tflops_per_second': ratio(total, (mean or 0) * 1e9),
                 'gpu_memory': memory},
        limitations=LIMITATIONS, unsupported_ops=dict(unsupported.most_common()))
    from .detailed_profile_output import save_profile
    save_profile(directory, summary, tables, args.figures)
    print(directory.resolve(), flush=True)


LIMITATIONS = [
    'Profiler FLOPs are shape-derived estimates from one batch. MAC=2 FLOPs. Raw is the sum '
    'used by the existing benchmark for this captured forward. Exclusive ownership assigns each '
    'operation to its innermost scope and suppresses nested positive-FLOP events under a counted '
    'operator within that scope. Inclusive totals sum the resulting invocation subtrees.',
    'Conv2d (including groups) and Linear theory uses actual output size and kernel or input '
    'dimension. Bias adds are excluded. This independent subtotal is not added to profiler FLOPs. '
    'Attention matmuls with profiler formulas are counted; fused/custom kernels may be missing. '
    'Look for scaled_dot_product, flash attention and MMCV deformable attention events in the '
    'operator CSV and zero-FLOP list before comparing models.',
    'Zero-FLOP events include dispatch wrappers, bookkeeping and ops without formulas. Missing '
    'work has unknown FLOPs. Ratios use counted FLOPs and exclusive group partitions only.',
    'CUDA events measure current-stream spans. Exclusive spans subtract immediate child spans. '
    'Event overhead, kernel launches, other streams and host work can make sums differ from '
    'uninstrumented synchronized wall time. No synchronization is performed at module boundaries.',
    'Operator CPU/CUDA times are self times from a separate single trace; CUDA self kernel sums '
    'are not wall times. N/A may mean no kernel was attributed in that trace. Hooks and record '
    'markers are absent from the end-to-end pass. Hooked wall time includes event and hook overhead.',
    'All latency values normalized per image are amortized within a batch. Module event statistics '
    'use summed calls per batch, including absent calls as zero. Operator times are single-trace '
    'values. Calls and tensor shapes describe one captured batch, not all repetitions.',
    'Group ratios use exclusive rows, including Other. Inclusive groups can overlap. Per-module '
    'parameter counts include descendants and can overlap for shared weights. Overall parameters '
    'deduplicate by object identity. Resolution tables use rank-four NCHW candidates and explicit '
    'HW token metadata. Rank-four layouts can be ambiguous; some spatial sizes are unresolved.',
]
