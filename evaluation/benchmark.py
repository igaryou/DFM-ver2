"""Shared CLI options, accuracy accumulation and non-overwriting reports."""
import csv
import json
from pathlib import Path
import uuid
from datetime import datetime, timezone

from .segmentation_metrics import CLASSES, SegmentationMetrics
from .boundary_metrics import BoundaryMetrics


class Accuracy:
    def __init__(self, ignore_index, args):
        self.region = SegmentationMetrics(ignore_index)
        self.boundary = BoundaryMetrics(args.boundary_width_px, args.boundary_width_ratio,
                                        args.boundary_tolerance_px, ignore_index)

    def update(self, prediction, target):
        self.region.update(prediction, target)
        self.boundary.update(prediction, target)

    def compute(self):
        if not self.region.images:
            raise ValueError('No evaluation images were processed')
        return {**self.region.compute(), **self.boundary.compute()}


def add_arguments(parser):
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--output-dir', default='evaluation_results')
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--boundary-width-px', type=int, default=None)
    parser.add_argument('--boundary-width-ratio', type=float, default=0.02)
    parser.add_argument('--boundary-tolerance-px', type=float, default=2)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repetitions', type=int, default=100)
    parser.add_argument('--precision', choices=('fp32', 'bf16', 'fp16'), default='fp32')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--cudnn-benchmark', action='store_true')
    parser.add_argument('--allow-tf32', action='store_true')
    parser.add_argument('--max-images', type=int, default=None,
                        help='Diagnostic subset; omitted evaluates the whole configured split')
    parser.add_argument('--skip-efficiency', action='store_true')


def validate_arguments(args):
    if args.height <= 0 or args.width <= 0:
        raise ValueError('Resolution must be positive')
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError('max-images must be positive')
    if args.warmup < 0 or args.repetitions < 1:
        raise ValueError('Invalid benchmark repeat counts')
    # Validate before loading models or datasets.
    BoundaryMetrics(args.boundary_width_px, args.boundary_width_ratio, args.boundary_tolerance_px)


def format_metrics_text(result):
    """Readable eight-metric summary; architecture and conditions go elsewhere."""
    efficiency = result.get('efficiency') or {}

    def number(value, unit='', scale=1):
        if value is None:
            return 'N/A'
        return f'{value / scale:,.4f}{unit}'

    def percentage(key):
        value = result.get(key)
        return 'N/A' if value is None else f'{value * 100:.4f} %'

    flops = number(efficiency.get('flops_measured'), ' GFLOPs/image', 1e9)
    if efficiency.get('flops_measured') is not None and efficiency.get('flops_status') != 'complete':
        flops += ' (partial)'
    latency = '; '.join(
        f'{label}={number(efficiency.get(key), " ms")}'
        for label, key in (
            ('mean', 'latency_mean_ms'), ('median', 'latency_median_ms'),
            ('std', 'latency_std_ms'), ('p95', 'latency_p95_ms')))
    memory = '; '.join(
        f'{label}={number(efficiency.get(key), " MiB")}'
        for label, key in (
            ('peak', 'gpu_peak_allocated_mib'), ('before', 'gpu_allocated_before_mib'),
            ('additional peak', 'gpu_additional_peak_mib')))
    parameters = '; '.join(
        f'{label}={efficiency[key]:,}' if efficiency.get(key) is not None else f'{label}=N/A'
        for label, key in (('total', 'parameters_total'), ('trainable', 'parameters_trainable')))
    rows = (
        ('領域精度', 'mIoU', percentage('mIoU')),
        ('領域精度', 'Pixel Accuracy', percentage('pixel_accuracy')),
        ('境界精度', 'Boundary IoU', percentage('boundary_miou')),
        ('境界精度', 'Boundary F1', percentage('boundary_f1')),
        ('計算効率', 'FLOPs', flops),
        ('計算効率', 'Latency', latency),
        ('補助評価', 'Peak GPU Memory', memory),
        ('補助評価', 'Parameters', parameters),
    )
    return '| 分類 | 評価指標 | 測定結果 |\n|---|---|---|\n' + ''.join(
        f'| {category} | {metric} | {value} |\n' for category, metric, value in rows)


def experiment_config(result):
    """Keep run metadata and metric definitions separate from the text summary."""
    keys = (
        'project', 'dataset', 'model', 'config', 'checkpoint', 'resolution',
        'nfe_steps', 'endpoint_calls_per_image', 'num_samples', 'cfg', 'seed',
        'precision', 'split', 'configured_runtime', 'model_config', 'source_config',
        'dataset_config', 'augmentation_config', 'evaluation_config',
        'inference_scope', 'parameter_scope', 'image_count', 'valid_gt_pixels',
        'classes', 'empty_class_policy', 'boundary_width_px', 'boundary_width_ratio',
        'boundary_tolerance_px', 'boundary_empty_policy', 'boundary_ignore_policy',
    )
    config = {key: result[key] for key in keys if key in result}
    measurements = {
        'parameters_total', 'parameters_trainable', 'flops_measured', 'flops_estimated',
        'flops_by_operator', 'flops_uncounted_operations', 'latency_mean_ms',
        'latency_median_ms', 'latency_std_ms', 'latency_p95_ms',
        'gpu_allocated_before_mib', 'gpu_peak_allocated_mib', 'gpu_additional_peak_mib',
        'gpu_peak_reserved_mib',
    }
    config['efficiency_conditions'] = {
        key: value for key, value in (result.get('efficiency') or {}).items()
        if key not in measurements
    }
    config['efficiency_enabled'] = 'efficiency' in result
    config['text_accuracy_scale'] = 'percent [0,100]'
    config['json_accuracy_scale'] = 'fraction [0,1]'
    config['report_schema'] = 'cityscapes-experiment-v1'
    return config


def save_results(result, output_dir, tag):
    # Every invocation receives its own directory; existing reports are never opened for writing.
    directory = Path(output_dir) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                    + '_' + tag + '_' + uuid.uuid4().hex[:12])
    directory.mkdir(parents=True, exist_ok=False)
    result['report_schema'] = 'cityscapes-common-v1'
    result['classes'] = list(CLASSES)
    result['accuracy_scale'] = 'fraction [0,1]'
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (directory / 'metrics.json').write_text(serialized + '\n', encoding='utf-8')
    (directory / 'metrics.txt').write_text(format_metrics_text(result), encoding='utf-8')
    (directory / 'experiment_config.json').write_text(
        json.dumps(experiment_config(result), ensure_ascii=False, indent=2, allow_nan=False)
        + '\n', encoding='utf-8')
    fields = ('iou_per_class', 'boundary_iou_per_class', 'boundary_f1_per_class',
              'boundary_precision_per_class', 'boundary_recall_per_class')
    with (directory / 'per_class_metrics.csv').open('x', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['class_id', 'class_name', *fields])
        for c, name in enumerate(CLASSES):
            writer.writerow([c, name, *(result[key][c] for key in fields)])
    return directory


def configure_runtime(args):
    """Use explicit common backend settings in both Python environments."""
    import torch
    torch.use_deterministic_algorithms(args.deterministic, warn_only=True)
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
