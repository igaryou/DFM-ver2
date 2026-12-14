"""Additive DFM Cityscapes benchmark; existing evaluation remains untouched."""
import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import torch
from torch.utils.data import DataLoader, Subset
from checkpoint import _without_module_prefix, validate_cfg_checkpoint
from config import load_config
from dataset import build_dataset
from inference import sample_segmentation, sample_segmentation_ensemble
from metrics import SegmentationMetrics as LegacyMetrics
from model_factory import build_models
from utils import seed_everything, resolve_device
from evaluation.benchmark import Accuracy, add_arguments, validate_arguments, save_results, configure_runtime
from evaluation.efficiency_metrics import benchmark_efficiency, precision_context


def make_infer(model, source_model, image, config, steps):
    """One complete production call: prior, random x0, flow and final labels."""
    def infer():
        function = (sample_segmentation if config['evaluation']['num_samples'] == 1
                    else sample_segmentation_ensemble)
        return function(model, source_model, image, config, num_steps=steps)
    return infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--nfe', type=int, nargs='+', default=[1, 5, 10, 15],
                        help='Production time steps; CFG may invoke the endpoint twice per step')
    args = parser.parse_args()
    validate_arguments(args)
    if any(n < 1 for n in args.nfe) or len(set(args.nfe)) != len(args.nfe):
        parser.error('nfe must contain distinct positive integers')
    config = load_config(args.config)
    if config['dataset']['name'] != 'cityscapes':
        parser.error('This benchmark requires Cityscapes')
    if config['evaluation']['original_resolution']:
        parser.error('Fixed-resolution benchmark requires original_resolution=false')
    if tuple(config['dataset']['image_size']) != (args.height, args.width):
        parser.error('Resolution must match dataset.image_size; select a matching config')
    if config['dataset']['num_classes'] != 20 or config['dataset']['void_class_index'] != 19:
        parser.error('Expected the existing DFM 20-state Cityscapes mapping (void=19)')
    class_range = config['evaluation']['eval_class_indices']
    if class_range is not None and class_range != [0, 18]:
        parser.error('Cityscapes evaluated class range must be 0..18')
    device = resolve_device(args.device)
    seed_everything(args.seed, args.deterministic)
    configure_runtime(args)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    validate_cfg_checkpoint(checkpoint, config, args.checkpoint)
    model, source = build_models(config, device)
    model.load_state_dict(_without_module_prefix(checkpoint['model']),
                          strict=config['checkpoint']['strict_model'])
    if source is not None:
        if checkpoint.get('source_model') is None:
            raise RuntimeError('Checkpoint has no source_model state')
        source.load_state_dict(_without_module_prefix(checkpoint['source_model']),
                               strict=config['checkpoint']['strict_model'])
        source.eval()
    model.eval()
    del checkpoint
    dataset = build_dataset(config, config['evaluation']['split'], augment=False)
    subset_size = config['evaluation']['random_subset_size']
    if subset_size is not None:
        if not 0 < subset_size <= len(dataset):
            raise ValueError('Invalid evaluation.random_subset_size')
        generator = torch.Generator().manual_seed(config['evaluation']['random_subset_seed'])
        dataset = Subset(dataset, torch.randperm(len(dataset), generator=generator)[:subset_size].tolist())
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=config['dataset']['num_workers'],
                        pin_memory=config['dataset']['pin_memory'])
    measured_flops = []
    for steps in args.nfe:
        # Same initial RNG state for each time-step experiment.
        seed_everything(args.seed, args.deterministic)
        configure_runtime(args)
        accuracy = Accuracy(19, args)
        legacy = LegacyMetrics(20, 19, evaluated_class_indices=range(19),
                               nanmean=config['evaluation']['nanmean'])
        first_image = None
        maximum = config['evaluation']['max_batches']
        for index, (image, target) in enumerate(loader):
            if (args.max_images is not None and index >= args.max_images) or (maximum is not None and index >= maximum):
                break
            if tuple(image.shape[-2:]) != (args.height, args.width):
                raise ValueError('Unexpected input resolution')
            image = image.to(device)
            if first_image is None:
                first_image = image
            with torch.inference_mode(), precision_context(device, args.precision):
                prediction = make_infer(model, source, image, config, steps)()
            accuracy.update(prediction, target)
            legacy.update(prediction, target)
        result = accuracy.compute()
        del image, target, prediction
        old = legacy.compute()
        expected_iou = result['miou_present_classes'] if config['evaluation']['nanmean'] else result['mIoU']
        if abs(old['pixel_acc']-result['pixel_accuracy']) > 1e-6 or abs(old['mIoU']-expected_iou) > 1e-6:
            raise RuntimeError('Region metrics disagree with existing DFM evaluator')
        result.update(project='DFM', dataset='Cityscapes', model=type(model).__name__,
                      config=str(Path(args.config).resolve()), checkpoint=str(Path(args.checkpoint).resolve()),
                      resolution=[args.height, args.width], nfe_steps=steps,
                      endpoint_calls_per_image=steps * (2 if config['evaluation']['cfg']['enabled'] else 1)
                      * config['evaluation']['num_samples'],
                      num_samples=config['evaluation']['num_samples'],
                      cfg=config['evaluation']['cfg'], seed=args.seed,
                      precision=args.precision, split=config['evaluation']['split'],
                      configured_runtime=config['runtime'],
                      model_config=config['model'], source_config=config['source'],
                      dataset_config=config['dataset'], augmentation_config=config['augmentation'],
                      legacy_dfm_miou=old['mIoU'] if math.isfinite(old['mIoU']) else None, legacy_dfm_pixel_accuracy=old['pixel_acc'],
                      legacy_region_check='passed on identical predictions',
                      evaluation_config=config['evaluation'],
                      inference_scope='production sample_segmentation or ensemble: source prior, x0, '
                      'image encoder, all flow steps, resize and final argmax; no cross-image cache')
        if not args.skip_efficiency:
            result['efficiency'] = benchmark_efficiency(
                make_infer(model, source, first_image, config, steps), [model, source], device,
                args.precision, args.warmup, args.repetitions)
            value = result['efficiency']['flops_measured']
            if value is not None:
                measured_flops.append((steps, value))
        print(save_results(result, args.output_dir, f'dfm_steps{steps}'), flush=True)
    ordered = sorted(measured_flops)
    if len(ordered) > 1:
        increasing = all(a[1] < b[1] for a, b in zip(ordered, ordered[1:]))
        print(f'Registered FLOPs strictly increase with steps: {increasing}; {ordered}', flush=True)


if __name__ == '__main__':
    main()
