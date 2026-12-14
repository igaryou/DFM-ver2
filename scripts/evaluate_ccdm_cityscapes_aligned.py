"""Run CCDM's evaluator with the same tensor resize used by DFM's original protocol.

Run with CCDM's Python environment. No files in the CCDM repository are changed.
Predictions and official metrics are saved in config.output_path, not beside weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torchvision.transforms import functional as TF
import yaml


class DFMTensorResize:
    """Match DFM: float RGB bilinear antialias + tensor NEAREST labels."""

    def __init__(self, size):
        self.size = tuple(size)

    def __call__(self, items):
        image, label, metadata = items
        image = TF.to_tensor(np.array(image, copy=True))
        label = torch.from_numpy(np.array(label, copy=True)).long()
        metadata['original_labels'] = label.numpy().copy()
        image = TF.resize(
            image, self.size, interpolation=TF.InterpolationMode.BILINEAR,
            antialias=True,
        )
        label = TF.resize(
            label[None], self.size, interpolation=TF.InterpolationMode.NEAREST,
        )[0]
        # Native CCDM's remaining ToTensor/label mapping/normalization is retained.
        return image.permute(1, 2, 0).numpy(), label.numpy().astype(np.uint8), metadata


def aligned_loader(native, params):
    loader, weights, ignore, classes, names = native._build_datasets(params)
    dataset = loader.dataset
    while not hasattr(dataset, 'common_transforms') and hasattr(dataset, 'dataset'):
        dataset = dataset.dataset
    from datasets.pipelines.transforms import Resize
    transforms = dataset.common_transforms.transforms
    indices = [i for i, transform in enumerate(transforms) if isinstance(transform, Resize)]
    if len(indices) != 1:
        raise ValueError('Expected exactly one Cityscapes resize transform')
    transforms[indices[0]] = DFMTensorResize(
        params['dataset_pipeline_val_settings']['target_size']
    )
    dataset.return_metadata = True
    return loader, weights, ignore, classes, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ccdm-root', default='/home/igarashi_25/ccdm-stochastic-segmentation')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--check-data-only', action='store_true')
    arguments = parser.parse_args()
    sys.path.insert(0, str(Path(arguments.ccdm_root).resolve()))
    import evaluation.eval_cdm as native
    from ddpm_eval import set_seeds

    params = yaml.safe_load(Path(arguments.config).read_text())
    if params['dataset_file'] != 'datasets.cityscapes':
        raise ValueError('Only Cityscapes is supported')
    if params['evaluation']['resolution'] != 'dataloader':
        raise ValueError('This comparison uses fixed-resolution dataloader evaluation')
    set_seeds(arguments.seed)
    native.setup_logger(name=None, reset=True)
    loader, _, ignore, classes, names = aligned_loader(native, params)
    print(f'Validation images: {len(loader.dataset)}; seed: {arguments.seed}', flush=True)
    if arguments.check_data_only:
        image, target, original = loader.dataset[0]
        print(f'image={tuple(image.shape)}, target={tuple(target.shape)}, original={tuple(original.shape)}')
        return
    destination = Path(params['output_path']).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'params_eval_aligned.yml').write_text(yaml.safe_dump(params, sort_keys=False))
    torch.backends.cudnn.benchmark = params['cudnn']['benchmark']
    torch.backends.cudnn.enabled = params['cudnn']['enabled']
    height, width = params['dataset_pipeline_val_settings']['target_size']
    shapes = [(3, height, width), (classes, height, width)]
    encoder, _ = native.build_cond_encoder(params)
    model, average = [native._build_model(params, shapes, None) for _ in range(2)]
    evaluator = native.Evaluator(model, average, encoder, params, classes, ignore)
    evaluator.load(params['load_from'])
    evaluator.checkpoint_dir = str(destination)
    engine = native.build_engine(evaluator, classes, ignore, params, names)
    engine.run(loader, max_epochs=1)
    native.args.evalInstLevelScore = False
    native.args.evalPixelAccuracy = True
    native.args.JSONOutput = False
    scores = native.evaluateImgLists(
        sorted(evaluator.pred_list), sorted(evaluator.label_list), native.args,
        lambda image: torch.as_tensor(image),
    )
    (destination / 'cts_script_results.json').write_text(json.dumps(scores, indent=2, sort_keys=True))
    summary = {
        'mIoU': scores['averageScoreClasses'],
        'mIoU_percent': scores['averageScoreClasses'] * 100,
        'num_samples': params['evaluation']['evaluations'],
        'num_steps': params['time_steps'],
        'seed': arguments.seed,
        'num_images': len(evaluator.pred_list),
        'checkpoint': str(Path(params['load_from']).resolve()),
        'preprocessing': 'DFM tensor bilinear antialias RGB / tensor nearest GT',
        'ignite_mIoU': float(engine.state.metrics['mIoU']),
    }
    (destination / 'metrics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
