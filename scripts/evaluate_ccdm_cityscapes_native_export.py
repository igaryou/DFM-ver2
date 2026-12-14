"""Export five Cityscapes PNGs per input using CCDM's native 250-step inference.

Run with CCDM's Python environment. Uses CCDM's original PIL resize pipeline;
existing CCDM and DFM evaluation scripts are unchanged. Outputs are saved under
OUTPUT_BASE/num_samples/250/. The visualization cap does not limit evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import yaml

def native_loader(native, params):
    """Keep CCDM's original transforms and enable the original-label metadata."""
    result = native._build_datasets(params)
    dataset = result[0].dataset
    while not hasattr(dataset, 'return_metadata') and hasattr(dataset, 'dataset'):
        dataset = dataset.dataset
    if not hasattr(dataset, 'return_metadata'):
        raise ValueError('Dataset does not support original-label metadata')
    dataset.return_metadata = True
    return result


CITYSCAPES_PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
    [0, 80, 100], [0, 0, 230], [119, 11, 32], [0, 0, 0],
], dtype=np.uint8)


def save_prediction_bundle(image, target, prediction, destination, filename, alpha=0.5):
    """Undo ImageNet normalization; save four RGB PNGs and one comparison."""
    if not 0 <= alpha <= 1:
        raise ValueError('overlay alpha must be between 0 and 1')
    image = image.detach().float().cpu()
    mean = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = image.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    rgb = np.rint((image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    def colorize(mask):
        indices = mask.detach().cpu().numpy().astype(np.int64)
        indices = np.where((indices >= 0) & (indices < 20), indices, 19)
        return CITYSCAPES_PALETTE[indices]

    gt, pred = colorize(target), colorize(prediction)
    if rgb.shape != gt.shape or gt.shape != pred.shape:
        raise ValueError('Input, GT, and prediction must have identical sizes')
    overlay = np.rint((1 - alpha) * rgb.astype(np.float32) + alpha * pred.astype(np.float32)).clip(0, 255).astype(np.uint8)
    destination = Path(destination)
    for folder, pixels in [('Images', rgb), ('gt', gt), ('pred', pred), ('overlay', overlay)]:
        path = destination / folder / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    try:
        for axis, pixels, title in zip(
            axes, (rgb, gt, pred), ('image', 'ground truth', 'CCDM prediction')
        ):
            axis.imshow(pixels)
            axis.set_title(title)
            axis.axis('off')
        path = destination / 'comparison' / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.tight_layout()
        figure.savefig(path, bbox_inches='tight')
    finally:
        plt.close(figure)


def make_export_evaluator(native):
    """Keep native inference and void exclusion; export its exact metric inputs."""
    class ExportEvaluator(native.Evaluator):
        def __init__(self, *args, output_dir, max_visualizations, overlay_alpha, **kwargs):
            super().__init__(*args, **kwargs)
            self.output_dir = Path(output_dir)
            self.max_visualizations = max_visualizations
            self.overlay_alpha = overlay_alpha
            self.visualized = 0

        def save_preds(self, label, pred):
            # Native metric computation operates on tensors. No extra raw/debug PNGs.
            pass

        @torch.no_grad()
        def infer_step_categorical(self, engine, batch):
            result = super().infer_step_categorical(engine, batch)
            remaining = max(self.max_visualizations - self.visualized, 0)
            count = min(batch[0].shape[0], remaining)
            if count:
                predictions = result['y_pred'][:count].argmax(dim=1)
                for index in range(count):
                    filename = f'{engine.state.iteration - 1:04d}_00_{index:02d}.png'
                    save_prediction_bundle(
                        batch[0][index], result['y'][index], predictions[index],
                        self.output_dir, filename, self.overlay_alpha,
                    )
                    self.visualized += 1
            return result

    return ExportEvaluator


def official_scores_from_confusion(native, evaluator, confusion):
    """Apply the bundled Cityscapes IoU calculation without saving ID-mask PNGs."""
    from evaluation.cs_eval import generateMatrix, getIouScoreForLabel, getScoreAverage
    from cityscapesscripts.helpers.labels import id2label
    matrix = generateMatrix(native.args)
    label_ids = evaluator.dataset_module_config.train_id_to_id[:19]
    matrix[np.ix_(label_ids, label_ids)] = confusion.detach().cpu().numpy()
    scores = {id2label[int(label)].name: getIouScoreForLabel(int(label), matrix, native.args)
              for label in label_ids}
    return {'classScores': scores, 'averageScoreClasses': getScoreAverage(scores, native.args)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ccdm-root', default='/home/igarashi_25/ccdm-stochastic-segmentation')
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', help='Override config.load_from (matching architecture required)')
    parser.add_argument('--output-base', required=True)
    parser.add_argument('--num-samples', type=int, help='Override evaluation.evaluations')
    parser.add_argument('--max-visualizations', type=int, default=5000,
                        help='Maximum number of inputs to visualize; zero saves metrics only')
    parser.add_argument('--overlay-alpha', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--check-data-only', action='store_true')
    arguments = parser.parse_args()
    if not 0 <= arguments.overlay_alpha <= 1:
        parser.error('--overlay-alpha must be between 0 and 1')
    if arguments.max_visualizations < 0:
        parser.error('--max-visualizations must be nonnegative')
    params = yaml.safe_load(Path(arguments.config).read_text())
    if params['dataset_file'] != 'datasets.cityscapes' or params['evaluation']['resolution'] != 'dataloader':
        parser.error('Requires Cityscapes fixed-resolution (dataloader) evaluation')
    if params['time_steps'] != 250:
        parser.error('This evaluator requires time_steps=250')
    if 'torchvision_normalise' not in params['dataset_pipeline_val']:
        parser.error('Requires torchvision_normalise for the exported RGB images')
    if arguments.num_samples is not None:
        params['evaluation']['evaluations'] = arguments.num_samples
    samples = params['evaluation']['evaluations']
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        parser.error('The sample count must be a positive integer')
    if params.get('distributed') or params.get('multigpu'):
        parser.error('Use single-GPU evaluation')
    if arguments.checkpoint:
        params['load_from'] = arguments.checkpoint
    if not params.get('load_from'):
        parser.error('A checkpoint must be specified')
    destination = Path(arguments.output_base).expanduser().resolve() / str(samples) / '250'
    params['output_path'] = str(destination)
    sys.path.insert(0, str(Path(arguments.ccdm_root).resolve()))
    import evaluation.eval_cdm as native
    from ddpm_eval import set_seeds

    set_seeds(arguments.seed)
    native.setup_logger(name=None, reset=True)
    loader, _, ignore, classes, names = native_loader(native, params)
    print(f'Validation images: {len(loader.dataset)}; export directory: {destination}', flush=True)
    if arguments.check_data_only:
        image, target, original = loader.dataset[0]
        print(f'image={tuple(image.shape)}, target={tuple(target.shape)}, original={tuple(original.shape)}')
        return
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'params_eval_export.yml').write_text(yaml.safe_dump(params, sort_keys=False))
    settings = {
        'config_file': str(Path(arguments.config).resolve()),
        'checkpoint': str(Path(params['load_from']).resolve()),
        'seed': arguments.seed,
        'overlay_alpha': arguments.overlay_alpha,
        'max_visualizations': arguments.max_visualizations,
        'num_samples': samples,
        'num_steps': 250,
        'preprocessing': 'CCDM native PIL bilinear RGB / PIL nearest GT',
    }
    (destination / 'export_settings.json').write_text(json.dumps(settings, indent=2))
    torch.backends.cudnn.benchmark = params['cudnn']['benchmark']
    torch.backends.cudnn.enabled = params['cudnn']['enabled']
    height, width = params['dataset_pipeline_val_settings']['target_size']
    shapes = [(3, height, width), (classes, height, width)]
    encoder, _ = native.build_cond_encoder(params)
    model, average = [native._build_model(params, shapes, None) for _ in range(2)]
    evaluator = make_export_evaluator(native)(
        model, average, encoder, params, classes, ignore,
        output_dir=destination, max_visualizations=arguments.max_visualizations,
        overlay_alpha=arguments.overlay_alpha,
    )
    evaluator.load(params['load_from'])
    engine = native.build_engine(evaluator, classes, ignore, params, names)
    engine.run(loader, max_epochs=1)
    scores = official_scores_from_confusion(native, evaluator, engine.state.metrics['cm'])
    (destination / 'cts_script_results.json').write_text(json.dumps(scores, indent=2))
    summary = {
        **settings,
        'mIoU': scores['averageScoreClasses'],
        'mIoU_percent': scores['averageScoreClasses'] * 100,
        'class_iou': list(scores['classScores'].values()),
        'ignite_mIoU': float(engine.state.metrics['mIoU']),
        'num_images': evaluator.images_cnt,
        'num_visualized': evaluator.visualized,
        'aggregation': params['evaluation']['evaluation_vote_strategy'],
        'preprocessing': 'CCDM native PIL bilinear RGB / PIL nearest GT',
    }
    (destination / 'metrics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
