"""Use the discrimination project's configured MMSeg test pipeline and API."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from evaluation.benchmark import Accuracy, add_arguments, validate_arguments, save_results, configure_runtime
    from evaluation.efficiency_metrics import benchmark_efficiency, precision_context
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--project-root', default=str(ROOT.parent / 'discrimination'))
    args = parser.parse_args()
    validate_arguments(args)
    # src.transforms / src.models must resolve in discrimination, not DFM.
    sys.path.insert(0, str(Path(args.project_root).resolve()))
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint, set_random_seed
    from mmengine.utils import import_modules_from_strings
    from mmseg.registry import MODELS
    from mmseg.utils import register_all_modules
    from mmseg.structures import SegDataSample
    from src.metrics import CityscapesDetailedMetric

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(args.config)
    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg.custom_imports)
    set_random_seed(args.seed, deterministic=args.deterministic)
    configure_runtime(args)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is unavailable; use --device cpu for CPU checks')
    model = MODELS.build(cfg.model).to(device)
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.eval()
    dataloader_cfg = cfg.test_dataloader.copy()
    dataloader_cfg.batch_size = 1
    loader = Runner.build_dataloader(dataloader_cfg, seed=args.seed)
    accuracy = Accuracy(255, args)
    legacy = CityscapesDetailedMetric(target_size=(args.height, args.width))
    first_infer = None
    for index, batch in enumerate(loader):
        if args.max_images is not None and index >= args.max_images:
            break
        image = batch['inputs'][0].to(device)
        sample = batch['data_samples'][0]
        if tuple(image.shape[-2:]) != (args.height, args.width):
            raise ValueError('Pipeline resolution differs; use a matching config/--height/--width')
        if tuple(sample.metainfo['ori_shape'][:2]) != (args.height, args.width):
            raise ValueError('Pipeline must preserve the fixed evaluation resolution in ori_shape')
        metadata = sample.metainfo

        def infer(image=image, metadata=metadata):
            # Inputs are resident on GPU before timing. Preprocessing, backbone,
            # decoder and standard MMSeg postprocess including argmax are included.
            return model.test_step(dict(inputs=[image], data_samples=[SegDataSample(metainfo=metadata)]))

        if first_infer is None:
            first_infer = infer
        with torch.inference_mode(), precision_context(device, args.precision):
            outputs = infer()
        prediction = outputs[0].pred_sem_seg.data[0]
        target = sample.gt_sem_seg.data[0]
        accuracy.update(prediction, target)
        # Exercise the existing metric on the exact same prediction/GT pair.
        outputs[0].gt_sem_seg = sample.gt_sem_seg
        legacy.process(batch, outputs)
    result = accuracy.compute()
    del outputs, prediction, target, image, sample, batch, infer
    old = legacy.compute_metrics(legacy.results)
    if abs(old['pixel_acc']/100-result['legacy_discrimination_pixel_accuracy']) > 1e-6 or abs(old['mIoU']/100-result['legacy_discrimination_miou']) > 1e-6:
        raise RuntimeError('Region metrics disagree with existing discrimination evaluator')
    result.update(project='discrimination', dataset='Cityscapes', model=cfg.model.type,
                  config=str(Path(args.config).resolve()), checkpoint=str(Path(args.checkpoint).resolve()),
                  resolution=[args.height, args.width], seed=args.seed, precision=args.precision,
                  legacy_region_check='passed on identical predictions; legacy is percent and nanmean',
                  dataset_config=cfg.test_dataloader.dataset.to_dict(),
                  model_config=cfg.model.to_dict(),
                  inference_scope='MMSeg model.test_step: resident image, data preprocessor, '
                  'backbone, decode head, postprocess and final mask; auxiliary training heads are not executed',
                  parameter_scope='all loaded model parameters, including training auxiliary heads if present')
    if not args.skip_efficiency:
        result['efficiency'] = benchmark_efficiency(first_infer, [model], device, args.precision,
                                                    args.warmup, args.repetitions)
    print(save_results(result, args.output_dir, 'discrimination'), flush=True)


if __name__ == '__main__':
    main()
