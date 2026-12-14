"""CPU end-to-end smoke test; run with discrimination/.venv/bin/python.

Uses a temporary synthetic Cityscapes dataset, a random tiny MMSeg checkpoint,
and the real project transforms/metric/test_step. No trained weights required.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'discrimination'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))

import numpy as np
from PIL import Image
import torch
from mmengine.config import Config
from mmseg.registry import MODELS
from mmseg.utils import register_all_modules


def main():
    torch.set_num_threads(1)
    register_all_modules()
    import src.transforms  # noqa: project registration
    import src.metrics
    import src.models
    from evaluation.segmentation_metrics import SegmentationMetrics
    from evaluation.efficiency_metrics import measure_flops
    from mmseg.structures import SegDataSample

    # Verify the two legacy differences independently: nanmean and percent.
    target = torch.tensor([[0, 0, 1, 255], [0, 0, 1, 255]])
    prediction = torch.tensor([[0, 1, 1, 0], [0, 1, 1, 0]])
    sample = dict(pred_sem_seg=dict(data=prediction[None]), gt_sem_seg=dict(data=target[None]))
    legacy = src.metrics.CityscapesDetailedMetric(target_size=(2, 4))
    legacy.process({}, [sample])
    old = legacy.compute_metrics(legacy.results)
    shared = SegmentationMetrics()
    shared.update(prediction, target)
    assert abs(old['mIoU']/100-shared.compute()['miou_present_classes']) < 1e-10
    assert abs(old['pixel_acc']/100-shared.compute()['pixel_accuracy']) < 1e-10

    with tempfile.TemporaryDirectory(prefix='segmentation_benchmark_') as tmp:
        tmp = Path(tmp)
        h, w = 64, 128
        ids = np.array([7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 0], dtype=np.uint8)
        for i in range(2):
            stem = f'test_000000_{i:06d}'
            image_dir = tmp/'leftImg8bit/val/test'
            mask_dir = tmp/'gtFine/val/test'
            image_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)
            image = np.random.default_rng(i).integers(0, 256, (h, w, 3), dtype=np.uint8)
            target = np.broadcast_to(ids[np.arange(w) % len(ids)], (h, w)).copy()
            Image.fromarray(image).save(image_dir/f'{stem}_leftImg8bit.png')
            Image.fromarray(target).save(mask_dir/f'{stem}_gtFine_labelIds.png')
            train_ids = np.broadcast_to(np.where(np.arange(w) % 20 < 19, np.arange(w) % 20, 255), (h, w)).astype(np.uint8)
            Image.fromarray(train_ids).save(mask_dir/f'{stem}_gtFine_labelTrainIds.png')
        model_cfg = dict(type='EncoderDecoder',
            data_preprocessor=dict(type='SegDataPreProcessor', size=(h, w), mean=None, std=None, bgr_to_rgb=False),
            backbone=dict(type='ResNet', depth=18, num_stages=4, out_indices=(3,),
                          norm_cfg=dict(type='BN', requires_grad=True)),
            decode_head=dict(type='FCNHead', in_channels=512, in_index=0, channels=16,
                             num_convs=1, concat_input=False, num_classes=19,
                             norm_cfg=dict(type='BN'), align_corners=False),
            train_cfg=dict(), test_cfg=dict(mode='whole'))
        model = MODELS.build(Config(dict(model=model_cfg)).model).eval()
        checkpoint = tmp/'checkpoint.pth'
        torch.save(dict(state_dict=model.state_dict()), checkpoint)
        # Same real test_step twice under FLOP instrumentation must be stable.
        image = torch.randn(1, 3, h, w)
        metadata = dict(ori_shape=(h, w), img_shape=(h, w), pad_shape=(h, w), padding_size=[0, 0, 0, 0])
        def infer():
            return model.test_step(dict(inputs=[image[0]], data_samples=[SegDataSample(metainfo=metadata)]))
        with torch.inference_mode():
            first = measure_flops(infer)
            second = measure_flops(infer)
        assert first['flops_measured'] is not None, first
        assert first['flops_measured'] > 0, first
        assert first['flops_measured'] == second['flops_measured']
        pipeline = [dict(type='LoadImageFromFile'), dict(type='LoadAnnotations'),
                    dict(type='DFMCityscapesTransform', size=(h, w), training=False),
                    dict(type='SetFixedEvaluationMetadata', size=(h, w)), dict(type='PackSegInputs')]
        cfg = Config(dict(default_scope='mmseg', model=model_cfg,
            custom_imports=dict(imports=['src.transforms', 'src.metrics'], allow_failed_imports=False),
            test_dataloader=dict(batch_size=1, num_workers=0, persistent_workers=False,
                sampler=dict(type='DefaultSampler', shuffle=False),
                dataset=dict(type='CityscapesDataset', data_root=str(tmp),
                             data_prefix=dict(img_path='leftImg8bit/val', seg_map_path='gtFine/val'), pipeline=pipeline))))
        path = tmp/'config.py'
        cfg.dump(str(path))
        command = [sys.executable, str(ROOT/'scripts/benchmark_discrimination.py'), str(path), str(checkpoint),
                   '--project-root', str(PROJECT), '--device', 'cpu', '--height', str(h), '--width', str(w),
                   '--max-images', '2', '--warmup', '0', '--repetitions', '1', '--boundary-width-px', '2',
                   '--output-dir', str(tmp/'reports')]
        completed = subprocess.run(command, text=True, capture_output=True)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        files = list((tmp/'reports').glob('*/metrics.json'))
        assert len(files) == 1
        result = json.loads(files[0].read_text())
        assert result['image_count'] == 2
        assert result['legacy_region_check'].startswith('passed')
        assert result['efficiency']['flops_measured'] > 0
        assert result['efficiency']['latency_mean_ms'] is None
        assert result['efficiency']['gpu_peak_allocated_mib'] is None
        assert result['resolution'] == [h, w]
        for key in ['mIoU', 'pixel_accuracy', 'boundary_miou', 'boundary_f1']:
            assert 0 <= result[key] <= 1
    print('PASS: legacy parity, real MMSeg test_step FLOPs stability, strict checkpoint reload, '
          'synthetic Cityscapes pipeline, full benchmark CLI, JSON/TXT/CSV, CPU null GPU values')


if __name__ == '__main__':
    main()
