"""Independent numerical checks for the additive shared evaluation package."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.boundary_metrics import BoundaryMetrics, dilate_disk
from evaluation.segmentation_metrics import SegmentationMetrics
from evaluation.efficiency_metrics import benchmark_efficiency, count_parameters, measure_flops
from evaluation.benchmark import Accuracy, save_results
from metrics import SegmentationMetrics as LegacyMetrics


def square(size=40):
    gt = np.zeros((size, size), dtype=np.int64)
    gt[size//4:3*size//4, size//4:3*size//4] = 1
    return gt


@pytest.mark.parametrize('shape', [(19, 38), (38, 76), (256, 512)])
def test_all_19_classes_perfect(shape):
    gt = np.broadcast_to(np.arange(shape[0])[:, None] % 19, shape).copy()
    metric = BoundaryMetrics(width_px=2)
    metric.update(gt, gt)
    result = metric.compute()
    assert result['boundary_miou'] == result['boundary_f1'] == 1
    assert result['boundary_iou_per_class'] == [1]*19
    assert np.isfinite(result['boundary_f1_per_class']).all()


def test_shift_reduces_iou_and_f1():
    gt = square()
    pred = np.roll(gt, 5, axis=1)
    metric = BoundaryMetrics(width_px=1, tolerance_px=0)
    metric.update(pred, gt)
    result = metric.compute()
    assert 0 < result['boundary_iou_per_class'][1] < 1
    assert 0 < result['boundary_f1_per_class'][1] < 1
    tolerant = BoundaryMetrics(width_px=1, tolerance_px=5)
    tolerant.update(pred, gt)
    assert tolerant.compute()['boundary_f1_per_class'][1] == 1


def test_euclidean_tolerance_is_not_square():
    point = np.zeros((7, 7), dtype=bool)
    point[3, 3] = True
    dilated = dilate_disk(point, 2)
    assert dilated[3, 5]
    assert not dilated[5, 5]


def test_ignore_prediction_changes_have_no_effect():
    gt = square()
    gt[:, 18:22] = 255
    a, b = gt.copy(), gt.copy()
    a[gt == 255], b[gt == 255] = 1, 18
    metrics = [BoundaryMetrics(width_px=3), BoundaryMetrics(width_px=3)]
    for metric, pred in zip(metrics, [a, b]):
        metric.update(pred, gt)
    assert metrics[0].compute() == metrics[1].compute()
    assert metrics[0].compute()['boundary_f1'] == 1


def test_void_contact_does_not_create_boundary():
    gt = np.zeros((31, 31), dtype=np.int64)
    gt[10:20, 10:20] = 255
    metric = BoundaryMetrics(width_px=2)
    metric.update(np.zeros_like(gt), gt)
    # Only the image border remains: area = 31^2 - 27^2.
    assert metric.counts[1, 0] == 31**2 - 27**2
    assert metric.counts[3, 0] == 31**2 - 29**2


def test_empty_and_one_sided_classes():
    gt = square()
    metric = BoundaryMetrics(width_px=1)
    metric.update(np.zeros_like(gt), gt)
    result = metric.compute()
    assert result['boundary_f1_per_class'][1] == 0
    assert result['boundary_iou_per_class'][1] == 0
    assert result['boundary_f1_per_class'][18] == 1
    assert result['boundary_iou_per_class'][18] == 1


def test_boundary_dataset_aggregation_and_ratio_width():
    gt = square()
    pred = np.roll(gt, 3, 1)
    separate, batched = BoundaryMetrics(), BoundaryMetrics()
    separate.update(pred, gt)
    separate.update(gt, gt)
    batched.update(np.stack([pred, gt]), np.stack([gt, gt]))
    assert separate.compute() == batched.compute()
    assert separate.compute()['boundary_width_px'] == 1
    large = BoundaryMetrics()
    large.update(np.zeros((256, 512), dtype=np.int64), np.zeros((256, 512), dtype=np.int64))
    assert large.compute()['boundary_width_px'] == 11


def test_region_void_fn_and_hand_calculated_confusion():
    gt = np.array([[0, 0, 1, 1, 255]])
    pred = np.array([[0, 19, 0, 1, 18]])
    metric = SegmentationMetrics()
    metric.update(pred, gt)
    result = metric.compute()
    assert result['pixel_accuracy'] == 0.5
    assert result['iou_per_class'][:2] == [1/3, 1/2]
    assert result['mIoU'] == pytest.approx((1/3 + 1/2)/19)
    assert result['fn_per_class'][:2] == [1, 1]
    assert result['confusion_matrix'][0][19] == 1
    assert result['valid_gt_pixels'] == 4


def test_region_matches_existing_dfm_and_streaming():
    rng = np.random.default_rng(4)
    gt = rng.integers(0, 20, size=(3, 31, 27), dtype=np.int64)
    pred = rng.integers(0, 20, size=gt.shape, dtype=np.int64)
    common = SegmentationMetrics(ignore_index=19)
    old = LegacyMetrics()
    common.update(pred, gt)
    old.update(torch.from_numpy(pred), torch.from_numpy(gt))
    assert common.compute()['pixel_accuracy'] == pytest.approx(old.compute()['pixel_acc'])
    assert common.compute()['mIoU'] == pytest.approx(old.compute()['mIoU'])
    streaming = SegmentationMetrics(ignore_index=19)
    for p, g in zip(pred, gt):
        streaming.update(p, g)
    assert streaming.compute() == common.compute()


def test_parameters_shared_references():
    layer = nn.Linear(3, 2)
    container = nn.ModuleList([layer, layer])
    assert count_parameters([layer, container]) == {'parameters_total': 8, 'parameters_trainable': 8}
    layer.bias.requires_grad_(False)
    assert count_parameters([container])['parameters_trainable'] == 6


def test_flops_are_twice_macs_and_repeatable():
    layer = nn.Linear(3, 2, bias=False)
    x = torch.ones(1, 3)
    results = [measure_flops(lambda: layer(x)) for _ in range(2)]
    assert results[0]['flops_measured'] == 12  # 6 MACs
    assert results[0] == results[1]
    assert results[0]['flops_status'] == 'partial_registered_operations_only'


def test_cpu_efficiency_has_no_fake_gpu_numbers_or_rng_changes():
    layer = nn.Linear(3, 2)
    torch.manual_seed(1)
    state = torch.get_rng_state().clone()
    result = benchmark_efficiency(lambda: layer(torch.randn(1, 3)), [layer], 'cpu', repetitions=2)
    assert torch.equal(state, torch.get_rng_state())
    assert result['latency_mean_ms'] is None
    assert result['gpu_peak_allocated_mib'] is None
    assert result['flops_measured'] == 12
    assert not layer.training


def test_reports_are_finite_and_never_overwrite(tmp_path):
    args = SimpleNamespace(boundary_width_px=1, boundary_width_ratio=.02, boundary_tolerance_px=2)
    accuracy = Accuracy(255, args)
    accuracy.update(square(), square())
    first = save_results(accuracy.compute(), tmp_path, 'test')
    before = (first/'metrics.json').read_bytes()
    second = save_results(accuracy.compute(), tmp_path, 'test')
    assert first != second
    assert (first/'metrics.json').read_bytes() == before
    result = json.loads(before)
    assert result['boundary_f1'] == 1
    assert len((first/'per_class_metrics.csv').read_text().splitlines()) == 20


def test_text_report_separates_metrics_from_experiment_config(tmp_path):
    args = SimpleNamespace(boundary_width_px=2, boundary_width_ratio=.02, boundary_tolerance_px=2)
    accuracy = Accuracy(255, args)
    accuracy.update(square(), square())
    result = accuracy.compute()
    result.update(model_config={'unet': {'base_channels': 64}}, checkpoint='/models/best.pt',
                  resolution=[256, 512], nfe_steps=5, seed=42,
                  efficiency=dict(flops_measured=16756176872174, flops_status='partial_registered_operations_only',
                      latency_mean_ms=176.11912795283058, latency_median_ms=176.14160201628692,
                      latency_std_ms=.45768647352573955, latency_p95_ms=176.81005000777077,
                      gpu_allocated_before_mib=218.0712890625, gpu_peak_allocated_mib=1894.94775390625,
                      gpu_additional_peak_mib=1676.87646484375,
                      parameters_total=53219969, parameters_trainable=53219969,
                      warmup=30, repetitions=470, gpu='NVIDIA RTX 6000 Ada Generation', precision='bf16'))
    directory = save_results(result, tmp_path, 'test')
    text = (directory/'metrics.txt').read_text()
    assert len(text.splitlines()) == 10  # header, separator, exactly eight metrics
    assert '| mIoU | 10.5263 % |' in text  # 2 present classes / fixed 19-class mean
    assert '| Pixel Accuracy | 100.0000 % |' in text
    assert '16,756.1769 GFLOPs/image (partial)' in text
    assert 'mean=176.1191 ms' in text and 'p95=176.8101 ms' in text
    assert 'peak=1,894.9478 MiB' in text and 'total=53,219,969' in text
    assert all(key not in text for key in ('unet', 'base_channels', 'warmup', 'checkpoint', 'bf16'))
    config = json.loads((directory/'experiment_config.json').read_text())
    assert config['model_config'] == result['model_config']
    assert config['checkpoint'] == '/models/best.pt'
    assert config['efficiency_conditions']['warmup'] == 30
    assert config['efficiency_conditions']['repetitions'] == 470
    assert config['boundary_width_px'] == config['boundary_tolerance_px'] == 2
    assert 'latency_mean_ms' not in config['efficiency_conditions']
    # Preserve full machine-readable results and raw precision for existing readers.
    saved = json.loads((directory/'metrics.json').read_text())
    assert saved['efficiency'] == result['efficiency']
    assert saved['mIoU'] == pytest.approx(2/19)


def test_text_report_marks_missing_measurements(tmp_path):
    args = SimpleNamespace(boundary_width_px=1, boundary_width_ratio=.02, boundary_tolerance_px=2)
    accuracy = Accuracy(255, args)
    accuracy.update(square(), square())
    directory = save_results(accuracy.compute(), tmp_path, 'test')
    text = (directory/'metrics.txt').read_text()
    assert '| FLOPs | N/A |' in text
    assert 'mean=N/A' in text and 'peak=N/A' in text and 'total=N/A' in text
    assert json.loads((directory/'experiment_config.json').read_text())['efficiency_enabled'] is False


def test_shape_validation():
    with pytest.raises(ValueError):
        SegmentationMetrics().update(np.zeros((2, 3), dtype=int), np.zeros((3, 2), dtype=int))
    with pytest.raises(ValueError):
        BoundaryMetrics(width_px=0)


def test_production_dfm_adapter_includes_prior_and_nfe():
    # Real sample_segmentation, sample_prior, run_flow_from_state and final argmax,
    # with tiny learned convolutional source/endpoint replacing costly backbones.
    from config import load_config
    config = load_config(ROOT/'configs/cityscapes/original/_base_/cityscapes_256x512_800ep_cfg_no_align.yaml')
    config['dataset']['image_size'] = [8, 8]
    config['model']['state_downsample_factor'] = 1
    config['evaluation']['cfg']['enabled'] = False
    config['evaluation']['num_samples'] = 1
    config['source']['prior_type'] = 'image_gaussian'

    class Source(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 20, 1)
            self.calls = 0
        def forward(self, image):
            self.calls += 1
            mu = self.conv(image)
            return mu + torch.randn_like(mu), mu, torch.zeros_like(mu)

    class Endpoint(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Conv2d(3, 20, 1)
            self.decoder = nn.Conv2d(20, 20, 1)
            self.calls = 0
        def forward_logits(self, x, image, s, t):
            self.calls += 1
            return self.decoder(x + self.encoder(image))

    spec = importlib.util.spec_from_file_location('new_dfm_benchmark', ROOT/'scripts/benchmark_segmentation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source, model = Source(), Endpoint()
    image = torch.randn(1, 3, 8, 8)
    from inference import sample_segmentation
    torch.manual_seed(7)
    expected = sample_segmentation(model, source, image, config, num_steps=1)
    torch.manual_seed(7)
    actual = module.make_infer(model, source, image, config, 1)()
    assert torch.equal(expected, actual)
    values = []
    for steps in [1, 5, 10, 15]:
        model.calls = source.calls = 0
        result = measure_flops(module.make_infer(model, source, image, config, steps))
        assert result['flops_measured'] is not None, result
        assert model.calls == steps and source.calls == 1
        values.append(result['flops_measured'])
    assert all(a < b for a, b in zip(values, values[1:]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_latency_and_memory():
    import time
    layer = nn.Conv2d(3, 4, 3).cuda()
    image = torch.randn(1, 3, 256, 512, device='cuda')
    def infer():
        # Host overhead must be inside the measured wall-time interval.
        time.sleep(.002)
        return layer(image).argmax(1)
    result = benchmark_efficiency(infer, [layer], 'cuda', warmup=2, repetitions=5)
    assert result['latency_mean_ms'] >= 2
    assert result['gpu_peak_allocated_mib'] >= result['gpu_allocated_before_mib']
    assert result['gpu_additional_peak_mib'] > 0


def test_dfm_full_cli_with_real_factory_and_checkpoint(tmp_path):
    import os
    import subprocess
    import yaml
    from PIL import Image
    from config import load_config, DEFAULT_CONFIG
    from model_factory import build_models
    from copy import deepcopy
    config = load_config(ROOT/'configs/cityscapes/diagonal/standard.yaml')
    config['dataset'].update(root=str(tmp_path), image_size=[32, 64], num_workers=0, pin_memory=False)
    config['model'] = deepcopy(DEFAULT_CONFIG['model'])
    config['model'].update(fusion_channels=8, rrdb_blocks=1, rrdb_growth_channels=2)
    config['model']['unet'].update(base_channels=8, channel_mults=[1, 2], num_res_blocks=1,
                                   attention_levels=[], num_heads=1, time_embedding_dim=16)
    config['source'].update(backbone='unet', pretrained=False, decoder_channels=8,
                            freeze=False, freeze_encoder=False, checkpoint=None)
    config['evaluation'].update(original_resolution=False, num_samples=1,
                                random_subset_size=None, max_batches=None)
    config['runtime'].update(amp=False, deterministic=True)
    config['wandb']['enabled'] = False
    config_path = tmp_path/'config.yaml'
    config_path.write_text(yaml.safe_dump(config))
    config = load_config(config_path)
    model, source = build_models(config, torch.device('cpu'))
    checkpoint = tmp_path/'checkpoint.pt'
    torch.save(dict(model=model.state_dict(), source_model=source.state_dict()), checkpoint)
    for path in ['leftImg8bit/val/test', 'gtFine/val/test']:
        (tmp_path/path).mkdir(parents=True)
    Image.fromarray(np.zeros((32, 64, 3), dtype=np.uint8)).save(
        tmp_path/'leftImg8bit/val/test/test_000000_000000_leftImg8bit.png')
    Image.fromarray(np.full((32, 64), 7, dtype=np.uint8)).save(
        tmp_path/'gtFine/val/test/test_000000_000000_gtFine_labelIds.png')
    env = dict(os.environ, OMP_NUM_THREADS='1')
    completed = subprocess.run([str(ROOT/'.venv/bin/python'), str(ROOT/'scripts/benchmark_segmentation.py'),
        str(config_path), str(checkpoint), '--device', 'cpu', '--height', '32', '--width', '64',
        '--nfe', '1', '5', '--warmup', '0', '--repetitions', '1', '--boundary-width-px', '2',
        '--output-dir', str(tmp_path/'reports')], text=True, capture_output=True, env=env)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    files = list((tmp_path/'reports').glob('*/metrics.json'))
    results = sorted([json.loads(file.read_text()) for file in files], key=lambda r: r['nfe_steps'])
    assert len(results) == 2
    assert all(r['legacy_region_check'].startswith('passed') for r in results)
    assert all(r['efficiency']['gpu_peak_allocated_mib'] is None for r in results)
    assert results[0]['efficiency']['flops_measured'] < results[1]['efficiency']['flops_measured']
    assert 'strictly increase with steps: True' in completed.stdout
