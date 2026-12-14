from copy import deepcopy
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import TensorDataset

from config import DEFAULT_CONFIG
import evaluate_export as export
from visualization import colorize


def config_for_export():
    config = deepcopy(DEFAULT_CONFIG)
    config['runtime'].update(device='cpu', amp=False)
    config['dataset'].update(num_workers=0, pin_memory=False)
    config['source']['fixed_std'] = 0.6
    config['evaluation'].update(num_samples=1, num_steps=30)
    return config


def test_five_pngs_restore_normalization_and_blend_prediction(tmp_path):
    config = config_for_export()
    config['augmentation']['normalize'].update(
        enabled=True, mean=[0.1, 0.2, 0.3], std=[0.2, 0.3, 0.4]
    )
    rgb = torch.tensor([0.2, 0.4, 0.6])[:, None, None].expand(3, 4, 8)
    normalization = config['augmentation']['normalize']
    image = (rgb - torch.tensor(normalization['mean'])[:, None, None]) / torch.tensor(
        normalization['std']
    )[:, None, None]
    target = torch.zeros(4, 8, dtype=torch.long)
    prediction = torch.ones_like(target)
    export.save_prediction_bundle(
        image, target, prediction, tmp_path, 'example.png', config, 0.25
    )
    assert len(list(tmp_path.rglob('*.png'))) == 5
    for folder in ('Images', 'gt', 'pred', 'overlay'):
        with Image.open(tmp_path / folder / 'example.png') as saved:
            assert saved.size == (8, 4)
            assert saved.mode == 'RGB'
    image_pixels = np.asarray(Image.open(tmp_path / 'Images/example.png'))
    expected_rgb = np.array([51, 102, 153], dtype=np.uint8)
    np.testing.assert_array_equal(image_pixels[0, 0], expected_rgb)
    np.testing.assert_array_equal(
        np.asarray(Image.open(tmp_path / 'gt/example.png')), colorize(target)
    )
    np.testing.assert_array_equal(
        np.asarray(Image.open(tmp_path / 'pred/example.png')), colorize(prediction)
    )
    expected_overlay = np.rint(0.75 * image_pixels + 0.25 * colorize(prediction))
    np.testing.assert_array_equal(
        np.asarray(Image.open(tmp_path / 'overlay/example.png')), expected_overlay
    )


@pytest.mark.parametrize('samples', [1, 3])
def test_evaluation_exports_limit_and_uses_ensemble(tmp_path, monkeypatch, samples):
    config = config_for_export()
    config['evaluation'].update(
        batch_size=2, num_samples=samples, save_predictions=True, max_visualizations=1
    )
    model = torch.nn.Linear(1, 1)
    checkpoint = tmp_path / 'tiny.pt'
    torch.save({'model': model.state_dict()}, checkpoint)
    monkeypatch.setattr(export, 'build_models', lambda *_: (model, None))
    monkeypatch.setattr(export, 'validate_cfg_checkpoint', lambda *_: None)
    images = torch.ones(3, 3, 4, 8) * 0.5
    targets = torch.zeros(3, 4, 8, dtype=torch.long)
    monkeypatch.setattr(export, 'build_dataset', lambda *_args, **_kw: TensorDataset(images, targets))
    calls = []

    def predict(_model, _source, image, _config, **_kwargs):
        calls.append(image.shape[0])
        return torch.zeros(image.shape[0], 4, 8, dtype=torch.long)

    def unexpected(*_args, **_kwargs):
        pytest.fail('Wrong inference branch')

    monkeypatch.setattr(export, 'sample_segmentation', predict if samples == 1 else unexpected)
    monkeypatch.setattr(export, 'sample_segmentation_ensemble', predict if samples > 1 else unexpected)
    result = export.evaluate_export(config, checkpoint, tmp_path / 'iwait')
    destination = tmp_path / 'iwait' / '0.6' / str(samples) / '30'
    assert calls == [2, 1]  # The visualization cap must not truncate metric evaluation.
    assert result['pixel_acc'] == 1.0
    assert len(list(destination.rglob('*.png'))) == 5
    exported_metrics = json.loads((destination / 'metrics.json').read_text())
    assert exported_metrics['num_samples'] == samples
    assert exported_metrics['boundary_miou'] == 1.0
    assert exported_metrics['boundary_f1'] == 1.0
    # Each 4×8 mask contributes 20 edge pixels, including images not exported as PNGs.
    assert exported_metrics['boundary_counts'][0][0] == 3 * 20
    settings = json.loads((destination / 'export_settings.json').read_text())
    assert settings['source_fixed_std'] == 0.6
    assert settings['overlay_alpha'] == 0.5


def test_invalid_overlay_alpha_fails_before_evaluation(tmp_path):
    with pytest.raises(ValueError, match='overlay_alpha'):
        export.evaluate_export(config_for_export(), 'missing.pt', tmp_path, 1.1)
