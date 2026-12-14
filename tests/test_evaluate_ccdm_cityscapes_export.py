"""Run with CCDM's environment: python -m unittest discover -s tests -p this_filename."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_ccdm_cityscapes_export import (
    CITYSCAPES_PALETTE, make_export_evaluator, official_scores_from_confusion,
    save_prediction_bundle,
)


class TestBundle(unittest.TestCase):
    def test_pixels_normalization_and_five_pngs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rgb = torch.tensor([0.2, 0.4, 0.6])[:, None, None].expand(3, 4, 8)
            image = (rgb - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
                [0.229, 0.224, 0.225]
            )[:, None, None]
            target = torch.zeros(4, 8, dtype=torch.long)
            prediction = torch.ones_like(target)
            save_prediction_bundle(image, target, prediction, output, 'example.png', 0.25)
            self.assertEqual(len(list(output.rglob('*.png'))), 5)
            for folder in ('Images', 'gt', 'pred', 'overlay'):
                with Image.open(output / folder / 'example.png') as saved:
                    self.assertEqual(saved.size, (8, 4))
                    self.assertEqual(saved.mode, 'RGB')
            rgb_pixels = np.array(Image.open(output / 'Images/example.png'))
            np.testing.assert_array_equal(rgb_pixels[0, 0], [51, 102, 153])
            np.testing.assert_array_equal(
                np.array(Image.open(output / 'gt/example.png'))[0, 0], CITYSCAPES_PALETTE[0]
            )
            prediction_pixels = np.array(Image.open(output / 'pred/example.png'))
            np.testing.assert_array_equal(prediction_pixels[0, 0], CITYSCAPES_PALETTE[1])
            np.testing.assert_array_equal(
                np.array(Image.open(output / 'overlay/example.png')),
                np.rint(0.75 * rgb_pixels + 0.25 * prediction_pixels),
            )

    def test_invalid_alpha_creates_no_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_prediction_bundle(None, None, None, directory, 'bad.png', 1.1)
            self.assertEqual(list(Path(directory).iterdir()), [])


@unittest.skipUnless(importlib.util.find_spec('ignite'), "Run integration tests with CCDM's Python")
class TestNativeInference(unittest.TestCase):
    def run_native(self, samples, cap):
        sys.path.insert(0, '/home/igarashi_25/ccdm-stochastic-segmentation')
        import evaluation.eval_cdm as native
        from torch.utils.data import TensorDataset, DataLoader
        from ddpm.models.diffusion_denoising import DiffusionModel, DenoisingModel

        def tiny_model():
            return DenoisingModel(DiffusionModel('cosine', 250, 20), torch.nn.Identity(),
                                  0.0, None, 'CE', 'datasets.cityscapes')
        params = {
            'dataset_file': 'datasets.cityscapes', 'diffusion_type': 'categorical',
            'evaluation': {'resolution': 'dataloader', 'evaluations': samples,
                           'evaluation_vote_strategy': 'confidence'},
        }
        labels = torch.arange(20).reshape(1, 4, 5).expand(3, -1, -1)
        targets = torch.nn.functional.one_hot(labels, 20).permute(0, 3, 1, 2)
        images = torch.zeros(3, 3, 4, 5)
        loader = DataLoader(TensorDataset(images, targets, labels), batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            evaluator = make_export_evaluator(native)(
                tiny_model(), tiny_model(), torch.nn.Identity(),
                params, 20, 19, output_dir=directory,
                max_visualizations=cap, overlay_alpha=0.5,
            )
            calls = []

            def predict_single(_self, image, condition=None, **kwargs):
                calls.append(image.shape[0])
                predicted_ids = torch.arange(20).reshape(1, 4, 5).remainder(19).expand(image.shape[0], -1, -1)
                probabilities = torch.nn.functional.one_hot(predicted_ids, 20).permute(0, 3, 1, 2).float()
                probabilities[:, 19] = 2.0  # Must be excluded before exporting and metrics.
                return probabilities

            evaluator.predict_single = types.MethodType(predict_single, evaluator)
            evaluator.predict_condition = types.MethodType(lambda _self, image: {'condition': image}, evaluator)
            engine = native.Engine(evaluator.infer_step_categorical)
            cm = native.ConfusionMatrix(num_classes=19)
            cm.attach(engine, 'cm')
            native.mIoU(cm).attach(engine, 'mIoU')
            engine.run(loader)
            self.assertEqual(evaluator.images_cnt, 3)
            self.assertEqual(evaluator.visualized, min(cap, 3))
            self.assertEqual(len(calls), samples * 2)
            self.assertAlmostEqual(float(engine.state.metrics['mIoU']), 1.0)
            scores = official_scores_from_confusion(native, evaluator, engine.state.metrics['cm'])
            self.assertAlmostEqual(scores['averageScoreClasses'], 1.0)
            files = list(Path(directory).rglob('*.png'))
            self.assertEqual(len(files), 5 * min(cap, 3))
            if cap:
                expected = CITYSCAPES_PALETTE[np.arange(20).reshape(4, 5) % 19]
                np.testing.assert_array_equal(
                    np.array(Image.open(Path(directory) / 'pred/0000_00_00.png')), expected
                )
            self.assertEqual(evaluator.pred_list, [])  # No extra ID/debug PNG exports.

    def test_single_sample_cap_does_not_truncate_metrics(self):
        self.run_native(samples=1, cap=1)

    def test_ensemble_exports_the_aggregated_metric_prediction(self):
        self.run_native(samples=3, cap=3)

    def test_zero_cap_still_evaluates_every_image(self):
        self.run_native(samples=1, cap=0)


if __name__ == '__main__':
    unittest.main()
