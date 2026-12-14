"""Integration check in CCDM's Python environment; no GPU or models required."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_ccdm_cityscapes_native_export import native_loader


class TestNativePreprocessing(unittest.TestCase):
    def test_matches_original_pil_rgb_and_gt(self):
        sys.path.insert(0, '/home/igarashi_25/ccdm-stochastic-segmentation')
        import evaluation.eval_cdm as native
        from datasets.cityscapes_config import encode_target
        from datasets.pipelines.transforms import Resize
        params = yaml.safe_load((ROOT / 'results/cityscapes/comparison_audit/params_eval_ccdm_uniform_samples1.yml').read_text())
        loader, *_ = native_loader(native, params)
        dataset = loader.dataset
        self.assertEqual(loader.batch_size, 8)
        self.assertEqual(len(dataset), 500)
        self.assertTrue(any(isinstance(t, Resize) for t in dataset.common_transforms.transforms))
        original = dataset.source_dataset
        for index in (0, 100, 499):
            with self.subTest(index=index):
                image, target, full_target = dataset[index]
                raw_image, raw_target = original[index]
                rgb_expected = TF.normalize(TF.to_tensor(raw_image.resize((512, 256), Image.BILINEAR)),
                                           [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                gt_expected = torch.from_numpy(encode_target(np.array(raw_target.resize((512, 256), Image.NEAREST)))).long()
                full_expected = torch.from_numpy(encode_target(np.array(raw_target))).long()
                self.assertTrue(torch.equal(image, rgb_expected))
                self.assertTrue(torch.equal(target.argmax(0), gt_expected))
                self.assertTrue(torch.equal(full_target.long(), full_expected))


if __name__ == '__main__':
    unittest.main()
