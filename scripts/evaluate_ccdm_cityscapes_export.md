# CCDM Cityscapes: 5-image export

Use CCDM's existing Python environment. This new script reuses CCDM inference and
the separate DFM-aligned loader. Neither existing evaluation script is edited.
The diffusion step count must remain 250.

```bash
cd /home/igarashi_25/ccdm-stochastic-segmentation
DFM_DIR=/home/igarashi_25/DFM
CUDA_VISIBLE_DEVICES=0 uv run --no-project .venv/bin/python \
  "${DFM_DIR}/scripts/evaluate_ccdm_cityscapes_export.py" \
  --config "${DFM_DIR}/results/cityscapes/comparison_audit/params_eval_ccdm_uniform_samples1.yml" \
  --output-base /home/igarashi_25/ccdm-stochastic-segmentation/logs/cdm_dino_256x512_b4_800ep/iwait \
  --num-samples 1 \
  --max-visualizations 5000 \
  --overlay-alpha 0.5 \
  --seed 0
```

Outputs are under `OUTPUT_BASE/1/250/`:

- `Images/`: RGB input after undoing ImageNet normalization.
- `gt/`: color GT, with void in black.
- `pred/`: color CCDM prediction after aggregation and void-channel exclusion.
- `overlay/`: RGB input blended with the prediction.
- `comparison/`: image / ground truth / CCDM prediction, side by side.
- `metrics.json`: mIoU, per-class IoU, sample/step counts, evaluated/exported counts.
- `cts_script_results.json`: class IoU and average, computed using the bundled
  Cityscapes functions on the accumulated confusion matrix. This is a compact
  class-IoU report; it does not contain the full native script's other metrics.
- `params_eval_export.yml`, `export_settings.json`: effective settings.

The five folders use matching PNG filenames in DFM's batch/item/image format.
Four individual images have no borders or titles and retain evaluation resolution.
The visualization cap counts inputs. All inputs still contribute to mIoU; setting
`--max-visualizations 0` saves metrics only. No extra ID/debug mask PNGs are saved.
No second inference pass is performed for visualization.

Change `--num-samples` for ensemble evaluation. Use an output base specific to the
checkpoint, variant, or seed to keep separate runs: rerunning the same destination
reuses filenames and does not remove old images left by earlier runs.
For the with_void model, use the matching `params_eval_ccdm_with_void_samples1.yml`
and a separate output base. `--checkpoint` can override the weights path but the
architecture must match the supplied YAML.

Append `--check-data-only` to validate the dataset without loading models or running
inference. The loader follows DFM's tensor bilinear-antialias RGB resize and tensor
nearest GT resize; this differs from CCDM's native PIL preprocessing.

Verification (no real GPU inference):

```bash
cd /home/igarashi_25/DFM
CUDA_VISIBLE_DEVICES='' /home/igarashi_25/ccdm-stochastic-segmentation/.venv/bin/python \
  -m unittest discover -s tests -p test_evaluate_ccdm_cityscapes_export.py -v
```
