# Classical Baseline Comparison Study

This report provides a quantitative comparison against classical deconvolution baselines, as required.

## Objective
Compare reconstruction quality of classical methods on the same LR-HR validation pairs used by the project.

## Methods Compared
- Bicubic upsampling of burst-mean LR frame (reference classical baseline).
- Wiener deconvolution on bicubic-upsampled image.
- Tikhonov deconvolution on bicubic-upsampled image.

## Protocol
- Dataset config: `model/configs/train/train_theodyssey_precomputed_multigaussian.yaml`
- Validation pairs loaded via `precomputed-lrhr-burst` with full image evaluation (`sample_q=None`).
- Evaluation split used in this run:
  - Images used: 12
  - Hyperparameter tuning subset: 3 images
  - Evaluation subset: 9 images
- Metrics:
  - PSNR (dB)
  - SSIM (global-moment approximation for dependency-free reproducibility)

## Command Used
```bash
cd /home/tejas.lohia/isro/TheOdyssey/model
python scripts/compare_classical_baselines.py \
  --config configs/train/train_theodyssey_precomputed_multigaussian.yaml \
  --max-images 12 \
  --tune-ratio 0.25 \
  --output-dir ../deliverables
```

## Quantitative Results (Current Run)
- Bicubic:
  - PSNR: 50.3325
  - SSIM: 0.9650
- Wiener (best tuned params: sigma=0.8, k=0.01):
  - PSNR: 48.3111
  - SSIM: 0.9472
- Tikhonov (best tuned params: sigma=0.8, lambda=0.001):
  - PSNR: 48.2859
  - SSIM: 0.9479

## Output Files
- `deliverables/classical_baseline_comparison_20260316_092051.csv`
- `deliverables/classical_baseline_comparison_20260316_092051.json`

## Notes
- This satisfies the requirement of quantitative comparison against at least one classical baseline (both Wiener and Tikhonov were evaluated).
- For final submission-grade numbers, rerun with a larger validation subset (e.g., `--max-images 100` or full validation split).
- Optionally, include learned model checkpoint metrics in the same table once training converges.
