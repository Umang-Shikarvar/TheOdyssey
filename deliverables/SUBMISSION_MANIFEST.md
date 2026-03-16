# ClearSky Submission Manifest

Generated: March 16, 2026
Team: TheOdyssey

## Included Deliverables
- `ClearSky_Final_Report.tex`
- `ClearSky_Final_Report.pdf` (if compiled)
- `PS_REQUIREMENTS_TRACEABILITY.md`
- `EVALUATION_PLAN.md`
- `CLASSICAL_BASELINE_COMPARISON_REPORT.md`
- `RESULTS_TEMPLATE.csv`
- `classical_baseline_comparison_20260316_092051.csv`
- `classical_baseline_comparison_20260316_092051.json`
- `SUBMISSION_CHECKLIST.md`

## Model/Code References
- `model/configs/train/train_theodyssey_precomputed_multigaussian.yaml`
- `model/datasets/lrhr_burst_wrapper.py`
- `model/models/gaussian.py`
- `model/train_gaussian.py`

## Current Reported Metrics
- Training snapshot: epoch 2/100, train loss 0.0621, val PSNR 45.7345
- Classical baseline subset:
  - Bicubic: PSNR 50.3325, SSIM 0.9650
  - Wiener: PSNR 48.3111, SSIM 0.9472
  - Tikhonov: PSNR 48.2859, SSIM 0.9479
