# ClearSky Submission Checklist

Use this checklist to assemble final submission artifacts once training completes.

## A. Mandatory Artifacts
- [ ] Final method note describing architecture and physics assumptions.
- [ ] Reproducibility instructions (environment, train command, eval command).
- [ ] Final model checkpoint.
- [ ] Training config used for final run.
- [ ] Quantitative metrics table (PSNR, SSIM, Strehl, FWHM, photometric, astrometric).
- [ ] Qualitative comparison figures (input LR burst, baseline, reconstructed, HR target if available).

## B. Recommended Artifacts
- [ ] Ablation: no cross-attention vs cross-attention.
- [ ] Ablation: single-frame vs multi-frame.
- [ ] Runtime and memory profile.
- [ ] Failure-case analysis.

## C. Scientific Validity Checks
- [ ] No hallucinated point sources in sparse regions.
- [ ] Flux preservation on bright stars (photometric check).
- [ ] Centroid stability under restoration (astrometric check).
- [ ] FWHM and Strehl computed on identical source sets.

## D. Repository Artifacts to Include
- [ ] `model/configs/train/train_theodyssey_precomputed_multigaussian.yaml`
- [ ] `model/datasets/lrhr_burst_wrapper.py`
- [ ] `model/models/gaussian.py`
- [ ] `model/train_gaussian.py`
- [ ] this `deliverables/` folder

## E. Final Packaging
- [ ] Run `model/scripts/package_submission_bundle.sh`.
- [ ] Verify generated bundle has checkpoint, config, logs, and deliverables docs.
- [ ] Upload/submit the generated bundle and summary report.
