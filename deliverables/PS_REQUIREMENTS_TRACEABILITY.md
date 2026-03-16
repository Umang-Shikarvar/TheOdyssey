# ClearSky PS Requirements Traceability

This document maps each requirement from the ClearSky problem statement to the implemented pipeline in this repository.

## R1. Spatially Variant PSF Estimation
- PS requirement: estimate a unique blur model h(x, y) across the field.
- Implementation:
  - `model/models/gaussian.py` uses per-location Gaussian parameter prediction from encoder logits.
  - `weighted_gaussian_parameters()` computes location-wise sigma_x, sigma_y, opacity, and rho.
  - `query_rgb()` performs Gaussian rasterization/splatting with spatially dependent kernels.
- Status: Implemented.

## R2. Multi-Frame Image Restoration
- PS requirement: combine short exposure sequence into a single restored image.
- Implementation:
  - `model/models/gaussian.py` class `MultiImageGaussianSplatter` ingests `[B, N, C, H, W]`.
  - Shared encoder on all LR frames followed by cross-attention feature fusion.
  - Fused representation passed through GaussianSR decoding pipeline.
- Status: Implemented.

## R3. Source Deblending and Artifact Suppression
- PS requirement: separate closely spaced sources without ringing/hallucination.
- Implementation:
  - Decoder supervision with paired LR-HR data.
  - L1 objective in `model/train_gaussian.py` reduces hallucination risk versus adversarial losses.
  - Multi-frame fusion improves source separation in dense regions (to be validated experimentally).
- Status: Partially implemented; quantitative validation pending.

## R4. Physics-Informed Modeling (Bonus)
- PS recommendation: embed optical physics constraints for robustness.
- Implementation:
  - Gaussian splatting layer is a physics-inspired PSF rendering stage.
  - Atmospheric degradation simulation script available in `dataset/gp.py` and `dataset/gt.py`.
- Status: Partial (physics-inspired optical model present; PINN/PDE constraints not yet added).

## Data Requirement: Multi-frame Ground-like Inputs with HR Reference
- Implementation:
  - Precomputed LR-HR burst dataset loader in `model/datasets/lrhr_burst_wrapper.py`.
  - Uses `HR/<id>.pt` and `LR/<id>_{0..3}.pt` pairing.
  - Train/val split generated via deterministic random seed.
- Status: Implemented and runtime-validated.

## Model Requirement: LR Encoding + Cross-Attention + GaussianSR Pipeline
- Implementation:
  - LR encoding: EDSR encoder in `model/models/edsr.py`.
  - Cross-attention fusion: `CrossAttentionFusion` in `model/models/gaussian.py`.
  - GaussianSR pipeline: inherited `GaussianSplatter.query_rgb()` in `model/models/gaussian.py`.
- Status: Implemented and runtime-validated.

## Training Deliverable
- Implementation:
  - Config: `model/configs/train/train_theodyssey_precomputed_multigaussian.yaml`.
  - Entry point: `model/train_gaussian.py`.
- Status: Training startup validated in conda env `gaussiansr`.

## Evaluation Deliverable
- Required metrics from PS:
  - PSNR/SSIM
  - Strehl ratio improvement
  - FWHM reduction
  - Photometric error
  - Astrometric precision
- Status:
  - Existing tooling supports reconstruction quality evaluation paths.
  - Competition-grade astronomy metrics need dedicated post-processing scripts (template provided in `deliverables/EVALUATION_PLAN.md`).

## Known Runtime Constraint
- GPU training in this environment can fail if NVIDIA driver is unavailable.
- In GPU-enabled runtime, the same config and startup path should execute unchanged.
