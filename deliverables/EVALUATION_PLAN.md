# Evaluation Plan (Aligned with ClearSky PS)

This plan defines how to compute and report required challenge metrics.

## 1. Reconstruction Quality

### 1.1 PSNR
- Compute on normalized intensity range [0, 1].
- Report mean and standard deviation across validation set.

### 1.2 SSIM
- Compute per image and average across dataset.
- For single-channel data, use grayscale SSIM configuration.

## 2. PSF Reconstruction Quality

### 2.1 Strehl Ratio
- For each selected point source:
  1. Measure reconstructed peak intensity.
  2. Estimate diffraction-limited reference peak from the optical setup or space-based proxy.
  3. Strehl = I_peak_recon / I_peak_diffraction_limited.
- Report:
  - Mean Strehl.
  - Improvement factor over degraded input.

### 2.2 FWHM
- Fit 2D Gaussian or radial profile to isolated point sources.
- Compute FWHM in pixels (or arcsec if calibration available).
- Report:
  - Mean FWHM reduction (%) versus degraded input.
  - Deviation from HR/space proxy.

## 3. Astrophysical Utility

### 3.1 Photometric Accuracy
- Aperture photometry on matched sources between reconstructed and HR target.
- Error (%) = |F_recon - F_ref| / F_ref * 100.

### 3.2 Astrometric Precision
- Source centroid extraction on reconstructed and HR target.
- Position error = Euclidean centroid offset.
- Report mean/median and uncertainty reduction over degraded input.

### 3.3 Morphological Preservation
- Compare compact-galaxy morphology descriptors:
  - Ellipticity.
  - Half-light radius.
  - Concentration/asymmetry proxies (if available).
- Report distribution shift relative to HR target.

## 4. Reporting Template
- Use `deliverables/RESULTS_TEMPLATE.csv`.
- Include:
  - Dataset split.
  - Model checkpoint name.
  - All metric means and standard deviations.

## 5. Notes for Current Repository
- The current model and data pipeline are ready for PSNR/SSIM reporting.
- Strehl/FWHM/photometric/astrometric scripts should be added as post-processing once final checkpoint is ready.
