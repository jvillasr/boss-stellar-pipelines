# Detecting spurious radial velocities in BOSS visits

Use this pipeline to decide whether a stellar radial velocity (RV) from an individual BOSS visit is suitable for a variability analysis. A real change in stellar velocity can shift the absorption lines in both arms. Weak or damaged lines, a poorly constrained fit, or an error in the wavelength calibration can also produce an apparent shift. The pipeline compares measurements within each visit and uses sky lines and other stars observed in the same field to look for calibration errors.

## What to measure for each visit

Use your preferred RV estimator on the normalised visit spectrum. Measure one stellar RV from the usable absorption lines in the blue arm (`blue`), one independently from the red arm (`red`), and one from a joint fit to lines in both arms (`full`). Fit the joint RV to the spectrum itself. The independent arm measurements are what allow a disagreement to be traced to part of the spectrum.

Choose absorption lines that are measurable in the star. A cooler star may have little or no detectable helium. For each fit, record the lines that contributed, the adopted RV and its uncertainty. Use a common velocity frame and report km/s, positive for recession. The checker expects the reduced BOSS spectra on their heliocentric vacuum wavelength grid. The integer line identifiers below refer to **air** wavelengths in Å. Use the laboratory wavelength, with the appropriate air–vacuum conversion, when measuring a shift.

The pixel checks cover the following lines.

- **Blue.** Balmer Hδ and Hγ (4102, 4340) and He I (4026, 4144, 4388, 4471, 4713).
- **Red.** Paschen absorption (9015, 9229, 9546) and He I (5876, 6678).
- **Joint fit.** The blue and red lines above, plus He II (4542, 4686, 5412) where measurable.

Other lines used by an RV estimator have no corresponding pixel check in this version. For instance, line ID 4102 refers to Hδ at 4101.7414 Å in air. [Laboratory wavelengths and pixel windows](../src/boss_stellar_pipelines/rv/stellar_profile_support_v3.py)

If the Na I D doublet is measurable, also fit its absorption velocity (`na`) at 5889.950 and 5895.924 Å in air. Changes in this velocity between visits provide a separate check on wavelength stability. Keep sodium separate from the stellar measurements. If a fit yields no velocity, omit that line-set row and keep the visit in the list of observations.

## Assemble the inputs

- **RV measurements (`--fits`).** A Parquet table with one row per star, visit and measured line set. Include the fit uncertainties and diagnostics so the pipeline can recognise a poorly constrained RV. [Fit table columns](#fit-table-columns)
- **List of observations (`--manifest`).** A Parquet table connecting each star to its spectrum filenames, fields, observing dates and signal-to-noise ratios. Include comparison stars with repeat observations on other nights in the same field. A calibration shift shared by several stars is easier to distinguish from stellar variability. [Visit table columns](#visit-table-columns)
- **Population labels (`--population`).** A Parquet table with one row per star and columns `SDSS_ID` and `population_label`. Include the comparison stars. The sodium checks use these labels. An existing classification or the output of the [membership classifier](membership.md) supplies this input.
- **Spectra.** Keep the original reduced visit FITS files and the normalised spectra used for the stellar fits. The reduced spectra provide the measured sky emission and pixel masks. The checker reads the normalised pixels from one HDF5 file per field under `--spectra-root`. [Normalised spectrum format](normalisation.md)

## Run the checks

First measure the sky emission lines in the original spectra. Here `spectra` is the directory containing the reduced FITS files and `my-sky` is a new output directory.

```bash
boss-rv-sky --input-dir spectra --output my-sky
```

The sky measurement uses `LOGLAM`, `SKY`, `AND_MASK`, `OR_MASK`, `WDISP` and `WRESL` in the `COADD` table, a true `VACUUM` header and a finite `HELIO_RV`. Check `file_load_status` and `sky_fit_status` in the Parquet files under `my-sky/parts/` for unreadable spectra or failed line fits. An existing sky measurement can be reused by passing its manifest and parts directory to the next command.

Next, set the shell variables `SDSS_ID`, `FIELD` and `MJD` to the star identifier, field number and observing date (Modified Julian Date) of your target visit. Substitute your input paths below and choose a new directory for `--output`. Repeat `--visit` for additional visits.

```bash
boss-rv-check --fits my-fits.parquet --manifest my-manifest.parquet \
    --population my-membership.parquet --spectra-root normalised \
    --sky my-sky/manifest.parquet my-sky/parts \
    --visit "$SDSS_ID" "$FIELD" "$MJD" \
    --sigma 3 --peer-coverage 0.9 --output my-rv-check
```

The two thresholds are explicit run parameters. In the comparison between nights, `--sigma 3` tests the significance of a common velocity shift. With `--peer-coverage 0.9`, at least 90% of the comparison stars must shift in the same direction by more than their individual uncertainty for that check to support a common shift. A field-wide fault can flag additional visits on the affected night.

## Decide which visits to use

Open `visit_rv_use.parquet` in the output directory. For variability measurements, select rows with `use_for_rv_variability` set to true. The adopted RV is `mean_rv`, its uncertainty is `rv_err`, and the lower and upper errors are `rv_err_minus` and `rv_err_plus`. The `rv_source` column identifies the fit used.

- **`usable` or `usable_with_warning`.** The pipeline selected a velocity. It prefers the joint fit. If that fit fails, it can select a single arm when the evidence supports that arm and rules out the other. Read `warnings` before using a flagged measurement.
- **`non_usable`.** All three stellar measurements failed the checks or were unavailable.
- **`indeterminate`.** The evidence was insufficient to select a reliable velocity. This result alone does not establish a calibration fault.

For a suspect visit, inspect `native_spectrum_quality_by_arm` for problems in the pixels covering the lines, `spectrum_fit_reasons_by_family` for spectrum and fit warnings, and `wavelength_target_reason` and the files in `wavelength/` for calibration evidence. The run totals are in `summary.json`.

## Fit table columns

Use the following names when exporting your measurements. The `minato_` prefix is part of the file format. Measurements from other fitting software can use the same columns.

- **Identify the fit.** Supply `SDSS_ID`, `epoch`, `MJD` and `family` (`blue`, `red`, `full` or `na`). The `epoch` is the FITS filename without `.fits`, including leading zeros in the field number. Its final number is the BOSS catalogue identifier, which can differ from `SDSS_ID`. Repeat the same `n_epochs`, `xp_teff`, `Teff_source` and `SN_max` from the visit table for every fit of that visit.
- **Report the velocity and errors.** Write the RV and its positive scalar uncertainty in `minato_rv` and `minato_rv_err`. Write the positive distances from the RV to its lower and upper uncertainty limits in `minato_rv_err_minus` and `minato_rv_err_plus` (all in km/s). For a symmetric one-sigma interval the two distances are equal. Store the larger distance in `minato_rv_err_large_side`, the larger divided by the smaller in `minato_rv_err_asymmetry_ratio`, and the absolute RV divided by its scalar uncertainty in `abs_rv_over_minato_rv_err`. Leave derived values null when their inputs are invalid.
- **Identify the lines and fit problems.** Store `lines_used` and `dropped_lines` as JSON arrays of integer line identifiers encoded as text. Use `coverage_flag` for wavelength coverage (for example, `PARTIAL_LINE_COVERAGE`) and `flags` for fit problems (such as `RV_AT_HARD_BOUND` when the fit reaches its velocity limit). Separate multiple flags with semicolons. Use an empty string for a completed check with no flags and null for missing information.
- **Describe the fit method.** Record the actual method in `posterior_method`. In this version, some decisions depend on that label. For instance, `HDI` denotes a highest-density interval and is required for one check that resolves blue–red disagreements. An otherwise usable joint fit with a different label can receive the warning `nonstandard_full_posterior`.
- **Report sodium diagnostics where available.** Include `na_chains_rejected`, `na_quality_flag`, `na_posterior_warning` and `na_warning_reasons`. These record rejected sampling chains, the fit quality label, a warning indicator and semicolon-separated reasons. Use null when a diagnostic is inapplicable. For sodium shift evidence the checker recognises `HDI`, `MODE-AWARE` and `MODE-STATIONARY`, including labels prefixed with `CHAIN-FILTERED+`. Other methods leave that evidence unconfirmed.

## Visit table columns

Keep one row per `SDSS_ID`. The scalar columns are `ra`, `dec`, `GAIA_ID`, `GAIA_G_MAG`, `GAIA_BP_MAG`, `GAIA_RP_MAG`, `n_epochs` (number of visits), `xp_teff` (adopted effective temperature in K), `Teff_source` and `SN_max` (maximum visit `SN_MEDIAN_ALL`). Missing temperatures and photometry can be null.

Store `MJD`, `SPEC_FILE`, `FIELD`, `PROGRAMNAME`, `snr_u`, `snr_g`, `snr_r`, `snr_i` and `snr_z` as equal-length lists within each row. The entries at a given position must all describe the same observation. The blue- and red-arm checks use the visit's signal-to-noise measurements in the g and r bands respectively.

## Additional calibration evidence

If you have survey cross-correlation velocities (XCSAO), pass their visit-level Parquet table with `--sdss`. It needs `SDSS_ID`, `FIELD`, `MJD`, `XCSAO_RV` and `XCSAO_ERV`. Include `SPEC_FILE`, `MJD_LIST`, `FIBERID_LIST`, `snr_g` and `snr_r` when available. XCSAO supplies an independent comparison across stars and fibres. The adopted stellar RV still comes from a blue, red or joint measurement.

If the original FITS files have moved since the sky measurements, give their field-organised directory with `--reduced-spectra-root`. Multiple `--sky` pairs are accepted, with later pairs taking precedence for repeated spectra. Independently reviewed visit assessments can be supplied with `--assessments`. The optional `--accept-clean-surviving-arm`, `--sky-range-breadth`, `--prefer-testable-reference` and `--reference-sky-check` switches change the criteria for accepting an arm or diagnosing calibration faults. Record any switches used when comparing runs.
