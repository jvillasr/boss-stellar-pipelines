# Normalise BOSS spectra

Place reduced, single-epoch spectra under one directory per field. For example, `spectra/015359/spec-015359-59365-5299044850.fits`. Use the original field spelling in the directory and filename. The first binary table must contain `LOGLAM` (log10 vacuum wavelength in Å), `FLUX` and `IVAR`. Keep the BOSS `AND_MASK`, `OR_MASK`, `SKY` and `SPALL` information when available.

Run all three commands for the full HotStarsBOSS normalisation. Choose the intermediate and final paths yourself.

```bash
boss-normalise --input-dir spectra --output-dir single-fit --workers 1
boss-hdelta-plan --store single-fit --out my-hdelta-plan.parquet
boss-hdelta-apply --store single-fit --plan my-hdelta-plan.parquet --output-dir normalised
```

1. **Fit each visit.** The fit masks raw artefacts and checks continuum coverage. A failed full fit can trigger a mask retry, a raw-spike retry or a fit to validated spans. Repeat visits can help confirm a flux discontinuity. All outputs retain the original pixel sampling. Excluded pixels have zero output weight.
2. **Decide the Hδ treatment per star.** The plan combines repeat-visit evidence. A single observation, or a visit without a recoverable star identity, uses the per-visit rule. The default identity comes from the `SDSS_ID` and `MJD` in `SPALL`. Supply `--ids my-ids.csv` with `spectrum_name,sdss_id` if that information is elsewhere. Spectrum names are the FITS basenames without the extension.
3. **Apply the Hδ plan.** The final directory contains one HDF5 file per field. Each visit group contains `LOGLAM`, normalised `FLUX`, propagated `IVAR` and `CONTINUUM`. Use this directory as the RV checker's `--spectra-root` when it matches the spectra used for the stellar fits.

Check `processed_registry.parquet` after the first pass. Its statuses distinguish a full fit, a full fit with masked edges and a partial fit. Inspect `failed_registry.parquet` if present, including when the process itself completed. The plan covers the processed visits. The run configuration records the code checksums and input paths.

To continue an interrupted first pass, use its original arguments and add `--resume`. The runner checks the saved configuration and reconciles the field files with the registry. `--reference-dir` can point at a larger field-organised store of repeat visits. `--workers 1` avoids multiprocessing. Multi-worker field processing uses the POSIX fork start method.
