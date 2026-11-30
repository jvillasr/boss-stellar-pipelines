# Continuum normalisation of BOSS visit spectra

Use this pipeline to put the continuum of each reduced BOSS spectrum at unity while preserving the stellar line profiles. It fits a smooth continuum across the spectrum and uses neighbouring wavelength bands to estimate its level across broad Balmer absorption. Flux spikes and sky-subtraction artefacts can bias the fit. The pipeline masks suspect pixels and uses repeat observations, when available, to check abrupt changes in flux.

## Prepare the spectra

Keep one FITS file per visit, grouped by BOSS field as `spectra/FIELD/spec-FIELD-MJD-CATALOGID.fits`. Preserve the field number as it appears in the filename, including leading zeros. The first FITS table must contain `LOGLAM` (log₁₀ of vacuum wavelength in Å), `FLUX` and `IVAR` (inverse variance). Keep the original `AND_MASK`, `OR_MASK` and `SKY` columns for artefact detection, and the `SPALL` extension so that visits can be associated with the same star.

## Fit the continuum

Run the following commands in order. Replace `spectra` with the directory containing your fields. Choose fresh paths for the intermediate fits, the Hδ plan and the final spectra.

```bash
boss-normalise --input-dir spectra --output-dir single-fit --workers 1
boss-hdelta-plan --store single-fit --out my-hdelta-plan.parquet
boss-hdelta-apply --store single-fit --plan my-hdelta-plan.parquet --output-dir normalised
```

The first command fits each visit independently. If a single fit across the spectrum fails, the pipeline can retain wavelength intervals with a reliable continuum. For a suspected flux discontinuity, it looks for other visits of the star in the input directory. Use `--reference-dir` on this command if you have additional reduced visits organised by field elsewhere. To resume an interrupted first pass, repeat the original command with `--resume`.

The second command checks whether the local continuum near Hδ needs adjustment. Combining repeat visits helps keep the normalisation of the line consistent between observations. A star with a single visit uses that visit alone. If the star identifiers are missing from `SPALL`, the command accepts `--ids` with a CSV or Parquet table containing `spectrum_name` (the FITS filename without its extension) and `sdss_id`. Unidentified spectra use the single-visit rule. The third command applies these decisions and writes the final spectra to `normalised/`.

## Check coverage before measuring lines

The final directory holds one HDF5 file per field, with a group for each processed spectrum. Each group contains the fitted `CONTINUUM`, normalised `FLUX`, propagated `IVAR` and the original `LOGLAM` grid. For line measurements, use pixels with finite flux and positive inverse variance. Pixels below 3600 Å and regions without a usable continuum have zero weight.

In `processed_registry.parquet`, the `status` column distinguishes a full fit (`full`), a full fit with unusable edge pixels masked (`full_edge_masked`), and a fit to separate wavelength intervals (`partial`). For a partial fit, check that the lines you intend to measure have positive weight. If an expected visit is missing, look for its filename and error in `failed_registry.parquet`. When checking radial velocities measured from these spectra, use the final field files. [Guide to detecting spurious RVs](radial-velocities.md)
