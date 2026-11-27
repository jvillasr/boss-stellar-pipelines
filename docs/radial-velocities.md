# Spurious radial-velocity checks

This is the v3.2 development classifier for **individual visits**. It takes the stellar RVs you already fitted and checks whether a velocity from the full spectrum or one arm is usable. To start from reduced FITS, first generate the matching normalised spectra, obtain RAVEL/MINATO-compatible visit-family measurements from your stellar fitter, and generate sky-line measurements with the command below. Measured sky-line offsets diagnose wavelength calibration. They are distinct from stellar radial velocities.

```bash
boss-rv-sky --input-dir spectra --output my-sky
boss-rv-check --fits my-fits.parquet --manifest my-manifest.parquet \
    --population my-membership.parquet --spectra-root normalised \
    --sky my-sky/manifest.parquet my-sky/parts \
    --sdss my-spall-visits.parquet --visit 12345 1 60000 \
    --sigma 3 --peer-coverage 0.9 --output my-rv-check
```

Replace sample IDs and paths with yours. Repeat `--visit SDSS_ID FIELD MJD` for each target visit. Field comparisons use available repeat stars and other nights in those fields. Include comparison stars and their population rows where available. A field-level fault can produce rows for other affected visits. A single star has limited evidence for assessing field-wide wavelength errors.

## Required inputs

- **Visit-family fits, Parquet.** One row per `SDSS_ID,epoch,family`. Use the spectrum basename without `.fits` as `epoch`. The family names are `full`, `blue`, `red`, `na`. A missing family may be absent. Keep the expected visit in the manifest when the full fit is missing. RVs and their errors are in km/s. Preserve the fitter's actual diagnostics and uncertainties.
- **Visit manifest, Parquet.** One row per star. Scalar columns are `SDSS_ID,ra,dec,GAIA_ID,GAIA_G_MAG,GAIA_BP_MAG,GAIA_RP_MAG,n_epochs,xp_teff,Teff_source,SN_max`. Within each row, `MJD,SPEC_FILE,FIELD,PROGRAMNAME,snr_u,snr_g,snr_r,snr_i,snr_z` are equal-length lists in the same visit order. Missing temperature and photometry can be null. Quality checks need the visit S/N measurements.
- **Population table, Parquet.** One unique `SDSS_ID,population_label` pair per covered star. The sodium diagnostics use this label. You can provide a membership output with additional columns.
- **Normalised spectra and original reduced FITS.** Supply the normalised HDF5 files corresponding to the fits, one file per field. `boss-rv-sky` records paths to the reduced FITS files. If they move, supply `--reduced-spectra-root` with the field-organised root.
- **Sky archive.** `boss-rv-sky` reads the reduced `spec-FIELD-MJD-CATALOGID.fits` files. Expected primary headers include `VACUUM=true` and finite `HELIO_RV`. The `COADD` table needs `LOGLAM,SKY,AND_MASK,OR_MASK,WDISP,WRESL`. Each output row records `file_load_status` and `sky_fit_status`. Inspect them for missing inputs and failed line fits. Existing compatible sky archives can also be passed with `--sky`. Later archives take precedence for repeated spectra.

The fit table has the following columns in addition to the identifiers. The [example generator](../examples/make_inputs.py) shows complete input rows and how to align the lists in the manifest.

```text
MJD, n_epochs, xp_teff, Teff_source, SN_max,
minato_rv, minato_rv_err, minato_rv_err_minus, minato_rv_err_plus,
minato_rv_err_large_side, minato_rv_err_asymmetry_ratio, abs_rv_over_minato_rv_err,
posterior_method, coverage_flag, dropped_lines, lines_used, flags,
na_chains_rejected, na_quality_flag, na_posterior_warning, na_warning_reasons
```

Store `lines_used` as a JSON array encoded as text containing numeric line identifiers. Preserve the upstream posterior, coverage and quality labels. The example uses invented fit data only to exercise the file formats.

## Optional evidence and interpretation

`--sdss` accepts a visit-level Parquet with `SDSS_ID,FIELD,MJD,XCSAO_RV,XCSAO_ERV`. Include `SPEC_FILE,MJD_LIST,FIBERID_LIST,snr_g,snr_r` when available. This supplies independent field and fibre evidence. XCSAO does not replace a rejected stellar RV in the v3.2 output. `--assessments` accepts independent per-visit spectrum or fit reviews. The example uses neither of these optional inputs.

The example uses a significance multiplier of 3 and peer coverage of 0.9. These are explicit run parameters. The default retains the upstream routing rules. The opt-in trials `--accept-clean-surviving-arm`, `--sky-range-breadth`, `--prefer-testable-reference` and `--reference-sky-check` can change the decisions. Record all options when comparing runs.

Open `visit_rv_use.parquet` in the chosen output directory. Use `status`, `use_for_rv_variability`, `rv_source`, the selected velocity (`mean_rv`) and its errors (`rv_err`, `rv_err_minus`, `rv_err_plus`), and the reasons recorded by family. A usable full fit is preferred. If the full fit fails, a single supported arm can supply the RV when the routing checks establish which arm is usable. An unresolved choice is `indeterminate`. If all families fail, the visit is `non_usable`. An RV change between epochs alone is insufficient to label a measurement spurious. The `wavelength/` directory and `summary.json` preserve the supporting checks.
