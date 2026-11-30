# Galactic and Magellanic Cloud membership

Use `boss-membership` to classify each star in a BOSS sample as Galactic, a member of the Large Magellanic Cloud (LMC) or a member of the Small Magellanic Cloud (SMC). The classifier combines sky position, Gaia astrometry, stellar radial velocity (RV) and positional matches to published Cloud catalogues. It runs independently of the spurious-RV checks. Missing RVs leave the astrometric and catalogue evidence available for classification.

## Prepare one row per star

Supply a CSV or Parquet table with a unique `SDSS_ID` and finite ICRS coordinates `ra` and `dec` in degrees. Use Gaia coordinates if available, or the BOSS catalogue position. Store identifiers as integers or text to preserve their full precision. Add the following measurements where available.

- **Parallax.** Supply `parallax` and `parallax_error` in mas. A finite `parallax_corrected` takes precedence over `parallax`.
- **Proper motion.** Supply `pmra`, `pmdec` and their uncertainties `pmra_error`, `pmdec_error` in mas/yr. Gaia `pmra` includes the cosine of declination. Supply `pmra_pmdec_corr` if known. When both errors are present and their correlation is missing, the classifier assumes zero correlation. It can use `pmra_median` and `pmdec_median` from BOSS when Gaia proper motion is missing.
- **Gaia metadata.** The classifier accepts `source_id`, the magnitudes `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag`, and the astrometric fields `astrometric_params_solved`, `visibility_periods_used`, `ruwe` and `duplicated_source`. It also accepts the corresponding `GAIA_ID`, `GAIA_G_MAG`, `GAIA_BP_MAG`, `GAIA_RP_MAG` names and the `gaia_dr3_` prefix for proper-motion and quality fields. The optional `A_V_fit`, `Teff_fit`, `xp_teff` and `logL_fit` columns support colour–magnitude diagnostics.

### Choose a representative RV

Give the velocity in km/s, positive for recession. For each star the classifier first uses a finite `systemic_rv`, then a finite `RV_mean`. If both are missing, you can pass a visit table with `--visits`. Include one row per observation with `SDSS_ID`, the visit signal-to-noise ratio (`SN_MEDIAN_ALL`), the hydrogen-line velocity (`rv_hydrogen_all_mean`) and its uncertainty (`rv_hydrogen_all_err`, km/s). Including `SPEC_FILE` lets the command detect duplicate observations.

The fallback is the unweighted mean of visits with a finite velocity, **S/N > 10** and a finite **RV uncertainty < 50 km/s**. Values exactly at either limit are excluded. If no visit qualifies, the classifier uses the remaining membership evidence. Select any observing-date range in your input table. To use a different RV selection, including velocities from cross-correlation (XCSAO), supply your adopted value in `systemic_rv`.

## Match the stars to published catalogues

VizieR is an online collection of published astronomical catalogues. The classifier searches 14 reference tables for LMC or SMC entries within **1 arcsecond** of each star. You need access to VizieR only to obtain missing tables. [Reference catalogues and local filenames](../src/boss_stellar_pipelines/membership/rules.py)

For a first download, install the optional catalogue reader from the repository root, then run the classifier. The paths below stand for your star table, the directory where you want to keep the catalogues and a new output file in an existing directory.

```bash
python -m pip install '.[catalogues]'
boss-membership --stars my-stars.parquet \
    --catalogues my-vizier-cache --fetch-catalogues --output my-membership.parquet
```

Add `--visits my-visit-rvs.parquet` if you want the hydrogen-line fallback. For an offline run with all 14 tables already on disk, use the basic installation, point `--catalogues` to their directory and omit `--fetch-catalogues`.

If you already crossmatched your sample, replace both catalogue options with `--matches my-matches.parquet`. Supply a row for each match and retain the columns below even if the completed search returned no matches. The classifier interprets an absent star as having no catalogue counterpart, so include every star in the search.

```text
SDSS_ID, catalogue_name, catalogue_id, catalogue_cloud, match_sep_arcsec,
match_radius_arcsec, catalogue_ra_column, catalogue_dec_column
```

Use `lmc` or `smc` for `catalogue_cloud`, a search radius of 1 arcsecond and the measured angular separation in arcseconds. The last two columns name the coordinate columns used in the reference table.

## Interpret the classification

Select your sample using `population_label` (`galactic`, `lmc` or `smc`). Read `membership_tier` and `population_evidence` alongside it. A secure Cloud assignment requires a position within 12° of the LMC centre or 8° of the SMC centre, compatible parallax and proper motion, and either catalogue or RV support. The supporting RV intervals are 150–400 km/s for the LMC and 80–250 km/s for the SMC. A parallax above 0.25 mas at greater than 5σ provides strong evidence for a Galactic foreground star.

Keep `cloud_ambiguous` and `unclassified` distinct when counting members. The former indicates unresolved Cloud membership, including cases where Cloud and foreground evidence conflict. The latter indicates insufficient evidence for an assignment. The full output records the adopted RV in `systemic_rv`, its source in `systemic_rv_source` and, if visits were supplied, the number passing the cuts in `recovered_hydrogen_rv_n_spectra`. Use `--slim` for a compact 16-column classification table.
