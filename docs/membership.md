# Galactic, LMC and SMC membership

The unit of classification is a **star**. Supply one row per distinct `SDSS_ID`, even if the star has several BOSS observations. The output covers exactly those stars. Prepare the stellar metadata before calling the classifier. The membership command does not run a spectral fit.

```bash
boss-membership --stars my-stars.parquet --visits my-visit-rvs.parquet \
    --catalogues my-vizier-cache --fetch-catalogues --output my-membership.parquet
```

Choose the output filename. Use a fresh path. Omit `--fetch-catalogues` for an offline run with a complete cache. Omit `--visits` if you already have a representative RV for each star, or if velocity evidence is unavailable. Add `--slim` for the same 16 columns as the parent catalogue. The default retains the evidence for checking individual classifications.

## Star inputs

Inputs may be CSV or Parquet. Keep identifiers as text or integers to preserve their precision. Use a common identifier across stars, visits and external matches.

| Columns | Meaning |
| --- | --- |
| `SDSS_ID`, `ra`, `dec` | Required. Coordinates in ICRS degrees, RA in [0, 360), Dec in [−90, 90]. If Gaia positions are unavailable, supply the BOSS catalogue position. |
| `parallax`, `parallax_error`, optional `parallax_corrected` | Milliarcseconds. The corrected parallax takes precedence where supplied. |
| `pmra`, `pmdec`, `pmra_error`, `pmdec_error`, `pmra_pmdec_corr` | Gaia DR3 proper motion and errors in mas/yr, including the cosine-of-declination factor in PMRA. The correlation is dimensionless. If both errors exist and the correlation is missing, the October convention uses zero. |
| `astrometric_params_solved`, `visibility_periods_used`, `ruwe`, `duplicated_source` | Gaia astrometric solution and quality fields. The solved-parameter flag and proper-motion uncertainties enter the membership support. |
| `source_id`, `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag` | Gaia identifier and photometry. The parent names `GAIA_ID`, `GAIA_G_MAG`, `GAIA_BP_MAG`, `GAIA_RP_MAG` are also accepted. |
| `pmra_median`, `pmdec_median` | Optional median BOSS catalogue proper motions, used where Gaia motion is missing. |
| `systemic_rv` or `RV_mean` | Optional star-level radial velocity in km/s. Positive RV is recession. |
| `A_V_fit`, `Teff_fit`, `xp_teff`, `logL_fit` | Optional extinction, temperature and luminosity for colour–magnitude diagnostics. |

The Gaia proper-motion and quality columns also accept the parent names beginning with `gaia_dr3_`. Missing measurements can leave a star ambiguous or unclassified. For reproduction, supply the same astrometry, RV definition and external catalogue snapshot as the parent sample.

## Which RV enters the classification?

For each star the command uses finite `systemic_rv` first, then finite `RV_mean`. If both are missing, `--visits` can supply an **unweighted arithmetic mean** of eligible hydrogen-line velocities. Provide one row per distinct observation with `SDSS_ID`, `SN_MEDIAN_ALL`, `rv_hydrogen_all_mean` and `rv_hydrogen_all_err`. Include `SPEC_FILE` to check duplicate visits.

An eligible visit has finite RV and uncertainty, **S/N strictly greater than 10** and **RV uncertainty strictly below 50 km/s**. Exactly 10 and exactly 50 fail their respective cuts. Missing numbers are skipped. If no visit qualifies, the star retains a missing RV and the classifier uses its other evidence. These are the parent-release cuts. The caller selects observing dates by choosing the input visits. The package applies no calendar cut.

The full output records `systemic_rv_source` and, when visits were supplied, `recovered_hydrogen_rv_n_spectra`. The HotStarsBOSS visit quality flag and its XCSAO fallback were a separate comparison. To study a different RV selection, calculate that star-level value upstream and supply it in `systemic_rv`.

## External matches and decisions

The catalogue path holds 14 VizieR tables. The optional downloader fills missing caches. The identifiers and expected cache filenames are in the [catalogue registry](../src/boss_stellar_pipelines/membership/rules.py). Raw tables are matched to each input star on the sky within **1 arcsecond**. An alternative is to pass `--matches my-matches.parquet` for a crossmatch that has already been completed for your sample. Supply the columns below even when the search found no matches.

```text
SDSS_ID, catalogue_name, catalogue_id, catalogue_cloud, match_sep_arcsec,
match_radius_arcsec, catalogue_ra_column, catalogue_dec_column
```

Use `lmc` or `smc` for the matched cloud. A missing match means the catalogue search found no neighbour for that star. An unsearched star near a Cloud can receive a different classification if you pass an empty table.

Secure Cloud membership combines sky position (within 12° of the LMC or 8° of the SMC), compatible parallax and support from the frozen proper-motion locus, plus either RV or catalogue support. The RV windows are 150–400 km/s for the LMC and 80–250 km/s for the SMC. An RV outside those intervals supplies no positive RV support. A strong foreground parallax is above 0.25 mas with significance above 5. The rules retain ambiguous boundary cases and flag conflicting foreground and Cloud evidence.

Use `population_label` to select `lmc`, `smc` or `galactic`. Inspect `cloud_ambiguous` and `unclassified` separately. The tier can also be `conflict` for competing strong evidence. `population_evidence` gives the reason for each label. The RV-quality pipeline can consume the output independently.
