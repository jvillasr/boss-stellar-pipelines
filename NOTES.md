# Validation notes

## Initial snapshot · 27 November 2026

The package was built as a wheel and installed in isolated Python 3.11.13 environments on Linux. The default resolver selected NumPy 2.4.6, pandas 2.3.3 and PyArrow 21.0.0. A second environment used NumPy 1.26.4 and pandas 2.3.1. The installed commands were invoked with user-supplied paths. All 123 tests passed in both environments, including the copied upstream suites and a complete synthetic run.

### Normalisation

The regression comparison used the same reduced BOSS visit, field layout, available repeat spectra and Python environment for both implementations. Run the upstream `code/normalise_boss_spectra.py` at the pinned develop commit and `boss-normalise` with the same `--input-dir`, separate output directories and `--workers 1`. Compare the HDF5 visit group with `numpy.array_equal(..., equal_nan=True)`. The wavelength grid, normalised flux, inverse variance and fitted continuum matched for all 4,648 native pixels. The synthetic two-visit test also exercises the star-level Hδ plan and its application. The copy converts incoming FITS arrays to native byte order, which also allows double-precision FITS inputs to reach the SciPy routines.

### Membership

The reference was the 30,780 newly added stars in the parent run covering observations through 18 October 2026. The comparison used only input evidence from the full new-star table. It supplied the released systemic RV, coordinates, proper motions, uncertainties, photometry and available diagnostics. No prior labels or match decisions were used as inputs. Run `boss-membership` against the archived reference caches, then compare outputs after joining on the unique `SDSS_ID`.

All input IDs were retained. There were zero differences in population label, membership tier, evidence string, external catalogue names or ambiguous diagnostic bucket. The result also held when the 14 VizieR catalogues were downloaded into a fresh cache. The input reference parquet SHA-256 was `1648a4f42cac45e646a5e8f5e9c25179c905be34fc73b6bde2350eecec67d349`. The fitted Cloud loci and match radius are in the package. The version log includes the original catalogue IDs, row counts and archived Parquet hashes. Different Parquet writers can encode equivalent tables differently.

The visit-level fallback was tested independently at both strict cut boundaries, with non-finite measurements and with pre-existing star-level RVs. The synthetic run checks the resulting count and mean.

### Spurious RVs

The observational regression used the single reviewed visit in `classifier_v32_fitted_line_snr_20261119_v1`. Use its requested visit, original family fits, population table, visit manifest, SDSS field metadata, normalised store and both sky archives. The run used `--sigma 3 --peer-coverage 0.9` with the default recovery switches. Compare `visit_rv_use.parquet` after matching on the visit key. All 35 columns agreed, including the per-arm fitted-line S/N, rejected families, selected RV and use decision. The reference parquet SHA-256 was `54942c80623e89f86665ac2dc1ad11ba49ce6c0a7b306d3f0cc414ad6211cbf2`. This comparison covered one reviewed real visit. The test suite exercises additional routing and field-calibration cases.

The automated two-visit test checks the fit, sky and spectrum joins. It recovers the supplied full RV on one visit and returns `indeterminate` when the other visit lacks a full fit. A separate run using a fit table containing only the partial visit also returned `indeterminate`.

### Reproduce the public tests

Follow the [installation instructions](README.md#installation), then run `python -m unittest discover -s tests` from the checkout. The tests construct their inputs locally. For a release check, build a wheel, install that wheel in a fresh environment and run the same tests from the checkout. Maintainers can check all recorded source hashes with the command in [AGENTS.md](AGENTS.md).
