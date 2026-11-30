# Changelog

## 30 November 2026

- Released the package under the MIT licence.
- Added guides for running each pipeline on local observations and interpreting the results. [Scientific validation](docs/validation.md) summarises comparisons with the original implementations.
- Updated the spurious-RV command help to describe the required measurements from any fitting software. The artificial two-visit workflow is now part of the automated tests.

## 27 November 2026

- Packaged the full-spectrum continuum normalisation, including the treatment of Hδ across repeat visits.
- Added Galactic, LMC and SMC membership classification with Gaia astrometry, catalogue matches and a fallback to visit-level hydrogen-line velocities.
- Added the v3.2 spurious-RV pipeline, including sky-line measurements and wavelength calibration checks.
