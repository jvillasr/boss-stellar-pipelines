# BOSS stellar pipelines

`boss-stellar-pipelines` normalises SDSS-V BOSS stellar spectra, assesses Galactic and Magellanic Cloud membership and detects spurious radial velocities in individual visits.

## Continuum normalisation

The pipeline fits a smooth continuum across each BOSS spectrum, masking flux spikes and artefacts from sky subtraction. Around individual broad Balmer lines, it uses neighbouring wavelength bands to keep the continuum fit from following the absorption wings. It returns the fitted continuum, normalised flux and propagated inverse variance on the original wavelength grid. [Normalisation guide](docs/normalisation.md)

## Population membership

The classifier distinguishes Milky Way stars from members of the Large and Small Magellanic Clouds. It combines sky position with the available Gaia astrometry, stellar radial velocity and matches to published catalogues of Magellanic Cloud stars. Each star has a population label and a record of the evidence, including cases where the membership is ambiguous. [Membership guide](docs/membership.md)

## Detecting spurious radial velocities

A spurious radial velocity (RV) can mimic stellar variability between visits. The pipeline checks for poor signal or damaged pixels in the stellar absorption lines, examines the fit uncertainties and compares RVs measured from the blue arm, the red arm and both arms together. It tests for wavelength calibration errors using sky emission lines and, where measurable, shifts in Na I D absorption between visits. For each visit it records which RV, if any, is suitable for a variability analysis and why. [Radial-velocity guide](docs/radial-velocities.md)

## Installation

The package installs from the repository root with `python -m pip install .`. It has been tested with Python 3.11 on Linux.

## Tutorials

Tutorials will be added soon.

## Code provenance

The original version of each pipeline is recorded in the [source version log](SOURCE_VERSIONS.json). Comparisons with the original pipelines are documented in the [scientific validation](docs/validation.md).
