# BOSS stellar pipelines

Three tools for colleagues analysing their own reduced SDSS-V BOSS stellar spectra. This is a development snapshot. The source versions and scientific comparisons are recorded in [SOURCE_VERSIONS.json](SOURCE_VERSIONS.json) and [NOTES.md](NOTES.md).

| What you want to do | What you need | What you get |
| --- | --- | --- |
| [Normalise spectra](docs/normalisation.md) | Single-visit BOSS FITS files | Continuum, normalised flux and inverse variance on the native pixels |
| [Assign population membership](docs/membership.md) | One row per star with coordinates, available Gaia astrometry, RV evidence and catalogue matches | Galactic, LMC, SMC, ambiguous or unclassified label with an evidence tier |
| [Check for spurious radial velocities](docs/radial-velocities.md) | Visit spectra, previously fitted stellar velocities and their diagnostics, a visit manifest and population labels | A decision per visit, the selected RV and the reasons behind it |

The tools can be used separately. Membership can run before the RV checks. A colleague starting with FITS alone can immediately run normalisation and measure sky-line offsets. Stellar RV fitting and acquisition of Gaia astrometry are upstream steps.

## Install and try it

Use Python 3.11 on Linux for the tested setup. From the repository directory run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
bash examples/run_example.sh my-boss-example
python -m unittest discover -s tests
```

Use a fresh directory name for the example. It generates two artificial observations of one star and all auxiliary tables locally. The first visit has a usable full-spectrum RV. The second has a missing full-spectrum fit and returns `indeterminate`. The example includes an intentionally empty external-match table for the simulated foreground star.

To download reference catalogues directly from VizieR, install the additional dependency with `python -m pip install '.[catalogues]'`. A local cache supports offline membership runs. Each command has a `--help` option.

## Provenance

The normaliser is drawn from HotStarsBOSS `develop`. The membership rules use the fixed May 2026 parent calibration. The spurious-RV tool uses the combined v3.2 development classifier. This repository contains adapted copies, synthetic examples and calibration constants. For the exact commit, source timestamps and file checksums, see the [version log](SOURCE_VERSIONS.json). For future imports, see the [maintenance instructions](AGENTS.md).
