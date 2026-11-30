# Validation

The packaged pipelines were compared with the original implementations using the same BOSS observations and calibration inputs. These comparisons measure agreement between implementations. The [source version log](../SOURCE_VERSIONS.json) identifies the code and calibration files used.

## Continuum normalisation

For one reduced BOSS visit, both implementations used the same repeat observations and Python environment. The wavelength grid, fitted continuum, normalised flux and propagated inverse variance agreed exactly across all 4,648 pixels.

## Population membership

The comparison covered 30,780 stars added to a sample with visits through 18 October 2026. The classifier used the same astrometry, stellar velocities and reference catalogues as the original run. All star identifiers were retained. The population label, membership tier, recorded evidence, catalogue matches by name and classification of ambiguous cases agreed for every star. Repeating the comparison with fresh downloads of the 14 VizieR tables gave the same result.

## Spurious radial velocities

For one reviewed visit, the packaged and original pipelines used the same stellar fits, normalised spectra, population labels, field metadata and sky measurements. With `--sigma 3 --peer-coverage 0.9` and the default settings for selecting an RV, all 35 output columns agreed, including the selected velocity and the decision on its use. A single visit establishes agreement for that case. Estimating how often spurious velocities are missed or genuine measurements are rejected would require a larger sample with independently assessed RVs.

## Run the automated tests

After [installing the package](../README.md#installation), run the following command from the repository root. The tests generate their own inputs, including a pair of visits that exercises the installed commands from normalisation through RV selection.

```bash
python -m unittest discover -s tests
```

All 123 tests passed for the initial package on Linux with Python 3.11.13, using both NumPy 1.26.4 with pandas 2.3.1 and NumPy 2.4.6 with pandas 2.3.3.
