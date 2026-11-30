# Changelog

## 2026-11-30

- Licensed the pipelines under the MIT licence and included the licence in the Python distribution.
- Removed the standalone artificial example and retained its six-command workflow in the automated tests. Updated the RV command help to describe the measurements required from any fitting software.

## 2026-11-27 · Initial development snapshot

- Copied full-spectrum normalisation from HotStarsBOSS `develop` at `cc2172074873dd4ca29e0d5dde6eaea926b81499`, including the per-star Hδ plan and application.
- Packaged the parent membership rules, frozen Cloud proper-motion calibration, external catalogue matching and visit-level hydrogen RV fallback.
- Packaged the v3.2 spurious-RV checks, the upstream sky-line measurement code and reference line list. The runner accepts explicit files and checks coverage against the supplied sample.
- Added installation and input guides, synthetic visits, upstream and portable-command tests, and a source version log.
- Documented the per-visit stellar and sodium measurements for users of any RV estimator, the required table fields and the method labels recognised by v3.2. Corrected the synthetic line identifiers and added a check that both arms have measurable fitted lines.
- Removed the artificial example from the user guides and kept its two-visit workflow as an automated test. Tutorials using public Astra data are planned.
- Moved the optional VizieR setup from the README into the membership guide and explained how to use local catalogues or existing matches.
- Rewrote the README to describe the scientific purpose, methods and outputs of the three pipelines.
- Clarified how the normalisation treats Balmer wings and spectral artefacts, and how the RV pipeline detects spurious measurements.
- Rewrote the three user guides around the measurements, commands and outputs for each scientific task.
