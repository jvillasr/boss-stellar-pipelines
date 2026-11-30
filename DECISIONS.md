# Decisions

## 27 November 2026

- The development repository is `boss-stellar-pipelines`. Its intended user has local BOSS spectra. Input paths and the membership output filename are supplied by the caller.
- Import the local HotStarsBOSS `develop` commit, including the per-star Hδ stage. Use the released parent-population proper-motion calibration for new stars. Preserve v3.2 defaults and expose its optional trials as explicit switches.
- Keep the three entry points independently usable. The membership classifier accepts star-level RVs or a visit table for the released hydrogen fallback. The RV-quality pipeline consumes population labels when assessing sodium and operates on previously measured stellar RVs.
- Track upstream versions per source file. Include only code, tests, small calibration constants and schemas.

## 30 November 2026

- Public tutorials will use observations from a public Astra release. The automated tests generate their own spectra and fit tables.
