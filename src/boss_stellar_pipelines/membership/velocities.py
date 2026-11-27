from __future__ import annotations

import numpy as np

import pandas as pd

def recovered_hydrogen_rv_by_star(spall: pd.DataFrame) -> pd.DataFrame:
    """Average eligible hydrogen-line visit velocities using the parent catalogue cuts."""
    rv = pd.to_numeric(spall["rv_hydrogen_all_mean"], errors="coerce")
    snr = pd.to_numeric(spall["SN_MEDIAN_ALL"], errors="coerce")
    rv_err = pd.to_numeric(spall["rv_hydrogen_all_err"], errors="coerce")
    good = rv.notna() & snr.gt(10.0) & rv_err.lt(50.0)
    return (
        spall.loc[good]
        .assign(recovered_hydrogen_rv=rv.loc[good])
        .groupby("SDSS_ID", as_index=False)
        .agg(
            recovered_hydrogen_rv=("recovered_hydrogen_rv", "mean"),
            recovered_hydrogen_rv_n_spectra=("recovered_hydrogen_rv", "size"),
        )
        .replace([np.inf, -np.inf], np.nan)
    )
