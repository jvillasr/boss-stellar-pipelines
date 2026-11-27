"""Create two artificial BOSS visits and matching example inputs in a new directory."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from boss_stellar_pipelines.membership.cli import MATCH_COLUMNS

STAR = "12345"
FIELD = "000001"
DATES = [60000, 60001]


def make_inputs(root):
    root.mkdir()
    raw = root / "spectra" / FIELD
    raw.mkdir(parents=True)
    wave = np.power(10., np.arange(np.log10(3590.), np.log10(10400.), 0.0001))
    rng = np.random.default_rng(101)
    names, rows = [], []
    stellar = np.ones_like(wave)
    for line in (4102, 4340, 4861, 6563):
        stellar -= 0.20 * np.exp(-0.5 * ((wave - line) / 8)**2)
    sky = np.ones_like(wave)
    for line in (5578.89, 6302.05, 6365.54):
        sky += 20 * np.exp(-0.5 * ((wave - line) / 2)**2)
    for date in DATES:
        name = f"spec-{FIELD}-{date}-9876"
        names.append(name + ".fits")
        cols = dict(LOGLAM=np.log10(wave), FLUX=100 * stellar + rng.normal(0, 1, len(wave)),
                    IVAR=np.ones_like(wave), SKY=sky + rng.normal(0, .2, len(wave)),
                    AND_MASK=np.zeros(len(wave), dtype=int), OR_MASK=np.zeros(len(wave), dtype=int),
                    WDISP=np.ones_like(wave), WRESL=np.full_like(wave, 2000.))
        coadd = fits.BinTableHDU.from_columns([
            fits.Column(name=key, array=val, format="J" if key.endswith("MASK") else "D")
            for key, val in cols.items()], name="COADD")
        spall = fits.BinTableHDU.from_columns([fits.Column(name=key, array=[value], format="K")
                                               for key, value in (("SDSS_ID", int(STAR)), ("MJD", date),
                                                                  ("CATALOGID", 9876))], name="SPALL")
        primary = fits.PrimaryHDU()
        primary.header.update(VACUUM=True, HELIO_RV=0., NEXP=1)
        fits.HDUList([primary, coadd, spall]).writeto(raw / names[-1])
        for family, lines in {"blue": [4101, 4340, 4861], "red": [6562], "full": [4101, 4340, 4861, 6562],
                              "na": [5889, 5895]}.items():
            if date == DATES[1] and family == "full":
                continue
            rows.append(dict(SDSS_ID=STAR, epoch=name, MJD=date, n_epochs=2, xp_teff=np.nan,
                             Teff_source="example", SN_max=50., family=family, minato_rv=20., minato_rv_err=3.,
                             minato_rv_err_minus=3., minato_rv_err_plus=3., minato_rv_err_large_side=3.,
                             minato_rv_err_asymmetry_ratio=1., abs_rv_over_minato_rv_err=20 / 3,
                             posterior_method="HDI", coverage_flag="OK", dropped_lines="[]",
                             lines_used=json.dumps(lines), na_chains_rejected=False, na_quality_flag=False,
                             na_posterior_warning=False, na_warning_reasons="", flags=""))
    pd.DataFrame(rows).to_parquet(root / "fits.parquet", index=False)
    meta = dict(SDSS_ID=STAR, ra=180., dec=0., GAIA_ID="123456789123456789", GAIA_G_MAG=14.,
                GAIA_BP_MAG=14.1, GAIA_RP_MAG=13.9)
    pd.DataFrame([dict(meta, parallax=2., parallax_error=.05)]).to_csv(root / "stars.csv", index=False)
    pd.DataFrame(columns=MATCH_COLUMNS).to_csv(root / "matches.csv", index=False)
    visits = pd.DataFrame([dict(SDSS_ID=STAR, SPEC_FILE=name, SN_MEDIAN_ALL=snr,
                                rv_hydrogen_all_mean=rv, rv_hydrogen_all_err=3.)
                           for name, snr, rv in zip(names, [50., 10.], [20., 120.])])
    visits.to_csv(root / "visits.csv", index=False)
    parent = dict(meta, MJD=DATES, SPEC_FILE=names, FIELD=[FIELD] * 2, PROGRAMNAME=["example"] * 2,
                  n_epochs=2, xp_teff=np.nan, Teff_source="example", SN_max=50.)
    parent.update({f"snr_{band}": [50., 50.] for band in "ugriz"})
    pd.DataFrame([parent]).to_parquet(root / "manifest.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make_inputs(parser.parse_args().directory)
