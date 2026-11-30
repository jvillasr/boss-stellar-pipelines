import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from astropy.io import fits
import h5py
import numpy as np
import pandas as pd

from boss_stellar_pipelines.membership.cli import MATCH_COLUMNS, prepare_stars
from boss_stellar_pipelines.rv.stellar_profile_support_v3 import (
    FAMILY_LINE_IDS, NA_D_AIR_ANGSTROM, STELLAR_LINES, shifted_air_wavelength, vacuum_to_air,
)


STAR = "12345"
FIELD = "000001"
DATES = [60000, 60001]


def make_test_inputs(root):
    """Create two visits with known inputs for the installed-command regression test."""
    root.mkdir()
    raw = root / "spectra" / FIELD
    raw.mkdir(parents=True)
    wave = np.power(10., np.arange(np.log10(3590.), np.log10(10400.), 0.0001))
    rng = np.random.default_rng(101)
    names, rows = [], []
    wave_air = vacuum_to_air(wave)
    stellar = np.ones_like(wave)
    for line in STELLAR_LINES.values():
        centre = shifted_air_wavelength(line.centre_air_angstrom, 20.)
        width = 8. if line.profile_kind == "lorentzian" else 2.
        stellar -= 0.16 * np.exp(-0.5 * ((wave_air - centre) / width)**2)
    for line in NA_D_AIR_ANGSTROM:
        centre = shifted_air_wavelength(line, 8.)
        stellar -= 0.10 * np.exp(-0.5 * ((wave_air - centre) / 1.5)**2)
    family_lines = {family: [int(key) for key in keys] for family, keys in FAMILY_LINE_IDS.items()}
    family_lines["na"] = [5890, 5896]
    test_rvs = {"blue": 18., "red": 23., "full": 20., "na": 8.}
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
        for family, lines in family_lines.items():
            if date == DATES[1] and family == "full":
                continue
            rv = test_rvs[family]
            is_na = family == "na"
            rows.append(dict(SDSS_ID=STAR, epoch=name, MJD=date, n_epochs=2, xp_teff=np.nan,
                             Teff_source="example", SN_max=50., family=family, minato_rv=rv, minato_rv_err=3.,
                             minato_rv_err_minus=3., minato_rv_err_plus=3., minato_rv_err_large_side=3.,
                             minato_rv_err_asymmetry_ratio=1., abs_rv_over_minato_rv_err=abs(rv) / 3,
                             posterior_method="HDI", coverage_flag="", dropped_lines="[]",
                             lines_used=json.dumps(lines), na_chains_rejected=0 if is_na else None,
                             na_quality_flag="CLEAN" if is_na else "", na_posterior_warning=False if is_na else None, na_warning_reasons="", flags=""))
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


class PortableInputsTests(unittest.TestCase):
    def test_velocity_precedence_and_strict_boundaries(self):
        ids = ["300", "222", "333"]
        stars = pd.DataFrame(dict(SDSS_ID=ids, ra=30., dec=-20., systemic_rv=[10., np.nan, np.nan],
                                  RV_mean=[12., 13., np.nan]))
        visits = pd.DataFrame(dict(SDSS_ID=["333"] * 5, SN_MEDIAN_ALL=[10., 11., 30., 50., 20.],
                                   rv_hydrogen_all_mean=[800., 50., 30., 900., 200.],
                                   rv_hydrogen_all_err=[1., 2., 49., 50., np.inf]))
        got = prepare_stars(stars, visits)
        self.assertEqual(got.systemic_rv.tolist(), [10., 13., 40.])
        self.assertEqual(got.recovered_hydrogen_rv_n_spectra.tolist(), [0, 0, 2])

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct star"):
            prepare_stars(pd.DataFrame({"SDSS_ID": [1, 1]}))

    def test_run_installed_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "visits"
            make_test_inputs(root)
            commands = [
                ["boss-normalise", "--input-dir", "spectra", "--output-dir", "single", "--workers", "1"],
                ["boss-hdelta-plan", "--store", "single", "--out", "plan.parquet"],
                ["boss-hdelta-apply", "--store", "single", "--plan", "plan.parquet",
                 "--output-dir", "normalised"],
                ["boss-membership", "--stars", "stars.csv", "--visits", "visits.csv",
                 "--matches", "matches.csv", "--output", "membership.parquet"],
                ["boss-rv-sky", "--input-dir", "spectra", "--output", "sky"],
                ["boss-rv-check", "--fits", "fits.parquet", "--manifest", "manifest.parquet",
                 "--population", "membership.parquet", "--spectra-root", "normalised",
                 "--sky", "sky/manifest.parquet", "sky/parts", "--visit", "12345", "1", "60000",
                 "--visit", "12345", "1", "60001", "--sigma", "3", "--peer-coverage", "0.9",
                 "--output", "rv"],
            ]
            for command, *arguments in commands:
                executable = Path(sys.executable).parent / command
                result = subprocess.run([executable, *arguments], cwd=root, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(result.returncode, 0, result.stdout)
            visits = pd.read_parquet(root / "normalised/processed_registry.parquet")
            self.assertEqual(len(visits), 2)
            plan = pd.read_parquet(root / "plan.parquet")
            self.assertEqual(plan.sdss_id.astype(str).unique().tolist(), ["12345"])
            self.assertEqual(plan.visits.tolist(), [2, 2])
            with h5py.File(root / "normalised/000001.h5") as handle:
                for key in visits.spectrum_name:
                    flux, ivar = handle[key]["FLUX"][:], handle[key]["IVAR"][:]
                    self.assertGreater(np.sum(np.isfinite(flux) & (ivar > 0)), 1000)
                    self.assertAlmostEqual(np.median(flux[ivar > 0]), 1., delta=.1)
            member = pd.read_parquet(root / "membership.parquet").iloc[0]
            self.assertEqual((member.population_label, member.membership_tier), ("galactic", "secure"))
            self.assertEqual((member.systemic_rv, member.recovered_hydrogen_rv_n_spectra), (20., 1))
            sky = pd.read_parquet(root / "sky/parts/sky_rv_shard_0000.parquet")
            self.assertTrue(sky.file_load_status.eq("ok").all())
            self.assertEqual(sky.spectrum_name.nunique(), 2)
            self.assertTrue(sky.loc[sky.line_id.eq("oi5577"), "wavelength_residual_kms"].notna().all())
            result = pd.read_parquet(root / "rv/visit_rv_use.parquet").set_index("mjd")
            quality = json.loads(result.loc[60000, "native_spectrum_quality_by_arm"])
            for arm in ("blue", "red"):
                self.assertEqual(quality[arm]["state"], "no_failure_detected", quality[arm])
                self.assertGreater(quality[arm]["measurable_snr_lines"], 0)
            self.assertEqual(result.loc[60000, "mean_rv"], 20.)
            self.assertEqual(result.loc[60000, "rv_source"], "full")
            self.assertTrue(result.loc[60000, "use_for_rv_variability"])
            self.assertEqual(result.loc[60001, "status"], "indeterminate")
            self.assertFalse(result.loc[60001, "use_for_rv_variability"])
