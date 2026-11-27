import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd

from boss_stellar_pipelines.membership.cli import prepare_stars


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
            root = Path(directory) / "example"
            script = Path(__file__).resolve().parents[1] / "examples" / "run_example.sh"
            env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
            result = subprocess.run(["bash", str(script), str(root)], text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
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
            self.assertEqual(result.loc[60000, "rv_source"], "full")
            self.assertTrue(result.loc[60000, "use_for_rv_variability"])
            self.assertEqual(result.loc[60001, "status"], "indeterminate")
            self.assertFalse(result.loc[60001, "use_for_rv_variability"])
