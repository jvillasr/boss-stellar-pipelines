"""Post-fit Hδ application and its on-disk invariants."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import h5py
import numpy as np
import pandas as pd

from boss_stellar_pipelines.normalisation import apply_hdelta_bridge as apply
from boss_stellar_pipelines.normalisation import boss_balmer_continuum as balmer
from boss_stellar_pipelines.normalisation import normalise_boss_spectra as normaliser


class DeferredBridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "single"
        self.source.mkdir()
        self.grid = np.log10(np.arange(3900., 4400., .5))
        self.wave = 10 ** self.grid
        self.base = 95. + .017 * (self.wave - 4100.)
        self.raw = 1.10 * self.base + np.sin(self.wave) * .3
        self.raw_iv = np.full_like(self.wave, .25)
        self.raw_iv[512] = 0.
        self.raw[:3] = np.nan
        self.base[:3] = np.nan
        self.raw_iv[:3] = 0.
        self.names = ["shape", "visit", "off", "no_support"]
        self.plan = pd.DataFrame(dict(spectrum_name=self.names, field="000001",
                                      hdelta_bridge=["shape", "visit", "off", "shape"],
                                      hdelta_flag=["ok", "", "", "untested"],
                                      r_a3993=[1.02, np.nan, np.nan, 1.02],
                                      r_a4058=[1.05, np.nan, np.nan, 1.05],
                                      r_a4159=[1.07, np.nan, np.nan, 1.07]))
        self.planfile = self.root / "plan.parquet"
        self.plan.to_parquet(self.planfile, index=False)
        self.arrays = ["LOGLAM", "FLUX", "IVAR", "CONTINUUM"]
        with h5py.File(self.source / "000001.h5", "w") as h:
            for name in self.names:
                g = h.create_group(name)
                iv = np.where(np.isfinite(self.base), self.raw_iv * self.base**2, 0.)
                if name == "no_support":
                    iv[(self.wave > 4049) & (self.wave < 4067)] = 0.
                for key, arr in zip(self.arrays, (self.grid, self.raw / self.base, iv, self.base)):
                    g.create_dataset(key, data=arr, compression="gzip")
                g.attrs.update(hdelta_bridge=json.dumps({"applied": False, "plan": "off"}),
                               processed_time=10., normalisation_notes="{}", original_file=name)
        registry = self.plan[["spectrum_name", "field"]].assign(h5_file="000001.h5", status="full",
                                                               processed_time=10., hdelta_bridge="off", hdelta_flag="")
        registry.to_parquet(self.source / "processed_registry.parquet", index=False)
        pd.DataFrame({"spectrum_name":["failed"], "error":["no usable signal"]}).to_parquet(
            self.source / "failed_registry.parquet", index=False)
        (self.source / "run_config.json").write_text(json.dumps({"hdelta_stage":"single_fit"}))

    def test_stored_bridge_and_raw_round_trip(self):
        output = self.root / "final"
        apply.apply_store(self.source, self.planfile, output)
        outside = (self.wave < 3986) | (self.wave > 4255)
        with h5py.File(self.source / "000001.h5") as source, h5py.File(output / "000001.h5") as final:
            for name in self.names:
                before, after = source[name], final[name]
                self.assertEqual(dict(before.attrs), dict(after.attrs))
                for key in self.arrays:
                    a, b = before[key][:], after[key][:]
                    self.assertEqual(a.dtype, b.dtype)
                    self.assertEqual(a[outside].tobytes(), b[outside].tobytes())
                    if name in ("off", "no_support") or key == "LOGLAM":
                        self.assertEqual(a.tobytes(), b.tobytes())
                if name in ("off", "no_support"):
                    continue
                expected = self.base.copy()
                plan = ("shape", (1.02, 1.05, 1.07)) if name == "shape" else None
                token = balmer.HDELTA_BRIDGE_PLAN.set(plan)
                try:
                    balmer._bridge_interline(self.wave, self.raw, self.raw_iv, expected,
                                             np.isfinite(self.base) & (self.raw_iv > 0))
                finally:
                    balmer.HDELTA_BRIDGE_PLAN.reset(token)
                self.assertGreater(np.nanmax(abs(expected-self.base)), 3)
                c = after["CONTINUUM"][:]
                np.testing.assert_allclose(c, expected, rtol=1e-14)
                good = np.isfinite(c)
                np.testing.assert_allclose(after["FLUX"][:][good]*c[good], self.raw[good], rtol=1e-14)
                np.testing.assert_allclose(after["IVAR"][:][good]/c[good]**2, self.raw_iv[good], rtol=1e-14)
        result = pd.read_parquet(output / "processed_registry.parquet")
        pd.testing.assert_frame_equal(result[self.plan.columns[:4]], self.plan.iloc[:, :4])
        self.assertEqual((output/"failed_registry.parquet").read_bytes(),
                         (self.source/"failed_registry.parquet").read_bytes())
        with self.assertRaises(ValueError):
            apply.apply_store(output, self.planfile, self.root / "second")
        with self.assertRaises(ValueError):
            apply.apply_store(self.source, self.planfile, output)

    def test_missing_plan_entry_cannot_publish(self):
        self.plan.iloc[:-1].to_parquet(self.planfile)
        output = self.root / "final"
        with self.assertRaisesRegex(ValueError, "exactly"):
            apply.apply_store(self.source, self.planfile, output)
        self.assertFalse(output.exists())

    def test_single_visit_default_measures_without_drawing(self):
        processor = normaliser.SDSSSpectraProcessor(self.root, self.root / "probe")
        c = self.base.copy()
        record = {}
        def measure(path, *, recovery, bridge):
            balmer._bridge_interline(self.wave, self.raw, self.raw_iv, c, self.raw_iv > 0, bridge)
        processor._fit_spectrum = Mock(side_effect=measure)
        processor.process_spectrum(Path("target.fits"), bridge=record)
        self.assertEqual(processor._fit_spectrum.call_count, 1)
        self.assertEqual(record["plan"], "off")
        self.assertTrue(record["geometry"])
        self.assertFalse(record["applied"])
        self.assertEqual(c.tobytes(), self.base.tobytes())
        self.assertIsNone(balmer.HDELTA_BRIDGE_PLAN.get())
