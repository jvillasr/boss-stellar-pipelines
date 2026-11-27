"""Checks for the WS0 follow-up changes of 2026-11-21.

Noise-aware Hδ bridge trigger, the vectorised repeat-step search, the repeat
index filled from a file list, worker processes and crash recovery.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from astropy.io import fits

from boss_stellar_pipelines.normalisation import boss_balmer_continuum as bbc
from boss_stellar_pipelines.normalisation import boss_continuum_recovery as bcr
from boss_stellar_pipelines.normalisation import normalise_boss_spectra as nbs


def _model_noise(rng, n):
    """Noise as calibrated for the bridge: scale 0.84 of the quoted error, neighbour correlation 0.40."""
    root = np.sqrt(1 - 4 * bbc.NOISE_RHO ** 2)
    z = rng.standard_normal(n + 1)
    return bbc.NOISE_SCALE * (np.sqrt((1 + root) / 2) * z[1:] + np.sqrt((1 - root) / 2) * z[:-1])


class BridgeNoiseTests(unittest.TestCase):
    def test_noise_table_is_fixed_and_positive(self):
        first = bbc._level_noise(17, True)
        bbc._level_noise.cache_clear()
        self.assertEqual(first, bbc._level_noise(17, True))
        self.assertGreater(first[0], 0)   # the upper level is biased high by noise
        self.assertGreater(first[1], 0)

    def test_noise_alone_rarely_triggers(self):
        """True level exactly 1 at pixel S/N 10: the bridge should act in well under 1% of draws."""
        rng = np.random.default_rng(11)
        wave = np.linspace(3950., 4550., 1201)
        ivar = np.full_like(wave, 1 / 10. ** 2)
        acted = 0
        for _ in range(300):
            continuum = np.full_like(wave, 100.)
            flux = 100. + 10. * _model_noise(rng, len(wave))
            bbc._bridge_interline(wave, flux, ivar, continuum, np.ones(len(wave), bool))
            acted += bool(np.any(continuum != 100.))
        self.assertLessEqual(acted, 3)

    def test_repeated_calls_give_the_same_continuum(self):
        rng = np.random.default_rng(5)
        wave = np.linspace(3950., 4550., 1201)
        flux = 108. + 2. * rng.standard_normal(len(wave))
        ivar = np.full_like(wave, 1 / 4.)
        runs = []
        for _ in range(2):
            continuum = np.full_like(wave, 100.)
            bbc._bridge_interline(wave, flux, ivar, continuum, np.ones(len(wave), bool))
            runs.append(continuum)
        np.testing.assert_array_equal(*runs)
        self.assertTrue(np.any(runs[0] != 100.))

    def test_half_bands_with_too_few_pixels_are_skipped(self):
        wave = np.linspace(3950., 4550., 1201)
        flux = np.full_like(wave, 110.)
        ivar = np.ones_like(wave)
        measured = np.arange(len(wave)) % 2 == 0   # every other pixel masked: one half is empty
        continuum = np.full_like(wave, 100.)
        bbc._bridge_interline(wave, flux, ivar, continuum, measured)
        np.testing.assert_array_equal(continuum, 100.)


def _reference_repeat_steps(ratios, limits):
    """repeat_steps as committed in cf3ded7 (one centre at a time)."""
    grid = np.arange(limits[0], limits[1] + 1, 2)
    strengths, residuals = np.zeros(len(grid)), np.zeros(len(grid))
    for i, centre in enumerate(grid):
        profiles = [[bcr.side_medians(x, r, centre, *flank) for flank in bcr.RATIO_FLANKS] for x, r in ratios]
        for index, minimum_shape in enumerate((.62, .76)):
            inner, outer = [p[index] for p in profiles], [p[-1] for p in profiles]
            if any(level is None for level in inner + outer):
                continue
            a, b = list(map(bcr.fraction, inner)), list(map(bcr.fraction, outer))
            sign = np.sign(b[0])
            if (all(sign * change >= .30 for change in a + b)
                    and all(abs(x) >= minimum_shape * abs(y) for x, y in zip(a, b))):
                strengths[i] = sign * min(abs(change) for change in a + b)
                residuals[i] = min(sign * bcr.detrended(x, y, index) for x, y in zip(inner, outer))
                break
    return strengths, residuals


class RepeatStepSearchTests(unittest.TestCase):
    def test_grid_medians_equal_side_medians(self):
        rng = np.random.default_rng(1)
        wave = np.sort(4000. + np.cumsum(rng.uniform(.3, 1.7, 900)))
        for dtype in (np.float32, np.float64):
            values = rng.normal(1., .1, len(wave)).astype(dtype)
            centres = np.arange(4000., wave[-1], 2.)
            for flank in bcr.RATIO_FLANKS:
                grid = bcr.side_medians_grid(wave, values, centres, *flank)
                for i in range(0, len(centres), 7):
                    expected = bcr.side_medians(wave, values, centres[i], *flank)
                    if expected is None:
                        self.assertTrue(np.isnan(grid[i]).all())
                    else:
                        self.assertEqual(grid[i].dtype, expected.dtype)
                        np.testing.assert_array_equal(grid[i], expected)

    def test_vectorised_steps_equal_the_reference(self):
        rng = np.random.default_rng(2)
        for trial in range(20):
            wave = np.sort(5000. + np.cumsum(rng.uniform(.5, 1.5, 1500)))
            ratios = []
            for _ in range(1 + trial % 2):
                level = np.where(wave < 5700., 1., .5 if trial % 3 else 1.6)
                r = (level * (1 + rng.normal(0, .05, len(wave)))).astype(np.float32 if trial % 2 else np.float64)
                ratios.append((wave, r))
            limits = (5000., float(np.floor(wave[-1])))
            got = [(j.centre, j.lower, j.upper, float(s), float(lo), float(hi))
                   for j, s, lo, hi in bcr.repeat_steps(ratios, limits)]
            strengths, residuals = _reference_repeat_steps(ratios, limits)
            grid = np.arange(limits[0], limits[1] + 1, 2)
            hits = np.flatnonzero(strengths)
            breaks = (np.diff(grid[hits]) > 38) | (np.diff(np.sign(strengths[hits])) != 0)
            expected = []
            for group in np.split(hits, np.flatnonzero(breaks) + 1):
                if len(group) and np.max(residuals[group]) >= .21:
                    lo, hi = grid[group[[0, -1]]]
                    if hi - lo >= 14:
                        centre = (lo + hi) / 2
                        expected.append((float(centre), float(centre - 24), float(centre + 24),
                                         float(np.sign(strengths[group[0]])), float(lo), float(hi)))
            self.assertEqual(got, expected)


class RepeatIndexListTests(unittest.TestCase):
    def test_filled_index_finds_the_same_files_as_listing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [("000001", "spec-000001-60000-111.fits"), ("000002", "spec-000002-60100-111.fits"),
                     ("000002", "spec-000002-60100-222.fits")]
            for field, name in names:
                (root / field).mkdir(exist_ok=True)
                (root / field / name).touch()
            listed = bcr.RepeatIndex(root)._paths({"111", "222"})
            filled = bcr.RepeatIndex(root).fill(str(root / f / n) for f, n in names)._paths({"111", "222"})
        self.assertEqual(listed, filled)
        self.assertEqual(len(filled), 3)

    def test_visit_identity_is_read_once_per_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec-000001-60000-111.fits"
            table = fits.BinTableHDU.from_columns(
                [fits.Column(name=n, format="K", array=np.array([v]))
                 for n, v in (("SDSS_ID", 5), ("MJD", 60000), ("CATALOGID", 111))], name="SPALL")
            fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
            bcr._visit_identity.cache_clear()
            first = bcr.visit_identity(path)
            second = bcr.visit_identity(path)
        self.assertEqual(first, (5, 60000, frozenset({"111"})))
        self.assertEqual(first, second)
        self.assertEqual(bcr._visit_identity.cache_info().hits, 1)


def _arrays(n=50):
    return (np.linspace(3.56, 4.0, n), np.ones(n), np.ones(n), np.ones(n))


def _processor(root, fields, process):
    """A real processor over fake field directories, with process_spectrum replaced."""
    for field, names in fields.items():
        (root / "in" / field).mkdir(parents=True, exist_ok=True)
        for name in names:
            (root / "in" / field / f"{name}.fits").touch()
    processor = nbs.SDSSSpectraProcessor(root / "in", root / "out", reference_dir=root / "in")
    processor.process_spectrum = process
    return processor


def _fit(path, *, recovery=None, bridge=None):
    if "bad" in path.stem:
        raise nbs.InvalidContinuumError("no signal")
    return _arrays()


class CrashRecoveryTests(unittest.TestCase):
    def test_complete_unregistered_group_is_registered_from_its_attributes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            processor = _processor(root, {"000001": ["spec-000001-60000-1"]},
                                   lambda path, *, recovery=None, bridge=None: calls.append(path) or _arrays())
            with h5py.File(root / "out" / "000001.h5", "w") as h5:
                group = h5.create_group("spec-000001-60000-1")
                for key, value in zip(("LOGLAM", "FLUX", "IVAR", "CONTINUUM"), _arrays()):
                    group.create_dataset(key, data=value)
                group.attrs["partial_normalisation"] = json.dumps({"retained_ranges_A": [[3600., 5000.]]})
                group.attrs["processed_time"] = 123.
            rows = processor.process_field(root / "in" / "000001", show_progress=False)
        self.assertEqual(calls, [])
        self.assertEqual(rows["status"].tolist(), ["partial"])
        self.assertEqual(rows["processed_time"].tolist(), [123.])

    def test_incomplete_group_is_refitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            processor = _processor(root, {"000001": ["spec-000001-60000-1"]},
                                   lambda path, *, recovery=None, bridge=None: calls.append(path) or _arrays())
            with h5py.File(root / "out" / "000001.h5", "w") as h5:
                h5.create_group("spec-000001-60000-1").create_dataset("LOGLAM", data=np.ones(3))
            rows = processor.process_field(root / "in" / "000001", show_progress=False)
            with h5py.File(root / "out" / "000001.h5", "r") as h5:
                self.assertIn("processed_time", h5["spec-000001-60000-1"].attrs)
        self.assertEqual(len(calls), 1)
        self.assertEqual(rows["status"].tolist(), ["full"])

    def test_unreadable_field_file_is_moved_aside(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processor = _processor(root, {"000001": ["spec-000001-60000-1"]}, _fit)
            (root / "out" / "000001.h5").write_bytes(b"not an HDF5 file")
            rows = processor.process_field(root / "in" / "000001", show_progress=False)
            aside = list((root / "out").glob("000001.h5.unreadable-*"))
        self.assertEqual(len(aside), 1)
        self.assertEqual(len(rows), 1)

    def test_parts_survive_an_interrupted_run(self):
        """Registry parts written per field are loaded by the next processor."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fields = {"000001": ["spec-000001-60000-1"], "000002": ["spec-000002-60000-2", "spec-000002-60000-bad"]}
            processor = _processor(root, fields, _fit)
            processor.process_all_fields(max_workers=1)
            (root / "out" / "processed_registry.parquet").unlink()   # as if the run died before the end
            failures = pd.read_parquet(root / "out" / "registry_parts" / "000002.failures.parquet")
            again = nbs.SDSSSpectraProcessor(root / "in", root / "out", reference_dir=root / "in")
        self.assertEqual(sorted(again.registry["spectrum_name"]), ["spec-000001-60000-1", "spec-000002-60000-2"])
        self.assertEqual(failures["spectrum_name"].tolist(), ["spec-000002-60000-bad"])

    def test_worker_processes_return_rows_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fields = {f"00000{i}": [f"spec-00000{i}-60000-{i}", f"spec-00000{i}-60000-bad{i}"] for i in range(1, 4)}
            processor = _processor(root, fields, _fit)
            processor.process_all_fields(max_workers=2)
            registry = pd.read_parquet(root / "out" / "processed_registry.parquet")
            failures = pd.read_parquet(root / "out" / "failed_registry.parquet")
        self.assertEqual(sorted(registry["spectrum_name"]), [f"spec-00000{i}-60000-{i}" for i in range(1, 4)])
        self.assertEqual(sorted(failures["spectrum_name"]), [f"spec-00000{i}-60000-bad{i}" for i in range(1, 4)])

    def test_resume_refuses_a_different_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "run_config.json").write_text(json.dumps({"input_dir": "/elsewhere"}))
            argv = ["x", "--input-dir", tmp, "--output-dir", str(out), "--workers", "1", "--resume"]
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                nbs.main()

    def test_saved_visit_is_dropped_from_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processor = _processor(root, {"000001": ["spec-000001-60000-1"]}, _fit)
            processor.failures = [{"field": "000001", "spectrum_name": "spec-000001-60000-1",
                                   "processed_time": 1., "error": "earlier attempt"}]
            processor.process_all_fields(max_workers=1)
            failures = pd.read_parquet(root / "out" / "failed_registry.parquet")
        self.assertTrue(failures.empty)


if __name__ == "__main__":
    unittest.main()
