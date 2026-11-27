"""Checks for the per-star Hδ bridge (WS0, 2026-11-25): bridge plans, the record, the star step."""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from boss_stellar_pipelines.normalisation import boss_balmer_continuum as bbc
from boss_stellar_pipelines.normalisation import boss_hdelta_star as star
from boss_stellar_pipelines.normalisation import normalise_boss_spectra as nbs


def _visit(level=108., seed=5, error=2.):
    rng = np.random.default_rng(seed)
    wave = np.linspace(3950., 4550., 1201)
    flux = level + error * rng.standard_normal(len(wave))
    ivar = np.full_like(wave, 1 / error ** 2)
    return wave, flux, ivar, np.ones(len(wave), bool)


def _bridge(visit, plan=None, continuum=100.):
    wave, flux, ivar, measured = visit
    cont = np.full_like(wave, continuum)
    record = {}
    token = bbc.HDELTA_BRIDGE_PLAN.set(plan)
    try:
        bbc._bridge_interline(wave, flux, ivar, cont, measured, record)
    finally:
        bbc.HDELTA_BRIDGE_PLAN.reset(token)
    return cont, record


class BridgePlanTests(unittest.TestCase):
    def test_default_plan_records_and_fires(self):
        cont, record = _bridge(_visit())
        self.assertTrue(record["applied"])
        self.assertEqual(record["plan"], "visit")
        self.assertTrue(record["support"] and record["snr_guard"] and record["geometry"])
        self.assertGreater(record["excess"], 3 * record["sigma"])
        np.testing.assert_allclose(record["ratios"], 1.08, atol=.01)
        self.assertEqual(len(record["ratio_sigma"]), 3)

    def test_record_does_not_change_the_default_bridge(self):
        visit = _visit()
        wave, flux, ivar, measured = visit
        plain = np.full_like(wave, 100.)
        bbc._bridge_interline(wave, flux, ivar, plain, measured)
        recorded, _ = _bridge(visit)
        np.testing.assert_array_equal(plain, recorded)

    def test_own_ratios_as_shape_reproduce_the_default_bridge(self):
        visit = _visit()
        fired, record = _bridge(visit)
        shaped, again = _bridge(visit, ("shape", tuple(record["ratios"])))
        np.testing.assert_array_equal(fired, shaped)
        self.assertEqual(again["plan"], "shape")
        self.assertTrue(again["applied"])

    def test_off_plan_leaves_the_continuum(self):
        cont, record = _bridge(_visit(), ("off",))
        np.testing.assert_array_equal(cont, 100.)
        self.assertFalse(record["applied"])
        self.assertTrue(record["geometry"])   # still measured

    def test_shape_applies_below_the_trigger_and_the_snr_guard(self):
        """A visit with no significant excess and band S/N < 5 still gets the star's shape."""
        visit = _visit(level=100., seed=2, error=40.)
        default, record = _bridge(visit)
        np.testing.assert_array_equal(default, 100.)
        self.assertFalse(record["snr_guard"])
        shaped, _ = _bridge(visit, ("shape", (1.05, 1.08, 1.06)))
        core = (visit[0] > 4095) & (visit[0] < 4110)
        self.assertTrue(np.all(shaped[core] > 104.))
        self.assertTrue(np.all(shaped[visit[0] > 4255] == 100.))

    def test_shape_keeps_the_support_guard(self):
        wave, flux, ivar, measured = _visit()
        measured = measured & ~((wave > 4040) & (wave < 4070))
        cont, record = _bridge((wave, flux, ivar, measured), ("shape", (1.05, 1.08, 1.06)))
        np.testing.assert_array_equal(cont, 100.)
        self.assertFalse(record["support"])


def _measurements(stars):
    """Rows of a pass-1 measurement table; stars: {sdss_id: [(excess, sigma, ratios), ...]}."""
    rows = []
    for sid, visits in stars.items():
        for i, (excess, sigma, ratios) in enumerate(visits):
            guarded = ratios is not None
            row = dict(spectrum_name=f"spec-{sid}-{i}", field="000001", sdss_id=str(sid), support=True,
                       excess=excess, sigma=sigma, even=excess, odd=excess, snr_guard=guarded,
                       geometry=guarded, applied=excess > max(.02, 3 * sigma))
            for anchor, ratio in zip(star.ANCHORS, ratios or [np.nan] * 3):
                row[f"r_{anchor}"], row[f"s_{anchor}"] = ratio, .005
            rows.append(row)
    return pd.DataFrame(rows).set_index("spectrum_name")


class StarStepTests(unittest.TestCase):
    def test_decision_shape_and_flags(self):
        base = (1.05, 1.08, 1.06)
        table = _measurements({
            1: [(.05, .01, base), (.04, .01, base), (.06, .01, base), (.05, .01, (1.05, 1.16, 1.06))],
            2: [(.01, .01, base), (.00, .01, base), (.01, .01, base)],          # below threshold: off
            3: [(.05, .01, base)],                                               # one visit: per-visit rule
            4: [(.05, .01, (1.00, 1.00, 1.00)), (.05, .01, (1.10, 1.10, 1.10))],  # two guarded, disagree
            5: [(.05, .01, base), (.05, .01, None), (.05, .01, None)],           # one guarded visit
        })
        plan = star.plan(table)
        get = lambda sid: plan[plan.sdss_id.eq(str(sid))]
        one = get(1)
        self.assertTrue(one.hdelta_bridge.eq("shape").all())
        np.testing.assert_allclose(one[[f"r_{a}" for a in star.ANCHORS]].iloc[0], (1.05, 1.08, 1.06))
        self.assertEqual(one.hdelta_flag.tolist(), ["ok", "ok", "ok", "departs"])
        self.assertTrue(get(2).hdelta_bridge.eq("off").all())
        self.assertTrue(get(2).hdelta_flag.eq("").all())
        self.assertEqual(get(3).hdelta_bridge.tolist(), ["visit"])
        self.assertEqual(get(4).hdelta_flag.tolist(), ["departs", "departs"])
        np.testing.assert_allclose(get(4).r_a4058, 1.05)
        self.assertEqual(get(5).hdelta_flag.tolist(), ["untested"] * 3)
        self.assertTrue(get(5).hdelta_bridge.eq("shape").all())

    def test_two_guarded_visits_match_by_star_when_interleaved(self):
        quiet = (.05, .01, (1.0,) * 3)
        shifted = (.05, .01, (1.1, 1.0, 1.0))
        grouped = _measurements({2: [quiet, shifted], 1: [quiet, quiet]})
        expected_z = .1 / np.hypot(.005, .005)
        interleaved = grouped.loc[["spec-2-0", "spec-1-0", "spec-1-1", "spec-2-1"]]
        for visits in (grouped, interleaved):
            with self.subTest(order=visits.index.tolist()):
                result = star.plan(visits).sort_index()
                np.testing.assert_allclose(result.zmax, [0, 0, expected_z, expected_z])
                self.assertEqual(result.hdelta_flag.tolist(), ["ok", "ok", "departs", "departs"])

    def test_half_sign_veto(self):
        table = _measurements({7: [(.05, .01, (1.05,) * 3)] * 3})
        table["odd"] = -.01
        self.assertTrue(star.plan(table).hdelta_bridge.eq("off").all())

    def test_bridged_star_without_guarded_visit_keeps_the_visit_rule(self):
        table = _measurements({8: [(.05, .01, None), (.05, .01, None)]})
        plan = star.plan(table)
        self.assertTrue(plan.hdelta_bridge.eq("visit").all())
        self.assertTrue(plan.hdelta_flag.eq("").all())


class ProcessorRecordTests(unittest.TestCase):
    def test_plan_is_applied_and_recorded_before_processed_time(self):
        n = 50
        arrays = (np.linspace(3.56, 4.0, n), np.ones(n), np.ones(n), np.ones(n))
        seen = []

        def process(path, *, recovery=None, bridge=None):
            seen.append(bbc.HDELTA_BRIDGE_PLAN.get())
            bridge.update(support=True, excess=float("nan"), ratios=[1.01, 1.02, 1.03])
            return arrays

        processor = nbs.SDSSSpectraProcessor.__new__(nbs.SDSSSpectraProcessor)
        processor._fit_spectrum = process
        processor.hdelta_plan = {"spec-000001-60000-1": (("shape", (1.01, 1.02, 1.03)), "departs")}
        with tempfile.TemporaryDirectory() as tmp:
            field = Path(tmp) / "in" / "000001"
            field.mkdir(parents=True)
            for name in ("spec-000001-60000-1", "spec-000001-60000-2"):
                (field / f"{name}.fits").touch()
            processor.output_dir = Path(tmp) / "out"
            processor.output_dir.mkdir()
            processor.failures, processor._failure_lock = [], nbs.threading.Lock()
            rows = processor.process_field(field, show_progress=False)
            with h5py.File(processor.output_dir / "000001.h5", "r") as h5:
                keys = list(h5["spec-000001-60000-1"].attrs)
                record = json.loads(h5["spec-000001-60000-1"].attrs["hdelta_bridge"])
                again = nbs._registry_row_from_group(h5, "spec-000001-60000-1", "000001", "000001.h5")
        self.assertEqual(seen, [("shape", (1.01, 1.02, 1.03)), None])
        self.assertIsNone(bbc.HDELTA_BRIDGE_PLAN.get())
        self.assertEqual(keys[-1], "processed_time")
        self.assertEqual(record["plan"], "shape")
        self.assertIsNone(record["excess"])
        self.assertEqual(rows.hdelta_bridge.tolist(), ["shape", "visit"])
        self.assertEqual(rows.hdelta_flag.tolist(), ["departs", ""])
        self.assertEqual((again["hdelta_bridge"], again["hdelta_flag"]), ("shape", "departs"))

    def test_plan_file_round_trip(self):
        table = pd.DataFrame({"spectrum_name": ["a", "b", "c"], "hdelta_bridge": ["shape", "off", "visit"],
                              "hdelta_flag": ["ok", "", ""], "r_a3993": [1.01, np.nan, np.nan],
                              "r_a4058": [1.02, np.nan, np.nan], "r_a4159": [1.03, np.nan, np.nan]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.parquet"
            table.to_parquet(path)
            plan = nbs.read_hdelta_plan(path)
        self.assertEqual(plan["a"], (("shape", (1.01, 1.02, 1.03)), "ok"))
        self.assertEqual(plan["b"], (("off",), ""))
        self.assertEqual(plan["c"], (None, ""))

    def test_plan_from_the_star_step_reads_back(self):
        plan = star.plan(_measurements({1: [(.05, .01, (1.05, 1.08, 1.06))] * 3}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.parquet"
            plan.to_parquet(path)                       # spectrum_name as the index
            read = nbs.read_hdelta_plan(path)
        self.assertEqual(read["spec-1-0"], (("shape", (1.05, 1.08, 1.06)), "ok"))

    def test_measurements_are_read_back_from_a_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp) / "000001.h5", "w") as h5:
                group = h5.create_group("spec-000001-60000-1")
                group.attrs["original_file"] = "/x/spec-000001-60000-1.fits"
                group.attrs["hdelta_bridge"] = json.dumps(dict(support=True, excess=.05, sigma=.01, even=.05,
                                                               odd=.04, snr_guard=True, geometry=True, applied=True,
                                                               ratios=[1.01, 1.02, 1.03], ratio_sigma=[.01] * 3))
                group.attrs["processed_time"] = 1.
            table = star.read_measurements(tmp)
        self.assertEqual(table.loc["spec-000001-60000-1", "r_a4058"], 1.02)
        self.assertTrue(table.loc["spec-000001-60000-1", "geometry"])


if __name__ == "__main__":
    unittest.main()
