"""Interaction checks between the November continuum repairs.

Written for the WS0 validation of HotStarsBOSS develop at f6b4957 and extended
with the fixes proposed there (step path, bridge, blue taper, edge mask, noisy
pixels, status records, entry point).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np

from boss_stellar_pipelines.normalisation import boss_balmer_continuum
from boss_stellar_pipelines.normalisation import boss_blue_continuum
from boss_stellar_pipelines.normalisation import boss_normalisation
from boss_stellar_pipelines.normalisation import normalise_boss_spectra as nbs
from boss_stellar_pipelines.normalisation.boss_continuum_recovery import Jump
from boss_stellar_pipelines.normalisation.boss_normalisation import InvalidContinuumError
from boss_stellar_pipelines.normalisation.boss_short_continuum import fit_short_span


def _flat_spectrum(lo=4000., hi=6000., n=1001, level=280., error=30.):
    wave = np.linspace(lo, hi, n)
    flux = level + .02 * (wave - lo)
    ivar = np.full_like(flux, 1 / error**2)
    return wave, flux, ivar


class RetryMaskTests(unittest.TestCase):
    """A retry must not restore a rejected artefact."""

    def setUp(self):
        self.wave, self.flux, self.ivar = _flat_spectrum()
        self.flags = np.zeros(len(self.wave), dtype=np.int32)
        self.and_mask = np.zeros(len(self.wave), dtype=np.int32)
        self.flux[80] = -2507.          # flagged negative spike: corrupt
        self.flags[80] = 1
        self.flux[180:183] = 3200.      # extreme but unflagged: fit-only
        self.and_mask[500:510] = 1      # AND_MASK pixels
        self.mask = np.ones(len(self.wave), bool)

    def test_and_mask_retry_keeps_corrupt_pixels_rejected(self):
        disagree = Mock(side_effect=[True] + [False] * 20)
        with patch.object(nbs, "_boundary_disagrees", disagree):
            normalised, weight, continuum = nbs._guarded_fit(
                self.wave, self.flux, self.ivar, self.and_mask, self.flags, self.mask, Path("test"))
        self.assertGreater(disagree.call_count, 1)
        self.assertEqual(weight[80], 0.)
        self.assertTrue(np.isnan(normalised[80]) and np.isnan(continuum[80]))
        self.assertTrue(np.all(weight[500:510] == 0.))
        # Pixels excluded only from the fit keep their output weight.
        self.assertTrue(np.all(weight[180:183] > 0))
        np.testing.assert_allclose(normalised[180:183], self.flux[180:183] / continuum[180:183])

    def test_raw_pixel_retry_keeps_corrupt_pixels_rejected(self):
        self.flux[700], self.flags[700] = 5000., 1   # flagged positive raw spike
        disagree = Mock(side_effect=[True, True] + [False] * 20)
        with patch.object(nbs, "_boundary_disagrees", disagree):
            normalised, weight, _ = nbs._guarded_fit(
                self.wave, self.flux, self.ivar, self.and_mask, self.flags, self.mask, Path("test"))
        self.assertEqual(weight[80], 0.)
        self.assertEqual(weight[700], 0.)
        # The raw-pixel retry starts again from all usable pixels, so the
        # AND_MASK exclusion of the previous retry is not carried over.
        self.assertTrue(np.all(weight[500:510] > 0))


class AcceptanceUsesFinalContinuumTests(unittest.TestCase):
    def test_boundary_check_sees_the_continuum_after_the_spike_refit(self):
        wave, flux, ivar = _flat_spectrum()

        def refit(wave, flux, ivar, result, mask, or_mask, normalise):
            flux_norm, ivar_norm, continuum, meta = result
            return (flux / 7., ivar_norm, np.full_like(continuum, 7.), meta), mask

        disagree = Mock(return_value=False)
        with patch.object(nbs, "_refit_without_spikes", refit), \
                patch.object(nbs, "_boundary_disagrees", disagree):
            nbs._guarded_fit(wave, flux, ivar, None, None, np.ones(len(wave), bool), Path("test"))
        self.assertEqual(disagree.call_count, 2)
        for call in disagree.call_args_list:
            np.testing.assert_array_equal(call.args[2], 7.)


class RepeatAvailabilityTests(unittest.TestCase):
    def _processor(self, wave, flux, ivar):
        processor = nbs.SDSSSpectraProcessor.__new__(nbs.SDSSSpectraProcessor)
        processor.retry_with_and_mask = True
        loglam = np.log10(wave)
        processor.load_spectrum = lambda *_, **__: (loglam, flux, ivar, None, None, None)
        return processor

    def test_unreadable_repeat_cache_keeps_the_full_fit(self):
        wave, flux, ivar = _flat_spectrum(3600., 9000., 3001)
        processor = self._processor(wave, flux, ivar)
        processor.repeat_index = Mock()
        processor.repeat_index.select.side_effect = OSError("cache offline")
        native = 10 ** np.log10(wave)
        expected = nbs._guarded_fit(native, flux, ivar, None, None, np.ones(len(wave), bool), Path("x"))
        recovery = {}
        with patch.object(nbs, "likely_flux_step", return_value=True):
            _, normalised, weight, continuum = processor.process_spectrum(Path("x"), recovery=recovery)
        np.testing.assert_allclose(weight, expected[1], rtol=1e-12)
        np.testing.assert_allclose(continuum, expected[2], rtol=1e-12)
        self.assertEqual(recovery, {})

    def test_failed_repeat_fit_gives_no_short_span_continuum(self):
        wave, flux, ivar = _flat_spectrum(4500., 6000., 801)
        raw = (np.log10(wave), flux, ivar, None, None, None)
        reference = (np.log10(wave), flux * 1.1, ivar, None, None, None)
        with patch.object(nbs, "_guarded_fit", side_effect=InvalidContinuumError("bad repeat")):
            curves = nbs.SDSSSpectraProcessor._fit_repeat_continua(
                raw, [(Path("repeat"), 60000, reference, 50., len(wave))])
        self.assertEqual(curves, [])
        curve, reason = fit_short_span(wave, np.arange(40), curves)
        self.assertIsNone(curve)
        self.assertEqual(reason, "no usable repeat continuum")

    def test_repeat_continuum_is_aligned_after_the_3600_cut(self):
        wave = np.geomspace(3560., 6000., 2000)
        loglam = np.log10(wave)
        flux, ivar = 300. + .01 * (wave - 3560.), np.full(len(wave), 1e-2)
        start = np.searchsorted(wave, nbs.MIN_WAVELENGTH)
        raw = tuple(v[start:] for v in (loglam, flux, ivar)) + (None, None, None)
        # The repeat starts four pixels later than the target.
        reference = (loglam[4:], 1.2 * flux[4:], ivar[4:], None, None, None)
        curves = nbs.SDSSSpectraProcessor._fit_repeat_continua(
            raw, [(Path("repeat"), 60000, reference, 50., len(wave))])
        self.assertEqual(len(curves), 1)
        base, anchors, ratio, noise = curves[0]
        self.assertEqual(len(base), len(raw[0]))
        finite = np.isfinite(base)
        self.assertTrue(finite.sum() > .9 * len(base))
        # Repeat continuum tracks 1.2 x the target flux on the shared grid.
        np.testing.assert_allclose(base[finite] / (1.2 * raw[1][finite]), 1., atol=.02)
        np.testing.assert_allclose(ratio[np.isfinite(ratio)], -np.log(1.2), atol=1e-6)


class StepRecoveryFallbackTests(unittest.TestCase):
    def test_valid_full_fit_survives_when_no_span_between_confirmed_steps_fits(self):
        """Keep the accepted full fit and record why it was not split."""
        wave, flux, ivar = _flat_spectrum(3600., 9000., 3001)
        processor = nbs.SDSSSpectraProcessor.__new__(nbs.SDSSSpectraProcessor)
        processor.retry_with_and_mask = True
        loglam = np.log10(wave)
        processor.load_spectrum = lambda *_, **__: (loglam, flux, ivar, None, None, None)

        def recover(path, raw, wave, mask, recovery, failure, *, candidate=None, bridge=None):
            if candidate is None:
                return raw[0], *nbs._guarded_fit(wave, raw[1], raw[2], None, None, mask, path)
            raise InvalidContinuumError("no usable fit in (3600.0, 9000.0) Å: [...]")

        processor._recover_partial = recover
        recovery = {}
        with patch.object(nbs, "likely_flux_step", return_value=True):
            _, _, weight, _ = processor.process_spectrum(Path("x"), recovery=recovery)
        self.assertTrue(np.all(weight > 0))
        self.assertIn("no usable fit", recovery["unsplit_steps"])

    def test_step_search_after_full_fit_starts_at_screened_wavelengths(self):
        wave, flux, ivar = _flat_spectrum(3600., 9000., 3001)
        raw = (np.log10(wave), flux, ivar, None, None, None)
        processor = nbs.SDSSSpectraProcessor.__new__(nbs.SDSSSpectraProcessor)
        processor.repeat_index = Mock()
        processor.repeat_index.select.return_value = [(Path("r"), 60001, raw, 50., len(wave))]
        searched = []

        def confirm(raw, repeats, limits):
            searched.append(limits)
            return []

        candidate = nbs._guarded_fit(wave, flux, ivar, None, None, np.ones(len(wave), bool), Path("x"))
        with patch.object(nbs, "confirmed_jumps", confirm), \
                patch.object(nbs, "measured_boundary_jumps", return_value=[]):
            out = processor._recover_partial(Path("x"), raw, wave, np.ones(len(wave), bool), {}, "steps",
                                             candidate=candidate)
        self.assertTrue(searched)
        self.assertTrue(all(lo >= nbs.MIN_STEP_WAVE for lo, _ in searched))
        np.testing.assert_array_equal(out[2], candidate[1])

    def test_steps_overlapping_halpha_or_hbeta_are_dropped(self):
        jumps = [Jump(6563., 6550., 6575., "x"), Jump(6608., 6608., 6608., "x"), Jump(4861., 4850., 4870., "x"),
                 Jump(6000., 5990., 6010., "x"), Jump(6650., 6650., 6650., "x")]
        self.assertEqual([j.centre for j in nbs._outside_protected_lines(jumps)], [6000., 6650.])


class EdgeMaskTests(unittest.TestCase):
    def _normalise(self, invalid):
        wave = np.geomspace(3600., 10300., 4001)
        flux = np.ones_like(wave)
        # Pixel S/N 2: too weak for the blue and Balmer sideband repairs.
        ivar = np.full_like(wave, 4.)
        first = np.ones_like(wave)
        first[invalid(wave)] = 1e-12
        with patch.object(boss_normalisation, "continuum_iterative_sigma_clip",
                          return_value=(first, {"last_spline_anchor_A": 10000.})):
            return boss_normalisation.normalise_spectrum(
                wave, flux, ivar, repair_blue=True, local_refine=False)

    def test_leading_blue_floor_is_masked_as_an_edge(self):
        _, weight, _, meta = self._normalise(lambda w: w < 3620.)
        self.assertEqual(len(meta["unfitted_edge_ranges_A"]), 1)
        self.assertLess(meta["unfitted_edge_ranges_A"][0][0], 3600.1)

    def test_interior_blue_floor_truncates_the_blue_side(self):
        """An invalid blue continuum zero-weights everything blueward of it, not a hole."""
        wave = np.geomspace(3600., 10300., 4001)
        _, weight, _, meta = self._normalise(lambda w: (w > 3880.) & (w < 3895.))
        self.assertTrue(np.all(weight[wave < 3895.] == 0))
        self.assertTrue(np.all(weight[wave > 3896.] > 0))
        self.assertEqual(len(meta["unfitted_edge_ranges_A"]), 1)
        self.assertLess(meta["unfitted_edge_ranges_A"][0][0], 3600.1)


class BlueTaperTests(unittest.TestCase):
    def test_local_curve_rejoins_the_input_at_group_edges(self):
        wave = np.linspace(3600., 4100., 1001)
        flux = np.full_like(wave, 100.)
        ivar = np.ones_like(wave)
        measured = ~((wave > 3800.) & (wave < 3880.))     # splits the anchors into two groups
        base = np.full_like(wave, 60.)
        even = boss_blue_continuum._anchors(wave, flux, ivar, measured & (np.arange(len(wave)) % 2 == 0))
        trial, _ = boss_blue_continuum._local_curve(wave, base, measured, even)
        step = abs(np.diff(np.log(trial)))
        self.assertLess(step.max(), .03)
        self.assertGreater(trial[np.argmin(abs(wave - 3950.))], 90.)
        # At the spectrum's own blue end the repair is extended, not tapered.
        self.assertGreater(trial[0], 90.)


class BridgeTests(unittest.TestCase):
    def _bridge(self, error, level=110.):
        wave = np.linspace(3950., 4550., 1201)
        flux = np.full_like(wave, level)
        ivar = np.full_like(wave, 1 / error**2)
        continuum = np.full_like(wave, 100.)
        boss_balmer_continuum._bridge_interline(wave, flux, ivar, continuum, np.ones(len(wave), bool))
        return wave, continuum

    def test_bridge_raises_a_significantly_low_continuum(self):
        wave, continuum = self._bridge(1.)
        self.assertGreater(continuum[np.argmin(abs(wave - 4100.))], 105.)
        # The bridge rejoins the input before the Hγ wing.
        np.testing.assert_array_equal(continuum[wave > 4256.], 100.)

    def test_bridge_never_lowers_the_continuum(self):
        """Flux below the continuum in the bands is real (Balmer wings, metal lines)."""
        _, continuum = self._bridge(1., level=90.)
        np.testing.assert_array_equal(continuum, 100.)

    def test_bridge_ignores_weak_bands(self):
        _, continuum = self._bridge(50.)
        np.testing.assert_array_equal(continuum, 100.)

    def test_bridge_ignores_an_excess_below_the_floor(self):
        _, continuum = self._bridge(.5, level=101.5)
        np.testing.assert_array_equal(continuum, 100.)

    def test_bridge_does_not_use_the_he_ii_4200_band(self):
        """Flux at 4198-4214 Å (He II 4199.8 in O stars) neither triggers nor shapes the bridge."""
        wave = np.linspace(3950., 4550., 1201)
        flux = np.full_like(wave, 100.)
        flux[(wave >= 4198.) & (wave <= 4214.)] = 80.
        ivar = np.ones_like(wave)
        continuum = np.full_like(wave, 100.)
        boss_balmer_continuum._bridge_interline(wave, flux, ivar, continuum, np.ones(len(wave), bool))
        np.testing.assert_array_equal(continuum, 100.)


class RepeatStepSignalTests(unittest.TestCase):
    def _jumps(self, snr):
        from boss_stellar_pipelines.normalisation.boss_continuum_recovery import confirmed_jumps
        wave = np.arange(4600., 5400., 1.)
        flux = np.where(wave < 5000., 100., 50.)
        ivar = np.full_like(wave, (snr / 100.)**2)
        raw = (np.log10(wave), flux, ivar)
        repeat = (np.log10(wave), np.full_like(wave, 100.), np.full_like(wave, 1.))
        return confirmed_jumps(raw, [repeat, repeat], (4600., 5400.))

    def test_repeat_confirmed_step_needs_measured_target_flux(self):
        self.assertTrue(self._jumps(50.))
        self.assertEqual(self._jumps(2.), [])


class RingingTests(unittest.TestCase):
    def test_sawtooth_edge_is_corrupt_but_lines_are_not(self):
        """A decaying sawtooth that fills the local window, as at a ringing blue edge."""
        from boss_stellar_pipelines.normalisation.boss_pixel_masks import raw_pixel_masks
        rng = np.random.default_rng(3)
        wave = np.linspace(3600., 4600., 1001)
        flux = 60. + rng.normal(0, 20., len(wave))
        flux -= 40. * np.exp(-.5 * ((wave - 4300.) / 1.)**2)      # narrow deep absorption
        flux += 400. * np.exp(-.5 * ((wave - 4400.) / .8)**2)     # narrow emission peak
        ivar = np.full_like(wave, 1 / 20.**2)
        amplitude = 7000. * np.exp(-np.arange(60) / 25.)
        flux[:60] = 60. + amplitude * (-1.)**np.arange(60)
        _, fit_only, corrupt = raw_pixel_masks(flux, ivar, np.ones(len(wave), bool), None, None)
        strong = np.flatnonzero(amplitude > 600)
        self.assertTrue(np.all(corrupt[strong]))
        self.assertFalse(corrupt[80:].any())


class OutputStatusTests(unittest.TestCase):
    def test_edge_only_full_fit_is_recorded_as_full_edge_masked(self):
        """Edge-only full fits get their own attribute and registry status."""
        processor = nbs.SDSSSpectraProcessor.__new__(nbs.SDSSSpectraProcessor)
        n = 50
        arrays = (np.linspace(3.56, 4.0, n), np.ones(n), np.ones(n), np.ones(n))

        def process(path, *, recovery=None, bridge=None):
            recovery.update(unfitted_edge_pixels=3, unfitted_edge_ranges_A=[[3600., 3601.]])
            return arrays

        processor.process_spectrum = process
        with tempfile.TemporaryDirectory() as tmp:
            field = Path(tmp) / "in" / "000001"
            field.mkdir(parents=True)
            (field / "spec-000001-60000-1.fits").touch()
            processor.output_dir = Path(tmp) / "out"
            processor.output_dir.mkdir()
            processor.failures, processor._failure_lock = [], nbs.threading.Lock()
            rows = processor.process_field(field, show_progress=False)
            with h5py.File(processor.output_dir / "000001.h5", "r") as h5:
                attrs = dict(h5["spec-000001-60000-1"].attrs)
        self.assertEqual(rows["status"].tolist(), ["full_edge_masked"])
        self.assertNotIn("partial_normalisation", attrs)
        detail = json.loads(attrs["normalisation_notes"])
        self.assertEqual(set(detail), {"unfitted_edge_pixels", "unfitted_edge_ranges_A"})

    def test_failures_are_kept_in_a_registry(self):
        processor = nbs.SDSSSpectraProcessor.__new__(nbs.SDSSSpectraProcessor)
        processor.process_spectrum = Mock(side_effect=InvalidContinuumError("no signal"))
        with tempfile.TemporaryDirectory() as tmp:
            field = Path(tmp) / "in" / "000002"
            field.mkdir(parents=True)
            (field / "spec-000002-60000-2.fits").touch()
            processor.output_dir = Path(tmp) / "out"
            processor.output_dir.mkdir()
            processor.registry_file = processor.output_dir / "processed_registry.parquet"
            processor.failure_file = processor.output_dir / "failed_registry.parquet"
            processor.failures, processor._failure_lock = [], nbs.threading.Lock()
            processor.registry = nbs.pd.DataFrame(columns=["field", "spectrum_name", "processed_time",
                                                           "h5_file", "status"])
            processor.process_field(field, show_progress=False)
            processor.save_registry()
            failures = nbs.pd.read_parquet(processor.failure_file)
        self.assertEqual(failures["spectrum_name"].tolist(), ["spec-000002-60000-2"])
        self.assertIn("no signal", failures["error"].iloc[0])


class EntryPointTests(unittest.TestCase):
    def test_main_has_no_default_output(self):
        with patch.object(sys, "argv", ["boss_stellar_pipelines.normalisation.normalise_boss_spectra.py"]), \
                patch.object(nbs, "SDSSSpectraProcessor") as processor, \
                self.assertRaises(SystemExit):
            nbs.main()
        processor.assert_not_called()

    def test_main_refuses_a_non_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "existing.h5").touch()
            argv = ["x", "--input-dir", tmp, "--output-dir", tmp, "--workers", "1"]
            with patch.object(sys, "argv", argv), patch.object(nbs, "SDSSSpectraProcessor") as processor, \
                    self.assertRaises(SystemExit):
                nbs.main()
            processor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
