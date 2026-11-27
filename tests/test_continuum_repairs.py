"""Regression checks for the BOSS continuum repairs."""

import unittest
from unittest.mock import patch

import numpy as np

from boss_stellar_pipelines.normalisation import boss_normalisation
from boss_stellar_pipelines.normalisation.boss_balmer_continuum import repair_balmer_continuum
from boss_stellar_pipelines.normalisation.boss_blue_continuum import repair_blue_continuum
from boss_stellar_pipelines.normalisation.boss_pixel_masks import raw_pixel_masks
from boss_stellar_pipelines.normalisation.boss_short_continuum import fit_short_span
from boss_stellar_pipelines.normalisation.boss_spectral_steps import likely_flux_step, measured_boundary_jumps
from boss_stellar_pipelines.normalisation.normalise_boss_spectra import SDSSSpectraProcessor, _boundary_disagrees, _guarded_fit
from pathlib import Path


class GapInitialisationTests(unittest.TestCase):
    def test_interpolates_from_neighbours_and_extends_edges(self):
        wave = np.array([3600., 3700., 3800., 4100., 4300., 4400., 4500.])
        flux = np.array([np.nan, 2., np.nan, 10., np.nan, 5., np.nan])
        measured = np.isfinite(flux)
        with (patch.object(boss_normalisation, "percentile_filter", side_effect=lambda f, **_: f) as seed,
              patch.object(boss_normalisation, "gaussian_filter1d", side_effect=lambda f, **_: f)):
            boss_normalisation.continuum_iterative_sigma_clip(
                wave, flux, base_mask=measured, dv=60, n_iter=0,
            )
        np.testing.assert_allclose(seed.call_args.args[0], [2, 2, 4, 10, 20 / 3, 5, 5])
        np.testing.assert_array_equal(np.isfinite(flux), measured)


class RawArtefactTests(unittest.TestCase):
    def test_sky_of_either_sign_and_negative_spike_are_masked(self):
        flux = np.full(601, 280.)
        ivar = np.full_like(flux, 1 / 30.**2)
        sky = np.zeros_like(flux)
        flags = np.zeros(len(flux), dtype=np.int32)
        flux[100:102], sky[100:102] = [-2507, -1200], [2780, 1500]
        flux[220:223], sky[220:223] = [3000, 3200, 2600], [-2600, -2950, -2600]
        flux[300:311], flux[400], flux[480] = 10, -30, 3500
        flags[[100, 222, 305, 400, 480]] = 1
        good = np.ones(len(flux), bool)
        _, excluded, corrupt = raw_pixel_masks(flux, ivar, good, flags, sky)
        np.testing.assert_array_equal(np.flatnonzero(corrupt), [100, 101, 220, 221, 222])
        self.assertTrue(excluded[480])
        self.assertTrue(np.all(excluded[corrupt]))

    def test_fit_and_output_have_distinct_masks(self):
        flux = np.full(401, 280.)
        flux[80], flux[180:183] = -2507., 3200.
        ivar = np.full_like(flux, 1 / 30.**2)
        flags = np.zeros(len(flux), dtype=np.int32)
        flags[80] = 1
        wave = np.linspace(3600., 4050., len(flux))
        normalised, weight, continuum = _guarded_fit(
            wave, flux, ivar, None, flags, np.ones(len(wave), bool), Path("test"),
        )
        self.assertEqual(weight[80], 0.)
        self.assertTrue(np.isnan(normalised[80]) and np.isnan(continuum[80]))
        self.assertTrue(np.all(weight[180:183] > 0))


class BlueContinuumTests(unittest.TestCase):
    def test_repair_bridges_absorption_and_preserves_red_continuum(self):
        wave = np.linspace(3600., 4300., 1401)
        actual = 100. + .06 * (wave - 3600.)
        line = np.exp(-.5 * ((wave - 3890.1) / 6)**2)
        flux = actual * (1 - .6 * line)
        ivar = np.ones_like(wave)
        original = actual * (1 - .4 * np.exp(-.5 * ((wave - 3890.1) / 37)**2))
        trial = repair_blue_continuum(wave, flux, ivar, original, np.ones(len(wave), bool))
        core = abs(wave - 3890.1) <= 6
        np.testing.assert_allclose(trial[core], actual[core], rtol=.04)
        np.testing.assert_array_equal(trial[wave >= 4050.], original[wave >= 4050.])
        self.assertLess(np.min(flux[core] / trial[core]), .45)

    def test_weak_pixels_keep_the_positive_continuum(self):
        wave = np.linspace(3700., 4500., 1001)
        original = np.full_like(wave, 15.)
        ivar = np.full_like(wave, .001)
        measured = np.ones(len(wave), bool)
        np.testing.assert_array_equal(
            repair_blue_continuum(wave, np.zeros_like(wave), ivar, original, measured),
            original,
        )


class BalmerContinuumTests(unittest.TestCase):
    def test_hbeta_sidebands_correct_spline_without_erasing_absorption(self):
        wave = np.linspace(4680., 5100., 841)
        c = np.full_like(wave, 100.)
        line = np.exp(-.5 * ((wave - 4862.7) / 13)**2)
        flux = c * (1 - .55 * line)
        first = c * (1 - .25 * line)
        ivar = np.ones_like(wave)
        keep = np.ones(len(wave), bool)
        trial = repair_balmer_continuum(wave, flux, ivar, first, keep)
        core = abs(wave - 4862.7) < 1.
        np.testing.assert_allclose(trial[core], 100., rtol=.015)
        np.testing.assert_array_equal(trial[(wave < 4775.) | (wave >= 4940.)],
                                      first[(wave < 4775.) | (wave >= 4940.)])
        self.assertLess(np.min(flux[core] / trial[core]), .5)

        keep[(wave >= 4750.) & (wave <= 4770.)] = False
        np.testing.assert_array_equal(repair_balmer_continuum(wave, flux, ivar, first, keep), first)


class BoundaryUncertaintyTests(unittest.TestCase):
    def test_same_boundary_discrepancy_is_only_rejected_when_precise(self):
        continuum = np.full(25, 16.)
        flux = np.full_like(continuum, 7.)
        self.assertTrue(_boundary_disagrees(flux, np.full_like(flux, 100.), continuum))
        self.assertFalse(_boundary_disagrees(flux, np.full_like(flux, .01), continuum))


class StepRecoveryTests(unittest.TestCase):
    def test_step_screen_separates_deep_absorption_from_persistent_jump(self):
        wave = np.arange(5400., 6600., 1.5)
        ivar = np.ones_like(wave)
        flux = 100 - 75 * np.exp(-.5 * ((wave - 6000) / 7)**2)
        self.assertFalse(likely_flux_step(wave, flux, ivar, flux / 100.))

        flux[wave >= 6000] = 200.
        flux[wave < 6000] = 100.
        ivar[abs(wave - 6000) < 22] = 0.
        self.assertTrue(likely_flux_step(wave, flux, ivar, flux / 100.))

    def test_measured_boundary_requires_a_different_repeat_profile(self):
        wave = np.arange(5400., 6600., 1.5)
        loglam = np.log10(wave)
        ivar = np.ones_like(wave)
        flux = np.where(wave < 6000., 100., 200.)
        raw = (loglam, flux, ivar)
        repeat = (loglam, np.full_like(wave, 110.), ivar)
        self.assertEqual(measured_boundary_jumps(raw, [raw], 6600., []), [])
        jumps = measured_boundary_jumps(raw, [repeat], 6600., [])
        self.assertEqual(len(jumps), 1)
        self.assertLessEqual(abs(jumps[0].centre - 6000.), 2 * np.median(np.diff(wave)))
        self.assertEqual(jumps[0].lower, jumps[0].upper)


class ShortSpanTests(unittest.TestCase):
    def test_held_out_repeat_ratios_recover_the_scale_of_a_short_span(self):
        wave = np.linspace(5000., 5100., 55)
        pixels = np.arange(len(wave))
        base = np.full_like(wave, 120.)
        anchors = np.ones(len(wave), bool)
        log_ratio = .5 + .0009 * (wave - 5050.)
        noise = np.full_like(wave, .005)
        trial, _ = fit_short_span(wave, pixels, [(base, anchors, log_ratio, noise)])
        np.testing.assert_allclose(trial, base * np.exp(log_ratio), rtol=1e-12)
        second = (base / 2, anchors, log_ratio, noise)
        inconsistent, reason = fit_short_span(wave, pixels, [(base, anchors, log_ratio, noise), second])
        self.assertIsNone(inconsistent)
        self.assertIn("disagree", reason)


class FailedEdgeTests(unittest.TestCase):
    def test_failed_edge_pixels_lose_weight_without_discarding_the_spectrum(self):
        wave = np.geomspace(3600., 10300., 1001)
        flux = np.ones_like(wave)
        first = np.ones_like(wave)
        first[:3] = 1e-12
        first[-4:] = 1e-12
        with patch.object(boss_normalisation, "continuum_iterative_sigma_clip",
                          return_value=(first.copy(), {"last_spline_anchor_A": 10000.})):
            normalised, weight, _, meta = boss_normalisation.normalise_spectrum(
                wave, flux, flux, repair_blue=True, local_refine=False,
            )
        self.assertEqual(meta["unfitted_edge_pixels"], 7)
        self.assertTrue(np.all(np.isnan(normalised[weight == 0])))
        np.testing.assert_array_equal(weight[3:-4], np.ones(len(weight) - 7))
        first[500] = 1e-12
        with (patch.object(boss_normalisation, "continuum_iterative_sigma_clip",
                           return_value=(first, {"last_spline_anchor_A": 10000.})),
              self.assertRaises(boss_normalisation.InvalidContinuumError)):
            boss_normalisation.normalise_spectrum(wave, flux, flux, repair_blue=True, local_refine=False)


class WavelengthLimitTests(unittest.TestCase):
    def test_cut_preserves_native_grid_and_zero_weight_below_limit(self):
        wave = np.geomspace(3550., 5500., 1001)
        loglam = np.log10(wave)
        flux = 280. + .04 * (wave - 3600.)
        ivar = np.ones_like(wave)
        processor = SDSSSpectraProcessor.__new__(SDSSSpectraProcessor)
        processor.retry_with_and_mask = True
        processor.load_spectrum = lambda *_, **__: (loglam, flux, ivar, None, None, None)
        grid, normalised, weight, continuum = processor.process_spectrum(Path("test"))
        np.testing.assert_array_equal(grid, loglam)
        below = wave < 3600.
        self.assertTrue(np.all(weight[below] == 0))
        self.assertTrue(np.all(np.isnan(normalised[below])))
        self.assertTrue(np.all(weight[~below] > 0))
        np.testing.assert_allclose(normalised[~below], flux[~below] / continuum[~below])


if __name__ == "__main__":
    unittest.main()
