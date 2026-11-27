"""Regression checks for revised routing on archived measurements."""

import sys
import unittest
from pathlib import Path

from boss_stellar_pipelines.rv.epoch_rv_routing import route_visit, scope_na_visit, snr_warning


class EpochRVRoutingTests(unittest.TestCase):
    def setUp(self):
        self.fits = {
            family: dict(mean_rv=rv, rv_err_minus=4.0, rv_err_plus=6.0)
            for family, rv in (('full', 120.0), ('blue', 15.0), ('red', 220.0))
        }

    def test_snr_boundaries_and_missing(self):
        self.assertEqual(
            [snr_warning(snr) for snr in (9.9, 10.0, 19.9, 20.0, None, float('nan'))],
            ['strong', 'mild', 'mild', 'none', 'unassessed', 'unassessed'],
        )

    def test_na_scatter_relabel_and_local_warning(self):
        result = scope_na_visit(
            'STATIONARY_SCATTER;BROAD_POSTERIOR', 'True', 'POSTERIOR_WARNING',
            'CHAIN-FILTERED+AMBIGUOUS', 2,
        )
        self.assertTrue(result['na_stationary_scatter'])
        self.assertEqual(result['na_local_warning_reasons'], 'BROAD_POSTERIOR')
        self.assertEqual(result['na_local_posterior_method'], 'MODE-STATIONARY')
        self.assertTrue(result['na_local_mode_requires_validation'])
        self.assertTrue(result['na_joint_chain_filtered'])
        result = scope_na_visit('STATIONARY_SCATTER', 'True', 'POSTERIOR_WARNING', 'HDI', 0)
        self.assertFalse(result['na_local_posterior_warning'])
        result = scope_na_visit(None, None, None, None, None)
        self.assertIsNone(result['na_local_posterior_warning'])
        result = scope_na_visit(None, 'True', None, 'AMBIGUOUS', 0)
        self.assertEqual(result['na_local_warning_reasons'], 'POSTERIOR_WARNING_WITHOUT_REASON')
        self.assertEqual(result['na_local_posterior_method'], 'AMBIGUOUS')

    def test_retain_full_with_optional_evidence_missing(self):
        self.assertEqual(route_visit(self.fits, retain_full=True)['rv_source'], 'full')
        result = route_visit(self.fits, retain_full=True, suspect_wavelength_fault=True)
        self.assertEqual(result['status'], 'indeterminate')
        self.assertIsNone(result['rv_source'])

    def test_missing_full_recovers_independently_supported_blue(self):
        self.fits['full']['mean_rv'] = None
        self.fits['blue'].update(spectrum_quality='pass', fit_quality='pass')
        self.fits['red']['spectrum_quality'] = 'fail'
        result = route_visit(self.fits, emission=True)
        self.assertEqual(result['status'], 'usable_with_warning')
        self.assertEqual(result['rv_source'], 'blue')
        self.assertEqual(result['mean_rv'], 15.0)
        self.assertEqual(result['rv_err_plus'], 6.0)
        self.assertTrue(result['exclude_from_binary_inference_for_emission'])
        self.assertEqual(result['rejection_reasons_by_family'],
                         {'full': ['rv_unavailable'], 'red': ['spectrum_quality']})

    def test_wavelength_recovery_requires_all_three_checks(self):
        self.fits['full']['wavelength_calibration'] = 'fail'
        self.fits['red']['wavelength_calibration'] = 'fail'
        self.fits['blue'].update(spectrum_quality='pass', fit_quality='pass', na='pass', sky='pass')
        result = route_visit(self.fits, retain_full=True)
        self.assertEqual(result['status'], 'indeterminate')
        self.assertEqual(result['arm_recovery_checks_pending'], {'blue': ['repeat_stars']})
        self.fits['blue']['repeat_stars'] = 'pass'
        self.assertEqual(route_visit(self.fits)['rv_source'], 'blue')
        self.fits['blue']['sky'] = 'unreliable'
        self.assertIsNone(route_visit(self.fits)['rv_source'])


if __name__ == '__main__':
    unittest.main()
