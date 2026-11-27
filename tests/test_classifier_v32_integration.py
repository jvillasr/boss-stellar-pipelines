"""Verify that stellar and wavelength failures determine the selected RV."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


from boss_stellar_pipelines.rv.build_epoch_outlier_classifier_v32 import classify_visit
from boss_stellar_pipelines.rv.classifier_v32_spectrum_quality import (
    EFFECTIVE_SNR_FAILURE, RAW_PIXEL_FAILURE, inspect_fitted_windows, inspect_saved_spectrum, window_effective_snr,
)


def visit(**updates):
    values = {
        'epoch': 'spec-1-2-target', 'SDSS_ID': 'target', 'field': 1, 'mjd': 2,
        'measurement_validity_label': 'valid', 'measurement_usable': True,
        'measurement_validity_primary_reason': 'valid_measurement', 'measurement_validity_reasons': '',
        'measurement_hard_failure_reasons': '', 'measurement_warning_reasons': '',
        'target_rv_use': 'not_triggered', 'target_rv_reason': 'no_strong_blue_red_disagreement',
    }
    for family in ('full', 'blue', 'red'):
        values[f'{family}_minato_rv'] = 19.4
        values[f'{family}_minato_rv_err'] = 13.5
        values[f'{family}_minato_rv_err_minus'] = 14.5
        values[f'{family}_minato_rv_err_plus'] = 12.7
        values[f'field_withhold_{family}'] = False
        for check in ('coverage', 'rv_uncertainty', 'posterior', 'rv_boundary'):
            values[f'{family}_failed_{check}'] = False
    values.update({f'snr_{band}': 25. for band in 'ugriz'})
    return SimpleNamespace(**(values | updates))


class IntegratedClassifierTests(unittest.TestCase):
    def test_fitted_line_median_alone_rejects_arm_and_full(self):
        # An even number of alternating steps has scatter 1.4826 * amplitude / sqrt(2).
        wave = np.arange(5850., 6810.)
        flux = np.ones_like(wave)
        use = np.zeros_like(wave)
        for start, amplitude in [(5870., .02), (6660., .40), (6720., .01)]:
            region = (wave >= start) & (wave < start + 9.)
            flux[region] += amplitude * (np.arange(9) % 2)
            use[region] = True
        spectrum = {'wavelength_air': wave, 'flux': flux, 'ivar': use.astype(float)}
        fit = SimpleNamespace(lines_used='[5876, 6678]', minato_rv=0.)
        with patch('boss_stellar_pipelines.rv.classifier_v32_spectrum_quality.load_normalised_spectrum_hdf5', return_value=spectrum):
            native = inspect_saved_spectrum('spec-1-2-target', {'red': fit}, Path('.'), None)
        red = native['red']
        self.assertEqual(red['measurable_snr_lines'], 1)
        self.assertAlmostEqual(red['fitted_line_median_effective_snr'], np.sqrt(2) / (1.4826 * .40))
        decision = classify_visit(visit(snr_r=30.), {}, native_quality=native)
        self.assertEqual(decision['rejection_reasons_by_family']['red'], ['spectrum_quality', EFFECTIVE_SNR_FAILURE])
        self.assertEqual(decision['rejection_reasons_by_family']['full'], ['red_arm_failed'])
        self.assertEqual(decision['red_fitted_line_median_effective_snr'], red['fitted_line_median_effective_snr'])

        # Make the fitted line quiet and the separate continuum noisy.
        flux[(wave >= 6660.) & (wave < 6669.)] = 1 + .02 * (np.arange(9) % 2)
        flux[(wave >= 6720.) & (wave < 6729.)] = 1 + .40 * (np.arange(9) % 2)
        with patch('boss_stellar_pipelines.rv.classifier_v32_spectrum_quality.load_normalised_spectrum_hdf5', return_value=spectrum):
            quiet = inspect_saved_spectrum('spec-1-2-target', {'red': fit}, Path('.'), None)
        self.assertGreater(quiet['red']['fitted_line_median_effective_snr'], 5.)
        self.assertEqual(classify_visit(visit(), {}, native_quality=quiet)['rv_source'], 'full')

    def test_effective_snr_floor_boundary_and_unmeasurable_windows(self):
        wave = np.arange(6658., 6700.)
        spectrum = {'wavelength_air': wave, 'flux': np.ones_like(wave), 'ivar': np.ones_like(wave)}
        fit = SimpleNamespace(lines_used='[6678]', minato_rv=0.)
        with patch('boss_stellar_pipelines.rv.classifier_v32_spectrum_quality.load_normalised_spectrum_hdf5', return_value=spectrum):
            for median in (4.999, 5., 5.001):
                with self.subTest(median=median), patch('boss_stellar_pipelines.rv.classifier_v32_spectrum_quality.fitted_line_effective_snr',
                                                         return_value=(median, 1)):
                    native = inspect_saved_spectrum('spec-1-2-target', {'red': fit}, Path('.'), None)
                    self.assertEqual(native['red']['state'] == 'fail', median < 5)
            flat = inspect_saved_spectrum('spec-1-2-target', {'red': fit}, Path('.'), None)['red']
        self.assertIsNone(flat['fitted_line_median_effective_snr'])
        self.assertEqual(flat['measurable_snr_lines'], 0)
        self.assertNotEqual(flat['state'], 'fail')
        # Nine weighted pixels spanning a wavelength gap only give seven adjacent pairs.
        wave = np.r_[np.arange(6660., 6665.), np.arange(6671., 6675.)]
        pairs, snr = window_effective_snr(wave, np.arange(9.), np.ones(9, dtype=bool),
                                          6658., 6698., np.median(np.diff(np.log(wave))))
        self.assertEqual(pairs, 7)
        self.assertTrue(np.isnan(snr))

    def test_band_snr_alone_rejects_only_its_arm_and_withholds_full(self):
        assessments = {'families': {arm: {'spectrum_quality': 'pass', 'fit_quality': 'pass'}
                                    for arm in ('blue', 'red')}}
        for band, affected, surviving in [('g', 'blue', 'red'), ('r', 'red', 'blue')]:
            with self.subTest(arm=affected):
                row = visit(**{f'snr_{band}': 4.971868})
                result = classify_visit(row, {}, assessments)
                self.assertEqual(result['rv_source'], surviving)
                self.assertEqual(result['rejection_reasons_by_family'], {
                    'full': [f'{affected}_arm_failed'], affected: ['spectrum_quality', 'band_snr_below_5'],
                })
                self.assertEqual(result[f'snr_{band}'], 4.971868)
        both = classify_visit(visit(snr_g=0., snr_r=4.99), {})
        self.assertEqual(both['status'], 'non_usable')
        self.assertIsNone(both['rv_source'])
        for measured in (5., 5.01, None, np.nan, np.inf):
            with self.subTest(measured=measured):
                result = classify_visit(visit(snr_g=measured, snr_r=measured), {})
                self.assertEqual(result['rv_source'], 'full')

    def test_stellar_fit_failure_is_actionable_without_wavelength_fault(self):
        reason = 'severe_full_rv_uncertainty_pathology'
        row = visit(measurement_usable=False, measurement_validity_label='secure_spurious_epoch',
                    measurement_validity_primary_reason=reason, measurement_validity_reasons=reason,
                    measurement_hard_failure_reasons=reason, blue_failed_rv_uncertainty=True,
                    red_failed_rv_uncertainty=True, snr_g=.6, snr_r=2.9)
        result = classify_visit(row, {})
        self.assertEqual(result['status'], 'non_usable')
        self.assertTrue(result['full_rv_withheld'])
        self.assertIsNone(result['rv_source'])
        self.assertEqual(result['wavelength_withheld_arms'], [])
        self.assertEqual(result['snr_warnings_by_band']['g'], 'strong')
        self.assertIn('rv_uncertainty', result['rejection_reasons_by_family']['full'])
        for arm in ('blue', 'red'):
            self.assertIn('rv_uncertainty', result['rejection_reasons_by_family'][arm])

    def test_both_arm_failures_withhold_an_otherwise_usable_full_fit(self):
        result = classify_visit(visit(blue_failed_rv_uncertainty=True, red_failed_rv_uncertainty=True), {})
        self.assertTrue(result['v31_local_use_full_rv'])
        self.assertEqual(result['status'], 'non_usable')
        self.assertIsNone(result['rv_source'])
        self.assertEqual(result['rejection_reasons_by_family']['full'], ['blue_arm_failed', 'red_arm_failed'])

    def test_one_arm_failure_requires_support_for_the_other_arm(self):
        row = visit(red_failed_coverage=True)
        result = classify_visit(row, {})
        self.assertEqual(result['status'], 'indeterminate')
        self.assertIsNone(result['rv_source'])
        self.assertEqual(result['rejection_reasons_by_family'], {
            'full': ['red_arm_failed'], 'red': ['spectrum_quality'],
        })

        checks = {'families': {'blue': {'fit_quality': 'pass', 'spectrum_quality': 'pass'}}}
        result = classify_visit(row, {}, checks)
        self.assertEqual(result['rv_source'], 'blue')
        self.assertEqual(result['status'], 'usable_with_warning')

    def test_native_spectrum_flags_reject_the_saved_fit_without_review(self):
        fit = SimpleNamespace(lines_used='[9015, 9546]', minato_rv=481.5)
        wave = np.arange(8990., 9577.)
        gap = (wave >= 9556.) & (wave <= 9566.)
        spike = wave == 9011.
        native = inspect_fitted_windows(fit, wave, ~gap, spike)
        self.assertEqual(native['weighted_spike_air_angstrom'], {'9015': [9011.]})
        self.assertIn('9546', native['missing_core_air_angstrom'])
        result = classify_visit(visit(blue_failed_rv_uncertainty=True), {}, native_quality={'red': native})
        self.assertEqual(result['status'], 'non_usable')
        self.assertIsNone(result['rv_source'])
        self.assertFalse(result['independent_assessment_used'])
        self.assertEqual(result['rejection_reasons_by_family']['red'], ['spectrum_quality', RAW_PIXEL_FAILURE])

        for usable in (~(gap | spike), np.ones_like(gap)):
            with self.subTest(usable_count=usable.sum()):
                self.assertEqual(inspect_fitted_windows(fit, wave, usable, spike)['state'], 'no_failure_detected')

    def test_low_snr_with_either_fitted_pixel_defect_rejects_the_arm(self):
        fit = SimpleNamespace(lines_used='[9015, 9546]', minato_rv=0.)
        wave = np.arange(8990., 9577.)
        spike = wave == 9011.
        gap = (wave >= 9545.) & (wave <= 9546.)
        clear = np.zeros_like(gap)
        for bad_pixels, spikes, reason in (
            (clear, spike, 'low_snr_and_weighted_raw_spike'),
            (gap, clear, 'low_snr_and_missing_line_core'),
        ):
            for snr in (5., 9.99, 10., 20., np.nan, None):
                with self.subTest(reason=reason, snr=snr):
                    native = inspect_fitted_windows(fit, wave, ~bad_pixels, spikes, arm_snr=snr)
                    expect_failure = snr in (5., 9.99)
                    self.assertEqual(native['rejection_reasons'], [reason] if expect_failure else [])
                    row = visit(red_minato_rv_err_minus=49., snr_r=snr)
                    result = classify_visit(row, {}, native_quality={'red': native})
                    self.assertEqual(result['full_rv_withheld'], expect_failure)
        both = inspect_fitted_windows(fit, wave, ~gap, spike, arm_snr=5.)
        self.assertEqual(both['rejection_reasons'], [
            RAW_PIXEL_FAILURE, 'low_snr_and_weighted_raw_spike', 'low_snr_and_missing_line_core',
        ])
        for bad_pixels in (clear, spike, wave == 9546.):
            with self.subTest(ignored_pixels=np.flatnonzero(bad_pixels)):
                ignored = inspect_fitted_windows(fit, wave, ~bad_pixels, spike & bad_pixels, arm_snr=5.)
                self.assertEqual(ignored['state'], 'no_failure_detected')

    def test_low_snr_missing_core_is_observable_without_the_reduced_file(self):
        fit = SimpleNamespace(lines_used='[9015]', minato_rv=0.)
        wave = np.arange(8990., 9041.)
        usable = (wave < 9014.) | (wave > 9015.)
        spectrum = {'wavelength_air': wave, 'flux': np.ones_like(wave), 'ivar': usable.astype(float)}
        with patch('boss_stellar_pipelines.rv.classifier_v32_spectrum_quality.load_normalised_spectrum_hdf5', return_value=spectrum):
            native = inspect_saved_spectrum('spec-1-2-target', {'blue': fit, 'red': fit}, Path('.'), None,
                                            snr_by_arm={'blue': 4., 'red': 27.})
        self.assertEqual(native['blue']['rejection_reasons'], ['low_snr_and_missing_line_core'])
        self.assertEqual(native['blue']['state'], 'fail')
        self.assertEqual(native['red']['state'], 'unassessed')
        self.assertEqual(native['red']['spike_check_unavailable'], 'missing_reduced_spectrum')

    def test_indeterminate_full_fit_cannot_be_restored_by_no_wavelength_fault(self):
        row = visit(measurement_usable=False, measurement_validity_label='indeterminate_measurement',
                    measurement_validity_primary_reason='unresolved_strong_internal_family_disagreement')
        result = classify_visit(row, {})
        self.assertEqual(result['status'], 'indeterminate')
        self.assertTrue(result['full_rv_withheld'])
        self.assertFalse(result['use_for_rv_variability'])

    def test_selects_blue_when_independent_support_is_available(self):
        row = visit(measurement_usable=False, measurement_validity_label='indeterminate_measurement',
                    red_failed_rv_uncertainty=True)
        checks = {'families': {'full': {'fit_quality': 'fail'},
                               'blue': {'fit_quality': 'pass', 'spectrum_quality': 'pass'}}}
        self.assertIsNone(classify_visit(row, {})['rv_source'])
        result = classify_visit(row, {}, checks)
        self.assertEqual(result['status'], 'usable_with_warning')
        self.assertEqual(result['rv_source'], 'blue')
        self.assertTrue(result['full_rv_withheld'])
        self.assertEqual(result['rv_err_minus'], 14.5)

    def test_field_flags_survive_the_stellar_quality_stage(self):
        row = visit(field_withhold_full=True, field_withhold_red=True)
        result = classify_visit(row, {})
        self.assertEqual(result['wavelength_withheld_arms'], ['red'])
        self.assertEqual(result['rejection_reasons_by_family'], {
            'full': ['wavelength_calibration', 'red_arm_failed'], 'red': ['wavelength_calibration'],
        })
        self.assertIsNone(result['rv_source'])
        full_from_blue = classify_visit(visit(field_withhold_red=True, full_lines_used='["4471"]'), {})
        self.assertTrue(full_from_blue['full_rv_withheld'])
        self.assertIsNone(full_from_blue['rv_source'])

        checks = {'families': {'blue': {'fit_quality': 'pass', 'spectrum_quality': 'pass',
                                        'na': 'pass', 'sky': 'pass'}}}
        self.assertIsNone(classify_visit(row, {}, checks)['rv_source'])
        checks['families']['blue']['repeat_stars'] = 'pass'
        self.assertEqual(classify_visit(row, {}, checks)['rv_source'], 'blue')

    @staticmethod
    def wavelength(blue=('no_corroborated_shift', 'not_applicable'), red=('no_corroborated_shift', 'not_applicable')):
        return {'arms': {arm: {'calibration': c, 'recovery': r} for arm, (c, r) in (('blue', blue), ('red', red))}}

    def test_clean_surviving_arm_is_selected_only_with_the_option(self):
        row = visit(red_failed_coverage=True)
        self.assertEqual(classify_visit(row, self.wavelength())['status'], 'indeterminate')
        self.assertNotIn('arms_passed_automatically', classify_visit(row, self.wavelength()))
        result = classify_visit(row, self.wavelength(), accept_clean_arms=True)
        self.assertEqual(result['status'], 'usable_with_warning')
        self.assertEqual(result['rv_source'], 'blue')
        self.assertIn('using_surviving_arm', result['warnings'])
        self.assertEqual(result['arms_passed_automatically'], ['blue'])
        self.assertEqual(result['family_outcomes'], {'full': 'fail', 'blue': 'pass', 'red': 'fail'})
        self.assertEqual(result['rv_err_minus'], 14.5)

    def test_regional_shift_keeps_the_surviving_arm_unassessed(self):
        row = visit(blue_failed_rv_uncertainty=True)
        result = classify_visit(row, self.wavelength(red=('regional_shift_supported', 'indeterminate')),
                                accept_clean_arms=True)
        self.assertEqual(result['status'], 'indeterminate')
        self.assertEqual(result['family_outcomes']['red'], 'unassessed')
        self.assertEqual(result['arms_passed_automatically'], [])

    def test_field_fault_in_the_other_arm_still_needs_recovery_checks(self):
        row = visit(field_withhold_full=True, field_withhold_red=True)
        for recovery in ('indeterminate', 'not_applicable'):
            result = classify_visit(row, self.wavelength(blue=('no_corroborated_shift', recovery),
                                                         red=('fault_supported', 'compromised')),
                                    accept_clean_arms=True)
            self.assertIsNone(result['rv_source'])
            self.assertEqual(result['status'], 'indeterminate')

    def test_two_clean_arms_do_not_choose_after_a_full_failure(self):
        checks = {'families': {'full': {'fit_quality': 'fail'}}}
        result = classify_visit(visit(), self.wavelength(), checks, accept_clean_arms=True)
        self.assertEqual(result['family_outcomes'], {'full': 'fail', 'blue': 'pass', 'red': 'pass'})
        self.assertIsNone(result['rv_source'])
        self.assertEqual(result['status'], 'indeterminate')

    def test_clean_arms_leave_a_usable_full_rv_and_reviewed_states_unchanged(self):
        result = classify_visit(visit(), self.wavelength(), accept_clean_arms=True)
        self.assertEqual((result['rv_source'], result['status']), ('full', 'usable'))
        reviewed = {'families': {'blue': {'fit_quality': 'unreliable'}}}
        result = classify_visit(visit(red_failed_coverage=True), self.wavelength(), reviewed, accept_clean_arms=True)
        self.assertIsNone(result['rv_source'])
        self.assertEqual(result['status'], 'indeterminate')

    def test_inherited_usable_full_is_retained(self):
        result = classify_visit(visit(snr_u=3.), {})
        self.assertEqual(result['rv_source'], 'full')
        self.assertEqual(result['status'], 'usable')
        self.assertEqual(result['snr_warnings_by_band']['u'], 'strong')


if __name__ == '__main__':
    unittest.main()
