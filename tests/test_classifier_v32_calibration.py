"""Regression tests for independent v3.2 wavelength evidence."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from boss_stellar_pipelines.rv.classifier_v32_calibration import (
    C_KMS, NA_LINES_AIR, assess_na_warning_trial, calibration_checks,
    measure_sky, na_change, na_profile_support, pair_rvs, peer_evidence, target_rv_use,
)
from boss_stellar_pipelines.rv.classifier_v32_field import field_rv_evidence, rank_field_references, scope_counts
from boss_stellar_pipelines.rv.check_saved_calibration_v32 import apply_field_rejections, evaluate_visit, read_sdss


class CalibrationTests(unittest.TestCase):
    def test_target_withholding_is_independent_of_sky_and_field(self):
        velocities = {1: (0., 0., 0.), 2: (120., 0., 100.)}
        fits = pd.DataFrame([
            dict(SDSS_ID='target', field=1, mjd=date, family=family, epoch=f'spec-1-{date}-target',
                 minato_rv=rv, minato_rv_err=5., minato_rv_err_minus=10., minato_rv_err_plus=10.,
                 posterior_method='HDI', lines_used='[4471]' if family == 'blue' else '[6678]',
                 na_warning_reasons='', na_posterior_warning=False, na_quality_flag='CLEAN',
                 na_chains_rejected=0)
            for date, rvs in velocities.items()
            for family, rv in zip(('blue', 'red', 'na'), rvs)
        ])
        wave = np.arange(5877.3, 5910., 1.35)
        pixels = {}
        for date, (_, _, rv) in velocities.items():
            centres = np.asarray(NA_LINES_AIR) * (1 + rv / C_KMS)
            lines = np.exp(-.5 * ((wave[:, None] - centres) / 1.25)**2)
            pixels[f'spec-1-{date}-target'] = (wave, 1 - lines @ [.35, .25], np.full(len(wave), 10_000.))
        sdss = read_sdss([], [1])
        oxygen = {line: dict(arm=arm, reference_kind='atomic_line', state='zero_compatible',
                             air_angstrom=wave, eligible_projections=10)
                  for line, arm, wave in [('oi5577', 'blue', 5577.), ('oi6300', 'red', 6300.),
                                          ('oi6364', 'red', 6364.)]}
        with patch('boss_stellar_pipelines.rv.check_saved_calibration_v32.read_na_pixels', side_effect=lambda _, epoch: pixels[epoch]):
            for sky in ({}, {(1, 1): oxygen, (1, 2): oxygen}):
                with self.subTest(sky_available=bool(sky)):
                    result, _ = evaluate_visit(fits, sdss, sky, 'target', 1, 2, None, 3., .9)
                    self.assertEqual(result['target_rv_use']['state'], 'withhold')
                    self.assertEqual(result['target_rv_use']['reference_mjd'], 1)
                    self.assertEqual(result['full_calibration'], 'no_corroborated_shift')
                    self.assertEqual(result['arms']['red']['recovery'], 'indeterminate')
            shifted = dict(oxygen['oi5577'], state='positive')
            no_reference, _ = evaluate_visit(
                fits, sdss, {(1, 1): {'oi5577': shifted}}, 'target', 1, 2, None, 3., .9)
            self.assertEqual(no_reference['target_rv_use']['state'], 'unassessed')
            self.assertIsNone(no_reference['target_rv_use']['reference_mjd'])
            comparison, _ = evaluate_visit(fits, sdss, {}, 'target', 1, 1, None, 3., .9)
            self.assertEqual(comparison['target_rv_use']['state'], 'not_triggered')

            # Quiet oxygen on both dates. Swapping the assessed date must not turn
            # the faulty visit into a reference, including via its XCSAO velocity.
            sky = {(1, date): oxygen for date in velocities}
            xcsao = pd.DataFrame([dict(SDSS_ID='target', field=1, mjd=date, rv=rv[0], error=3.)
                                  for date, rv in velocities.items()])
            clean, _ = evaluate_visit(fits, xcsao, sky, 'target', 1, 1, None, 3., .9)
            self.assertIsNone(clean['reference_mjd'])
            excluded = clean['field_rv']['references'][0]['excluded_stellar_visits']
            self.assertEqual(excluded['target']['reason'], 'blue_red_disagreement_with_na_shift')

            # A coherent stellar shift on the same night remains a field reference.
            binary = fits.assign(SDSS_ID='binary')
            binary.loc[binary.family.isin(('blue', 'red')) & binary.mjd.eq(2), 'minato_rv'] = 120.
            binary.loc[binary.family.eq('na'), 'minato_rv'] = 0.
            all_fits = pd.concat([fits, binary], ignore_index=True)
            sdss_pairs = pd.concat([xcsao, xcsao.assign(SDSS_ID='binary')], ignore_index=True)
            partial, pairs = evaluate_visit(all_fits, sdss_pairs, sky, 'observer', 1, 1, None, 3., .9,
                                            allow_unfitted_visit=True)
            self.assertEqual(partial['reference_mjd'], 2)
            self.assertEqual(partial['field_rv']['references'][0]['repeat_counts'], dict(blue=1, red=1))
            self.assertEqual(set(pairs.peer_id), {'binary'})
            self.assertIn('sdss', set(pairs.family))

    def test_target_withholding_requires_na_to_isolate_blue(self):
        gap = dict(delta_kms=120., scale_kms=5.)
        blue = dict(delta_kms=120., scale_kms=7.)
        red = dict(delta_kms=0., scale_kms=7.)
        na = dict(state='positive', delta_kms=100., scale_kms=15.)
        self.assertEqual(target_rv_use(gap, blue, blue, na, 3.)['state'], 'not_triggered')
        self.assertEqual(target_rv_use(gap, blue, red, dict(na, requires_sky_and_peers=True), 3.)['state'],
                         'unassessed')
        self.assertEqual(target_rv_use(gap, blue, red, dict(na, state='negative', delta_kms=-100.), 3.)['state'],
                         'not_triggered')

    def test_corroborated_fault_in_both_arms_rejects_all_visits_on_the_field_night(self):
        velocities = {1: 0., 2: 150.}
        fits = pd.DataFrame([
            dict(SDSS_ID=star, field=1, mjd=date, family=family, epoch=f'spec-1-{date}-{star}',
                 minato_rv=rv, minato_rv_err=5., minato_rv_err_minus=5., minato_rv_err_plus=5.,
                 posterior_method='HDI', lines_used='[4471, 6678]',
                 na_warning_reasons='', na_posterior_warning=False, na_quality_flag='CLEAN',
                 na_chains_rejected=0)
            for star in ('target', 'peer1', 'peer2')
            for date, rv in velocities.items()
            for family in ('full', 'blue', 'red', 'na')
        ])
        single_visit = fits.loc[fits.SDSS_ID.eq('target') & fits.mjd.eq(2) & fits.family.eq('full')]
        fits = pd.concat([fits, single_visit.assign(SDSS_ID='single', epoch='spec-1-2-single')])
        wave = np.arange(5877.3, 5910., 1.35)
        pixels = {}
        for date, rv in velocities.items():
            centres = np.asarray(NA_LINES_AIR) * (1 + rv / C_KMS)
            lines = np.exp(-.5 * ((wave[:, None] - centres) / 1.25)**2)
            pixels[f'spec-1-{date}-target'] = (wave, 1 - lines @ [.35, .25], np.full(len(wave), 10_000.))
        reference = {
            line: dict(arm=arm, reference_kind='atomic_line', state='zero_compatible',
                       air_angstrom=wavelength, eligible_projections=10, delta_kms=0., scale_kms=5.)
            for line, arm, wavelength in [
                ('oi5577', 'blue', 5577.), ('oi6300', 'red', 6300.), ('oi6364', 'red', 6364.),
            ]
        }
        shifted = {line: dict(info, state='positive', delta_kms=150.) for line, info in reference.items()}
        sdss = read_sdss([], [1])
        with patch('boss_stellar_pipelines.rv.check_saved_calibration_v32.read_na_pixels', side_effect=lambda _, epoch: pixels[epoch]):
            result, _ = evaluate_visit(fits, sdss, {(1, 1): reference, (1, 2): shifted}, 'target', 1, 2, None, 3., .9)
            self.assertEqual(result['target_rv_use']['state'], 'withhold')
            self.assertEqual(result['target_rv_use']['reason'], 'corroborated_wavelength_fault_both_arms')
            self.assertEqual(result['target_rv_use']['blue_minus_red']['delta_kms'], 0.)
            self.assertEqual(result['full_calibration'], 'fault_supported')
            self.assertEqual(result['field_rejection'], 'rejected')
            single, _ = evaluate_visit(fits, sdss, {(1, 1): reference, (1, 2): shifted}, 'single', 1, 2, None, 3., .9)
            self.assertEqual(single['reference_mjd'], 1)
            self.assertEqual(single['na']['change']['state'], 'unassessed')
            self.assertIsNone(single['target_rv_use']['reference_mjd'])
            clean, _ = evaluate_visit(fits, sdss, {(1, 1): reference, (1, 2): shifted}, 'target', 1, 1, None, 3., .9)
            fields, decisions = apply_field_rejections(fits, [single, clean, result])
            self.assertEqual(fields.to_dict('records'), [{'field': 1, 'mjd': 2}])
            self.assertEqual(single['target_rv_use']['state'], 'withhold')
            self.assertEqual(clean['target_rv_use']['state'], 'not_triggered')
            withheld = decisions.loc[decisions.target_rv_use.eq('withhold')]
            self.assertEqual(set(withheld.SDSS_ID), {'target', 'single', 'peer1', 'peer2'})
            self.assertTrue(withheld.mjd.eq(2).all())
            self.assertFalse(decisions.duplicated(['SDSS_ID', 'field', 'mjd']).any())
            shifted['oi5577'] = reference['oi5577']
            red_only, _ = evaluate_visit(fits, sdss, {(1, 1): reference, (1, 2): shifted}, 'target', 1, 2, None, 3., .9)
            self.assertEqual(red_only['arms']['red']['calibration'], 'fault_supported')
            self.assertEqual(red_only['target_rv_use']['state'], 'not_triggered')
            fields, _ = apply_field_rejections(fits, [red_only])
            self.assertTrue(fields.empty)

    def test_target_withholding_accepts_different_blue_and_na_shift_sizes(self):
        gap = dict(delta_kms=-540., scale_kms=14.)
        blue = dict(delta_kms=-541., scale_kms=15.)
        red = dict(delta_kms=-3., scale_kms=14.)
        na = dict(state='negative', delta_kms=-83., scale_kms=14.)
        self.assertEqual(target_rv_use(gap, blue, red, na, 3.)['state'], 'withhold')

    def test_field_arm_withholding_applies_to_unmatched_stars_and_full_fits_using_that_arm(self):
        fits = pd.DataFrame([
            ('target', 1, 2, 'full', '[4471, 6678]'),
            ('unmatched', 1, 2, 'full', '[6678]'),
            ('blue_only', 1, 2, 'full', '[4471]'),
            ('unmatched', 2, 2, 'full', '[6678]'),
        ], columns=['SDSS_ID', 'field', 'mjd', 'family', 'lines_used'])
        results = [dict(SDSS_ID='target', field=1, mjd=2, field_rejection='unassessed',
                        field_withheld_arms=['red'], target_rv_use=dict(state='not_triggered', reason='fixture'))]
        fields, decisions = apply_field_rejections(fits, results)
        self.assertTrue(fields.empty)
        decisions = decisions.set_index('SDSS_ID')
        self.assertEqual(set(decisions.index), {'target', 'unmatched', 'blue_only'})
        self.assertTrue(decisions.field_withhold_red.all())
        self.assertFalse(decisions.field_withhold_blue.any())
        self.assertEqual(decisions.field_withhold_full.to_dict(),
                         {'target': True, 'unmatched': True, 'blue_only': False})
        self.assertEqual(decisions.at['target', 'target_rv_use'], 'not_triggered')

    def test_field_history_rejects_shifted_reference_and_finds_blue_subset(self):
        dates = (1, 2, 3, 4)
        stars = [str(i) for i in range(30)] + ['target']
        visits = []
        metadata = []
        for i, star in enumerate(stars):
            current_epoch = f'spec-1-4-{star}'
            metadata.append(dict(SDSS_ID=star, mjd=4, rv=0., error=2.,
                                 SPEC_FILE=f'{current_epoch}.fits', MJD_LIST='4',
                                 FIBERID_LIST=str(2 * i if star != 'target' else 55),
                                 snr_g=10., snr_r=15.))
            for date in dates:
                for family in ('blue', 'red'):
                    offset = 80. if date == 3 else 0.
                    if date == 4 and family == 'blue' and i >= 24:
                        offset = -200.
                    visits.append(dict(SDSS_ID=star, mjd=date, family=family,
                                       epoch=f'spec-1-{date}-{star}', minato_rv=offset,
                                       minato_rv_err=2.))
        stellar = pd.DataFrame(visits)
        sdss = pd.DataFrame(metadata)
        sky = {}
        for date in dates:
            state = 'positive' if date == 3 else 'zero_compatible'
            sky[1, date] = {name: dict(arm=arm, state=state, reference_kind='atomic_line',
                                      delta_kms=80. if date == 3 else 0., scale_kms=2.)
                            for name, arm in (('oi5577', 'blue'), ('oi6300', 'red'), ('oi6364', 'red'))}
        result = field_rv_evidence(stellar, sdss, sky, 'target', 1, 4, 1, 3., .9)
        references = {ref['reference_mjd']: ref for ref in result['references']}
        self.assertFalse(references[3]['eligible'])
        self.assertEqual(references[1]['channels']['blue']['state'], 'no_broad_shift')
        blue = result['arm_subsets']['blue']
        self.assertEqual(blue['reference_mjds'], [1, 2])
        self.assertEqual(blue['state'], 'subset_candidate')
        run = blue['runs'][0]
        self.assertEqual((run['stars_in_run'], run['witnesses'], run['inconclusive']), (6, 24, 0))
        self.assertTrue(run['target_in_span_and_moves'])
        self.assertNotIn('target', run['peer_ids_in_run'])
        self.assertEqual(result['arm_subsets']['red']['state'], 'no_subset_candidate')

    def test_field_reference_prioritises_fibre_coverage_and_uses_mjd_only_for_exact_ties(self):
        field, now = 1, 100
        visits, metadata = [], []
        dates = {80: (1, 2, 3, 4), 99: (1, 2, 5, 6, 7), 100: range(1, 8), 101: (1, 2, 3, 4)}
        for date, ids in dates.items():
            for number in ids:
                star = str(number)
                epoch = f'spec-1-{date}-{star}'
                fibre = 100 + number if number in (3, 4) else number
                metadata.append(dict(SDSS_ID=star, mjd=date, SPEC_FILE=f'{epoch}.fits',
                                     MJD_LIST=f'{date} {date}', FIBERID_LIST=f'{fibre} {fibre}'))
                for arm in ('blue', 'red'):
                    visits.append(dict(SDSS_ID=star, mjd=date, family=arm, epoch=epoch,
                                       minato_rv=float(date * number), minato_rv_err=2.))
        stellar, sdss = pd.DataFrame(visits), pd.DataFrame(metadata)
        oxygen = {line: dict(arm=arm, state='zero_compatible', reference_kind='atomic_line')
                  for line, arm in [('oi5577', 'blue'), ('oi6300', 'red'), ('oi6364', 'red')]}
        sky = {(field, date): oxygen for date in dates}
        ranked = rank_field_references(stellar, sdss, sky, field, now, 3.)
        self.assertEqual([row['reference_mjd'] for row in ranked], [80, 101, 99])
        self.assertEqual([row['shared_fibre_ranges'] for row in ranked], [2, 2, 1])
        self.assertEqual([row['coverage_rank'] for row in ranked], [1, 2, 3])
        reversed_rvs = stellar.assign(minato_rv=-3 * stellar.minato_rv)
        self.assertEqual(rank_field_references(reversed_rvs, sdss, sky, field, now, 3.), ranked)
        no_fibres = rank_field_references(stellar, read_sdss([], [field]), sky, field, now, 3.)
        self.assertEqual(no_fibres[0]['reference_mjd'], 99)

    def test_field_scope_counts_keep_poorly_measured_stars_in_denominator(self):
        pairs = pd.DataFrame({'delta_kms': [100., 0., 0., -100.], 'error_kms': [5., 5., 50., 5.]})
        self.assertEqual(scope_counts(pairs, 1, 3., 100.),
                         {'movers': 1, 'opposite': 1, 'witnesses': 2, 'inconclusive': 1})

    def test_na_needs_two_absorption_components_at_the_saved_rv(self):
        wave = np.arange(5882.2, 5905., 1.0)
        rv = 180.
        centres = np.asarray(NA_LINES_AIR) * (1 + rv / C_KMS)
        templates = np.exp(-0.5 * ((wave[:, None] - centres) / 1.25) ** 2)
        ivar = np.full(len(wave), 10_000.)
        flux = 1 - templates @ np.array([.35, .25])
        self.assertEqual(na_profile_support(wave, flux, ivar, rv, 3.)['profile_state'], 'supported')
        self.assertEqual(na_profile_support(wave, 1 - .35 * templates[:, 0], ivar, rv, 3.)['profile_state'],
                         'unreliable')
        self.assertEqual(na_profile_support(wave[:2], flux[:2], ivar[:2], rv, 3.)['profile_state'],
                         'insufficient_coverage')

    def test_sky_boundary_and_weak_peaks_do_not_supply_a_shift(self):
        row = dict(line_id='oi5577', arm='blue', reference_kind='atomic_line',
                   air_reference_angstrom=5577.34, file_load_status='ok', vacuum_header=True,
                   sky_fit_status='ok', search_boundary=False, wavelength_residual_kms=1.,
                   wavelength_uncertainty_kms=2., sky_amplitude_snr=20.)
        sky = pd.DataFrame([
            dict(row, spectrum_name='valid'),
            dict(row, spectrum_name='boundary', search_boundary=True, wavelength_residual_kms=500.),
            dict(row, spectrum_name='weak', sky_amplitude_snr=2., wavelength_residual_kms=500.),
        ])
        result = measure_sky(sky, 3.)['oi5577']
        self.assertEqual((result['eligible_projections'], result['state']), (1, 'zero_compatible'))

    def test_wider_na_check_can_use_continuum_outside_the_old_edges(self):
        wave = np.arange(5877.3, 5910., 1.35)
        ivar = np.full(len(wave), 10_000.)
        old_window = (wave > 5882) & (wave < 5905)
        for rv in (-310., 400.):
            with self.subTest(rv=rv):
                centres = np.asarray(NA_LINES_AIR) * (1 + rv / C_KMS)
                templates = np.exp(-0.5 * ((wave[:, None] - centres) / 1.25) ** 2)
                flux = 1 - templates @ np.array([.35, .25])
                self.assertEqual(na_profile_support(wave, flux, ivar, rv, 3.)['profile_state'],
                                 'supported')
                self.assertEqual(na_profile_support(wave[old_window], flux[old_window],
                                                    ivar[old_window], rv, 3.)['profile_state'],
                                 'insufficient_coverage')

    def test_repeats_exclude_target_and_ambiguous_duplicate(self):
        visits = pd.DataFrame([
            ('target', 1, 0., 1.), ('target', 2, 100., 1.),
            ('ambiguous', 1, 0., 1.), ('ambiguous', 1, 40., 1.), ('ambiguous', 2, 100., 1.),
            ('peer', 1, 4., 3.), ('peer', 2, 104., 4.),
        ], columns=['SDSS_ID', 'mjd', 'rv', 'error'])
        pairs = pair_rvs(visits, 2, 1, 'target')
        self.assertEqual(pairs[['SDSS_ID', 'delta_kms', 'error_kms']].iloc[0].tolist(),
                         ['peer', 100., 5.])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(peer_evidence(pairs, 3., .9)['state'], 'unassessed')

    def test_peer_coverage_requires_both_of_two_peers(self):
        pairs = pd.DataFrame({'delta_kms': [250., 4.], 'error_kms': [5., 5.]})
        self.assertEqual(peer_evidence(pairs, 3., .9)['state'], 'no_broad_shift')
        pairs.loc[1, 'delta_kms'] = 200.
        self.assertEqual(peer_evidence(pairs, 3., .9)['state'], 'positive')

    def test_fault_scope_uses_agreement_and_the_arm_peers(self):
        def line(arm, delta, state='positive'):
            return dict(arm=arm, delta_kms=delta, scale_kms=5., state=state, reference_kind='atomic_line')

        sky = {'oi5577': line('blue', 176.), 'oi6300': line('red', 265.), 'oi6364': line('red', 270.)}
        reference = {'oi5577': line('blue', 1., 'zero_compatible')}
        na = {'state': 'positive', 'delta_kms': 184., 'scale_kms': 13.}
        peers = {arm: {'state': 'positive'} for arm in ('blue', 'red')}
        checks = calibration_checks(sky, reference, na, peers, 3.)
        self.assertTrue(all(checks[arm]['calibration'] == 'fault_supported' for arm in peers))
        self.assertEqual(checks['field_rejection'], 'rejected')
        peers['blue']['state'] = 'unassessed'
        checks = calibration_checks(sky, reference, na, peers, 3.)
        self.assertEqual(checks['blue']['calibration'], 'regional_shift_supported')
        self.assertEqual(checks['field_rejection'], 'unassessed')
        na['delta_kms'] = 380.
        checks = calibration_checks(sky, reference, na, peers, 3.)
        self.assertEqual(checks['blue']['calibration'], 'no_corroborated_shift')
        self.assertEqual(checks['red']['calibration'], 'fault_supported')

    def test_asymmetry_warning_does_not_block_an_assessed_doublet(self):
        visit = dict(rv_kms=0., error_minus_kms=10., error_plus_kms=20.,
                     profile_state='supported', state='unreliable',
                     na_local_warning_reasons='ASYMMETRIC_ERRORS', na_local_posterior_method='HDI')
        at_limit = assess_na_warning_trial(visit, 3.)
        self.assertEqual(at_limit['na_local_warning_reasons'], '')
        over_limit = assess_na_warning_trial(dict(visit, error_plus_kms=21.), 3.)
        self.assertEqual(over_limit['na_local_warning_reasons'], 'ASYMMETRIC_ERRORS')
        self.assertEqual(over_limit['state'], 'supported')
        archived = assess_na_warning_trial(visit, 3., asymmetry_warning_ratio=None,
                                           allow_broad_na_shift=False)
        self.assertEqual(archived['state'], 'unreliable')

    def test_broad_na_requires_usable_doublet_and_corroboration(self):
        visit = dict(rv_kms=400., error_minus_kms=32., error_plus_kms=24.,
                     profile_state='unreliable', state='unreliable', depth_snr=[3.7, 2.6],
                     na_local_warning_reasons='BROAD_POSTERIOR', na_local_posterior_method='HDI')
        broad = assess_na_warning_trial(visit, 3.)
        self.assertEqual(broad['state'], 'conditional_shift')
        self.assertEqual(broad['na_local_warning_reasons'], 'BROAD_POSTERIOR')
        for bad_visit in (dict(visit, depth_snr=[3.7, -1.]), dict(visit, depth_snr=[]),
                          dict(visit, na_local_posterior_method='AMBIGUOUS')):
            self.assertEqual(assess_na_warning_trial(bad_visit, 3.)['state'],
                             'unreliable')

        reference = dict(rv_kms=0., error_minus_kms=19., error_plus_kms=17., state='supported')
        sky = {'oi5577': dict(arm='blue', delta_kms=400., scale_kms=5.,
                              state='positive', reference_kind='atomic_line')}
        reference_sky = {'oi5577': dict(sky['oi5577'], delta_kms=0., state='zero_compatible')}
        peers = {'blue': {'state': 'positive'}, 'red': {'state': 'unassessed'}}
        shift = na_change(broad, reference, 3.)
        self.assertEqual(calibration_checks(sky, reference_sky, shift, peers, 3.)['blue']['calibration'],
                         'fault_supported')
        small_shift = na_change(dict(broad, rv_kms=40.), reference, 3.)
        self.assertEqual(calibration_checks(sky, reference_sky, small_shift, peers, 3.)['blue']['na'],
                         'unreliable')
        peers['blue']['state'] = 'unassessed'
        check = calibration_checks(sky, reference_sky, shift, peers, 3.)['blue']
        self.assertEqual((check['na'], check['calibration']), ('unreliable', 'no_corroborated_shift'))


if __name__ == '__main__':
    unittest.main()
