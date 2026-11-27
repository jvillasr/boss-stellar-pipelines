"""Tests for the trial preference for references the field test can use (2026-11-23)."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from boss_stellar_pipelines.rv.check_saved_calibration_v32 import json_safe, reference_field_test_runs, reference_inputs
from boss_stellar_pipelines.rv.classifier_v32_field_shifts import field_test_runs

FIELD, NOW, TESTABLE, COVERED = 1, 100, 101, 102
STARS = [f's{i}' for i in range(10)]
FIBRES = {
    NOW: dict(zip(STARS, [10, 20, 110, 120, 210, 220, 310, 320, 410, 420])),
    # Same fibres as tonight for eight stars: four ranges both by repeat coverage and on the night itself.
    TESTABLE: dict(zip(STARS[:8], [10, 20, 110, 120, 210, 220, 310, 320])),
    # All ten stars, so five shared ranges by tonight's fibres, but on this night they sit in three ranges.
    COVERED: dict(zip(STARS, [10, 20, 30, 40, 110, 120, 130, 210, 220, 230])),
}


def field_visits():
    stellar, sdss = [], []
    for mjd, fibres in FIBRES.items():
        for star, fibre in fibres.items():
            epoch = f'spec-{FIELD}-{mjd}-{star}'
            for family in ('blue', 'red'):
                stellar.append(dict(SDSS_ID=star, mjd=mjd, epoch=epoch, family=family, minato_rv=0., minato_rv_err=1.))
            sdss.append(dict(SDSS_ID=star, mjd=mjd, SPEC_FILE=f'{epoch}.fits', MJD_LIST=str(mjd),
                             FIBERID_LIST=str(fibre), rv=0., error=1.))
    return pd.DataFrame(stellar), pd.DataFrame(sdss)


def clean_sky():
    line = dict(reference_kind='atomic_line', delta_kms=0., scale_kms=1., state='zero_compatible')
    night = {'oi5577': dict(line, arm='blue'), 'oi6300': dict(line, arm='red'), 'oi6364': dict(line, arm='red')}
    return {(FIELD, mjd): night for mjd in FIBRES}


class TestableReferenceTests(unittest.TestCase):
    def test_field_test_runs_needs_four_ranges_in_both_arms(self):
        def bins(blue, red):
            return pd.DataFrame([dict(field=1, mjd=2, reference_mjd=3, arm=arm, fibre_bin=100 * (i + 1),
                                      well_sampled=i < n) for arm, n in (('blue', blue), ('red', red)) for i in range(5)])
        self.assertTrue(field_test_runs(bins(4, 5)).field_test_runs.iat[0])
        self.assertFalse(field_test_runs(bins(4, 3)).field_test_runs.iat[0])
        self.assertTrue(field_test_runs(pd.DataFrame(columns=['field', 'mjd', 'reference_mjd', 'arm', 'well_sampled'])).empty)

    def test_reference_field_test_runs_uses_each_nights_own_fibres(self):
        stellar, sdss = field_visits()
        runs = reference_field_test_runs(stellar, sdss, FIELD, NOW, [TESTABLE, COVERED, NOW])
        self.assertEqual(runs, {TESTABLE: True, COVERED: False})

    def test_preference_skips_an_untestable_top_ranked_reference(self):
        stellar, sdss = field_visits()
        sky = clean_sky()
        _, _, default = reference_inputs(stellar, sdss, sky, FIELD, NOW, 3, {})
        self.assertEqual(next(r['reference_mjd'] for r in default if r['eligible']), COVERED)
        self.assertNotIn('field_test_runs', default[0])
        _, _, preferred = reference_inputs(stellar, sdss, sky, FIELD, NOW, 3, {}, prefer_testable=True)
        self.assertEqual(next(r['reference_mjd'] for r in preferred if r['eligible']), TESTABLE)
        self.assertEqual([r['coverage_rank'] for r in preferred], [1, 2])

    def test_preference_keeps_the_coverage_choice_when_nothing_is_testable(self):
        stellar, sdss = field_visits()
        stellar, sdss = stellar.loc[stellar.mjd.ne(TESTABLE)], sdss.loc[sdss.mjd.ne(TESTABLE)]
        _, _, preferred = reference_inputs(stellar, sdss, clean_sky(), FIELD, NOW, 3, {}, prefer_testable=True)
        self.assertEqual(next(r['reference_mjd'] for r in preferred if r['eligible']), COVERED)


class EvidenceJsonTests(unittest.TestCase):
    def test_sparse_sky_range_scales_are_written_as_null(self):
        report = {'sky': {'oi5577': {'range_offsets': {100: dict(projections=2, delta_kms=1.5, scale_kms=np.nan)}}},
                  'values': (1.0, float('inf'), np.float64(2.5))}
        text = json.dumps(json_safe(report), allow_nan=False)
        self.assertEqual(json.loads(text), {'sky': {'oi5577': {'range_offsets': {'100': dict(
            projections=2, delta_kms=1.5, scale_kms=None)}}}, 'values': [1.0, None, 2.5]})


if __name__ == '__main__':
    unittest.main()
