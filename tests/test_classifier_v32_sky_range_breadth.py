"""Tests for the trial [O I] 5577 fibre-range breadth route (2026-11-21)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from boss_stellar_pipelines.rv.classifier_v32_calibration import sky_offsets_by_range
from boss_stellar_pipelines.rv.classifier_v32_field import FIELD_FIBRE_EDGES
from boss_stellar_pipelines.rv.classifier_v32_field_shifts import assess_small_blue_shifts, sky_range_breadth


def sky_rows(offsets_by_fibre, error=1.):
    return pd.DataFrame([
        dict(spectrum_name=f'spec-{fibre}', line_id='oi5577', file_load_status='ok', vacuum_header=True,
             sky_fit_status='ok', search_boundary=False, wavelength_residual_kms=offset,
             wavelength_uncertainty_kms=error, sky_amplitude_snr=20.)
        for fibre, offset in offsets_by_fibre.items()
    ])


def ranges(shifts, scale=1.):
    return {label: dict(projections=10, delta_kms=shift, scale_kms=scale)
            for label, shift in zip(FIELD_FIBRE_EDGES[1:], shifts)}


class SkyRangeTests(unittest.TestCase):
    def test_range_summary_uses_measure_sky_scale(self):
        rows = sky_rows({fibre: 10. + 2 * (fibre % 3) for fibre in range(1, 501, 7)})
        fibres = pd.DataFrame({'spectrum_name': rows.spectrum_name, 'fibre': rows.spectrum_name.str[5:].astype(int)})
        summary = sky_offsets_by_range(rows, fibres, FIELD_FIBRE_EDGES, 3)
        self.assertEqual(sorted(summary), [100, 200, 300, 400, 500])
        first = rows.loc[fibres.fibre.le(100), 'wavelength_residual_kms']
        lo, hi = first.quantile([.16, .84])
        self.assertAlmostEqual(summary[100]['delta_kms'], float(first.median()))
        self.assertAlmostEqual(summary[100]['scale_kms'], max(float((hi - lo) / 2), 1.))

    def test_range_without_three_projections_has_no_scale(self):
        rows = sky_rows({10: 5., 20: 6., 150: 1., 160: 2., 170: 3.})
        fibres = pd.DataFrame({'spectrum_name': rows.spectrum_name, 'fibre': [10, 20, 150, 160, 170]})
        summary = sky_offsets_by_range(rows, fibres, FIELD_FIBRE_EDGES, 3)
        self.assertTrue(np.isnan(summary[100]['scale_kms']))
        self.assertEqual(summary[200]['projections'], 3)

    def test_breadth_needs_four_agreeing_ranges_and_no_opposition(self):
        reference = {'range_offsets': ranges([0.] * 5)}
        uniform = sky_range_breadth({'range_offsets': ranges([12.] * 5)}, reference, 1, 3)
        self.assertTrue(uniform['sky_range_breadth'])
        one_weak = sky_range_breadth({'range_offsets': ranges([12., 12., 12., 12., 2.])}, reference, 1, 3)
        self.assertTrue(one_weak['sky_range_breadth'])
        opposed = sky_range_breadth({'range_offsets': ranges([12., 12., 12., 12., -12.])}, reference, 1, 3)
        self.assertFalse(opposed['sky_range_breadth'])
        two_weak = sky_range_breadth({'range_offsets': ranges([12., 12., 12., 2., 2.])}, reference, 1, 3)
        self.assertFalse(two_weak['sky_range_breadth'])
        missing = {'range_offsets': {k: v for k, v in ranges([12.] * 5).items() if k != 500}}
        self.assertFalse(sky_range_breadth(missing, reference, 1, 3)['sky_range_breadth'])
        reversed_sign = sky_range_breadth({'range_offsets': ranges([12.] * 5)}, reference, -1, 3)
        self.assertEqual(reversed_sign['sky_ranges_oppose'], 5)

    def test_sky_route_withholds_only_when_enabled(self):
        stars = [f's{i}' for i in range(40)]
        fibres = {star: 10 + 12 * i for i, star in enumerate(stars)}
        delta = {star: 15. if i % 4 else 5. for i, star in enumerate(stars)}
        blue = pd.DataFrame([dict(field=1, mjd=mjd, SDSS_ID=star, fibre=fibres[star],
                                  rv=delta[star] if mjd == 2 else 0., error=10.)
                             for star in stars for mjd in (1, 2)])
        na_delta = {star: -5. if i % 10 == 0 else 5. for i, star in enumerate(stars)}

        def read_checked_na(rows):
            return rows.assign(rv=[na_delta[s] if m == 2 else 0. for s, m in zip(rows.SDSS_ID, rows.mjd)], error=10.)

        sky = {(1, 1): dict(delta_kms=0., scale_kms=1., state='zero_compatible', range_offsets=ranges([0.] * 5)),
               (1, 2): dict(delta_kms=12., scale_kms=1., state='positive', range_offsets=ranges([12.] * 5))}

        def read_oxygen(nights):
            return {key: sky[key] for key in nights if key in sky}

        comparisons = pd.DataFrame([dict(field=1, mjd=2, reference_mjd=1)])
        default, *_ = assess_small_blue_shifts(comparisons, blue, read_checked_na, read_oxygen, 3)
        self.assertLess(default.blue_supported_ranges.iat[0], 5)
        self.assertFalse(default.trial_withhold_blue.iat[0])
        trial, *_ = assess_small_blue_shifts(comparisons, blue, read_checked_na, read_oxygen, 3, sky_ranges=True)
        self.assertEqual(trial.breadth_route.iat[0], 'sky_ranges')
        self.assertLess(trial.pooled_tail.iat[0], .01)
        self.assertLess(trial.na_direction_tail.iat[0], .01)
        self.assertTrue(trial.trial_withhold_blue.iat[0])
        na_delta.update({star: -5. for star in stars[:25]})
        mixed, *_ = assess_small_blue_shifts(comparisons, blue, read_checked_na, read_oxygen, 3, sky_ranges=True)
        self.assertFalse(mixed.trial_withhold_blue.iat[0])


if __name__ == '__main__':
    unittest.main()
