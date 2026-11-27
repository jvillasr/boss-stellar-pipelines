"""Tests for the trial reference-night [O I] 5577 check (2026-11-22)."""

import sys
import unittest
from pathlib import Path

import numpy as np

from boss_stellar_pipelines.rv.classifier_v32_calibration import reference_sky_check
from boss_stellar_pipelines.rv.classifier_v32_field import FIELD_FIBRE_EDGES, reference_nights


def oxygen(delta, scale, ranges=None, range_scale=1.):
    """Sky summary for one night: whole-night [O I] 5577 plus red anchors compatible with zero."""
    blue = dict(arm='blue', reference_kind='atomic_line', delta_kms=delta, scale_kms=scale,
                state='zero_compatible' if abs(delta) <= 3 * scale else ('positive' if delta > 0 else 'negative'))
    if ranges is not None:
        scales = range_scale if isinstance(range_scale, (list, tuple)) else [range_scale] * len(ranges)
        blue['range_offsets'] = {edge: dict(projections=10, delta_kms=d, scale_kms=s)
                                 for edge, d, s in zip(FIELD_FIBRE_EDGES[1:], ranges, scales) if d is not None}
    red = dict(arm='red', reference_kind='atomic_line', delta_kms=0., scale_kms=1., state='zero_compatible')
    return {'oi5577': blue, 'oi6300': dict(red), 'oi6364': dict(red)}


class ReferenceSkyCheckTests(unittest.TestCase):
    def test_near_zero_needs_four_ranges_within_three_scales(self):
        clean = oxygen(0.5, 1., [0.5, -1., 2., 0., 2.9])
        self.assertTrue(reference_sky_check(clean, {}, 3, 'near_zero')['sky_near_zero'])
        one_off = oxygen(0.5, 1., [0.5, -1., 2., 0., 5.])
        self.assertTrue(reference_sky_check(one_off, {}, 3, 'near_zero')['sky_near_zero'])
        two_off = oxygen(0.5, 1., [0.5, -1., 2., -4., 5.])
        result = reference_sky_check(two_off, {}, 3, 'near_zero')
        self.assertFalse(result['sky_near_zero'])
        self.assertEqual((result['sky_ranges_near_zero'], result['sky_ranges_off']), (3, 2))

    def test_ranges_without_a_scale_do_not_count(self):
        sparse = oxygen(0., 1., [0., 0., 0., None, None])
        self.assertFalse(reference_sky_check(sparse, {}, 3, 'near_zero')['sky_near_zero'])
        unscaled = oxygen(0., 1., [0., 0., 0., 0., 0.])
        unscaled['oi5577']['range_offsets'][500]['scale_kms'] = np.nan
        self.assertTrue(reference_sky_check(unscaled, {}, 3, 'near_zero')['sky_near_zero'])
        unscaled['oi5577']['range_offsets'][400]['scale_kms'] = np.nan
        self.assertFalse(reference_sky_check(unscaled, {}, 3, 'near_zero')['sky_near_zero'])

    def test_max_one_off_ignores_unmeasured_ranges(self):
        sparse_one_off = oxygen(0.9, 1., [0., 0., 0., 5., None])
        self.assertFalse(reference_sky_check(sparse_one_off, {}, 3, 'near_zero')['sky_reference_ok'])
        result = reference_sky_check(sparse_one_off, {}, 3, 'max_one_off')
        self.assertTrue(result['sky_reference_ok'])
        self.assertEqual((result['sky_ranges_near_zero'], result['sky_ranges_off']), (3, 1))
        self.assertTrue(reference_sky_check(oxygen(0., 1., []), {}, 3, 'max_one_off')['sky_reference_ok'])
        two_off = oxygen(0.5, 1., [0.5, -1., 2., -4., 5.])
        self.assertFalse(reference_sky_check(two_off, {}, 3, 'max_one_off')['sky_reference_ok'])
        tonight = reference_sky_check(sparse_one_off, oxygen(-6., 2., [0.] * 5), 3, 'max_one_off')
        self.assertAlmostEqual(tonight['tonight_sky_sigma'], 3.)
        self.assertTrue(tonight['sky_reference_ok'])

    def test_missing_range_offsets_raise_and_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            reference_sky_check(oxygen(0., 1.), {}, 3, 'near_zero')
        with self.assertRaises(ValueError):
            reference_sky_check(oxygen(0., 1., [0.] * 5), {}, 3, 'other')
        self.assertFalse(reference_sky_check({}, {}, 3, 'near_zero')['sky_reference_ok'])
        with self.assertRaises(ValueError):
            reference_sky_check(oxygen(0., 1., [0.] * 5), {}, 3, 'near_zero_no_worse')

    def test_displaced_reference_like_15359_59363_is_skipped(self):
        # 59363 passes the whole-night test (8.48 <= 3 x 2.83) but four ranges are off.
        sky = {(15359, 59363): oxygen(-8.48, 2.83, [-10.1, -6.9, -7.2, -9.9, -14.8], [2.05, .82, 1.11, 3.12, 6.95]),
               (15359, 59366): oxygen(-2.3, 1.2, [-2.8, -1.9, -2.2, -2.4, 0.8], 1.),
               (15359, 59367): oxygen(2.9, 2.5, [2.7, 3.4, 2.4, 3.4, 5.8], 2.5)}
        default = {row['reference_mjd']: row['eligible'] for row in reference_nights([59363, 59366, 59367], sky, 15359, 59367, 3)}
        self.assertEqual(default, {59363: True, 59366: True})
        checked = reference_nights([59363, 59366, 59367], sky, 15359, 59367, 3, 'near_zero')
        self.assertEqual({row['reference_mjd']: row['eligible'] for row in checked}, {59363: False, 59366: True})
        self.assertEqual(checked[0]['sky_reference_check']['sky_ranges_off'], 4)
        lenient = reference_nights([59363, 59366, 59367], sky, 15359, 59367, 3, 'max_one_off')
        self.assertEqual({row['reference_mjd']: row['eligible'] for row in lenient}, {59363: False, 59366: True})
        self.assertNotIn('sky_reference_check', reference_nights([59363], sky, 15359, 59367, 3)[0])


if __name__ == '__main__':
    unittest.main()
