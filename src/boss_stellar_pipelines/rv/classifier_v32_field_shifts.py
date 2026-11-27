"""Field-wide wavelength-fault checks for v3.2."""

import numpy as np
import pandas as pd
from scipy.stats import binom

from boss_stellar_pipelines.rv.classifier_v32_calibration import ARMS, peer_evidence, signed_shift
from boss_stellar_pipelines.rv.classifier_v32_field import FIELD_FIBRE_EDGES

BIN_EDGES = FIELD_FIBRE_EDGES
CHANNELS = (*ARMS, 'xcsao')
KEYS = ['field', 'mjd', 'reference_mjd', 'arm']
FIELD_SHIFT_KMS = 30.


def fibre_comparisons(measurements, comparisons, minimum_bin_count=2):
    """Compare the medians of each RV estimator in each fibre range."""
    bins = []
    for arm in CHANNELS:
        rows = measurements[arm].assign(fibre_bin=lambda row: pd.cut(
            row.fibre, BIN_EDGES, labels=BIN_EDGES[1:],
        ))
        summary = rows.groupby(['field', 'mjd', 'fibre_bin'], observed=True).rv.agg(
            stars='size', median_kms='median',
        ).reset_index()
        matched = comparisons.merge(summary, on=['field', 'mjd'])
        reference = summary.rename(columns={'mjd': 'reference_mjd'})
        matched = matched.merge(reference, on=['field', 'reference_mjd', 'fibre_bin'],
                                suffixes=('_now', '_reference'), validate='many_to_one')
        matched['delta_kms'] = matched.median_kms_now - matched.median_kms_reference
        matched['well_sampled'] = matched[['stars_now', 'stars_reference']].min(axis=1).ge(minimum_bin_count)
        matched['arm'] = arm
        bins.append(matched)
    return pd.concat(bins, ignore_index=True)


NIGHT = ['field', 'mjd']
PAIR = [*NIGHT, 'reference_mjd']
VISIT = [*NIGHT, 'SDSS_ID']


def paired_ranges(comparisons, visits):
    """Compare the same star on the two dates and use its current fibre."""
    reference = visits.drop(columns='fibre').rename(columns={'mjd': 'reference_mjd'})
    pairs = comparisons.merge(visits, on=NIGHT).merge(
        reference, on=['field', 'reference_mjd', 'SDSS_ID'], suffixes=('', '_ref'),
    )
    return pairs.assign(delta=pairs.rv - pairs.rv_ref, change_error=np.hypot(pairs.error, pairs.error_ref),
                        fibre_range=pd.cut(pairs.fibre, BIN_EDGES, labels=BIN_EDGES[1:]))


def agreement_by_range(pairs, directions):
    """Require a majority moving beyond one combined quoted error.

    The binomial tail is a trial screening statistic. The controls are
    needed to assess how it behaves with correlated stellar measurements.
    """
    pairs = pairs.merge(directions, on=PAIR, validate='many_to_one')
    moving = pairs.delta.mul(pairs.sign).gt(pairs.change_error)
    counts = pairs.assign(moving=moving).groupby(PAIR + ['fibre_range'], observed=True).agg(
        repeat_stars=('delta', 'size'), median_change=('delta', 'median'), moving=('moving', 'sum'),
    ).reset_index()
    counts['tail'] = binom.sf(counts.moving - 1, counts.repeat_stars, .5)
    counts['supported'] = counts['tail'].lt(.01)
    return counts


def pair_summary(pairs, sigma, coverage):
    peer = peer_evidence(pairs, sigma, coverage)
    return dict(state=peer['state'], peers=len(pairs), median=peer.get('median_kms', np.nan),
                sig_pos=int(pairs.delta_kms.gt(sigma * pairs.error_kms).sum()),
                sig_neg=int(pairs.delta_kms.lt(-sigma * pairs.error_kms).sum()))


def breadth(bins, minimum_shift=50.):
    """Return candidate arm directions before checking the calibration evidence."""
    keys = PAIR + ['fibre_bin']
    xcsao = bins.loc[bins.arm.eq('xcsao'), keys + ['delta_kms', 'well_sampled']].rename(
        columns={'delta_kms': 'xcsao_delta', 'well_sampled': 'xcsao_sampled'},
    )
    arms = bins.loc[bins.arm.isin(ARMS)].merge(xcsao, on=keys, how='left', validate='many_to_one')
    out = []
    for sign, direction in ((1, 'positive'), (-1, 'negative')):
        directed = sign * arms.delta_kms
        strong = arms.well_sampled & directed.ge(minimum_shift)
        opposite = arms.well_sampled & directed.le(-minimum_shift)
        xcsao_support = arms.xcsao_sampled.eq(True) & arms.xcsao_delta.mul(sign).ge(minimum_shift)
        summary = arms.assign(strong=strong, opposite=opposite, covered=strong | xcsao_support)
        summary = summary.groupby(KEYS)[['strong', 'opposite', 'covered']].sum().reset_index()
        good = summary.strong.ge(4) & summary.opposite.eq(0) & summary.covered.eq(len(BIN_EDGES) - 1)
        out.append(summary.loc[good].assign(direction=direction))
    return pd.concat(out, ignore_index=True)


# Trial of 2026-11-23 (Jaime): prefer a reference with which the field test above 30 km/s can run.
FIELD_TEST_MIN_RANGES = 4


def field_test_runs(bins, minimum_ranges=FIELD_TEST_MIN_RANGES):
    """Whether both arms have enough well-sampled fibre ranges for the field test, per comparison."""
    arms = bins.loc[bins.arm.isin(ARMS)]
    if arms.empty:
        return pd.DataFrame(columns=[*PAIR, 'field_test_runs'])
    counts = (arms.groupby(PAIR + ['arm']).well_sampled.sum().unstack('arm')
              .reindex(columns=list(ARMS)).fillna(0))
    return counts.ge(minimum_ranges).all(axis=1).rename('field_test_runs').reset_index()


def assess(comparisons, candidates, repeats, oxygen):
    arms = comparisons.merge(pd.DataFrame({'arm': ARMS}), how='cross')
    arms = arms.merge(candidates, on=KEYS, how='left', validate='one_to_one')
    arms = arms.merge(repeats, on=KEYS, how='left', validate='one_to_one')
    arms = arms.merge(oxygen, on=NIGHT + ['arm'], how='left', validate='many_to_one')
    reference = oxygen.rename(columns={'mjd': 'reference_mjd', 'oxygen_state': 'reference_oxygen'})
    arms = arms.merge(reference, on=['field', 'reference_mjd', 'arm'], how='left', validate='many_to_one')
    agreeing_repeats = np.where(arms.direction.eq('positive'), arms.sig_pos, arms.sig_neg)
    arms['oxygen_support'] = arms.direction.notna() & arms.oxygen_state.eq(arms.direction)
    arms['repeat_support'] = arms.direction.notna() & arms.state.eq(arms.direction) & (agreeing_repeats >= 3)
    arms['trial_flag'] = arms.reference_oxygen.eq('zero_compatible') & (arms.oxygen_support | arms.repeat_support)
    return arms


def pooled_sign_test(pairs, directions):
    """Count repeat stars moving beyond one combined error in the median direction."""
    pairs = pairs.merge(directions, on=PAIR, validate='many_to_one')
    signed = pairs.delta.mul(pairs.sign)
    counts = pairs.assign(moving=signed.gt(pairs.change_error), against=signed.lt(-pairs.change_error)).groupby(PAIR).agg(
        pooled_stars=('delta', 'size'), pooled_moving=('moving', 'sum'), pooled_against=('against', 'sum'),
    ).reset_index()
    counts['pooled_tail'] = binom.sf(counts.pooled_moving - 1, counts.pooled_stars, .5)
    return counts


def direction_sign_test(pairs, directions):
    """Count changes of any size in and against the median direction."""
    pairs = pairs.merge(directions, on=PAIR, validate='many_to_one')
    signed = pairs.delta.mul(pairs.sign)
    counts = pairs.assign(same=signed.gt(0), opposite=signed.lt(0)).groupby(PAIR).agg(
        na_same_sign=('same', 'sum'), na_opposite_sign=('opposite', 'sum'),
    ).reset_index()
    counts['na_direction_tail'] = binom.sf(counts.na_same_sign - 1, counts.na_same_sign + counts.na_opposite_sign, .5)
    return counts


# Trial route of 2026-11-21: [O I] 5577 in each fibre range can establish
# breadth for a blue shift below 30 km/s. All five ranges need sky
# projections on both nights; at least four must agree and none may oppose.
SKY_RANGE_MIN_AGREE = 4


def sky_range_breadth(current, reference, sign, sigma):
    """Compare the [O I] 5577 change in each fibre range with the stellar direction."""
    now, ref = current.get('range_offsets') or {}, reference.get('range_offsets') or {}
    shared = sorted(set(now) & set(ref))
    agree = oppose = 0
    for label in shared:
        change = sign * (now[label]['delta_kms'] - ref[label]['delta_kms'])
        scale = np.hypot(now[label]['scale_kms'], ref[label]['scale_kms'])
        if np.isfinite(scale):
            agree += bool(change > sigma * scale)
            oppose += bool(change < -sigma * scale)
    passed = len(shared) == len(BIN_EDGES) - 1 and agree >= SKY_RANGE_MIN_AGREE and oppose == 0
    return dict(sky_ranges=len(shared), sky_ranges_agree=agree, sky_ranges_oppose=oppose, sky_range_breadth=passed)


def assess_small_blue_shifts(comparisons, blue, read_checked_na, read_oxygen, sigma=3, sky_ranges=False):
    """Apply the under-30 km/s blue rule to specified comparisons.

    With ``sky_ranges`` the trial sky route can also establish breadth. It
    needs a pooled repeat-star sign test below 0.01, the [O I] 5577 range
    test, and a checked-Na direction test below 0.01. Without it the
    function reproduces the rule of 2026-11-16.
    """
    pairs = paired_ranges(comparisons, blue)
    medians = pairs.groupby(PAIR).delta.median().rename('blue_median').reset_index()
    medians = medians.loc[medians.blue_median.abs().lt(FIELD_SHIFT_KMS) & medians.blue_median.ne(0)]
    directions = medians[PAIR].assign(sign=np.sign(medians.blue_median))
    signs = directions.set_index(PAIR).sign
    blue_ranges = agreement_by_range(pairs, directions)
    totals = blue_ranges.groupby(PAIR).supported.sum().rename('blue_supported_ranges').reset_index()
    summary = medians.merge(totals, on=PAIR)
    summary['breadth_route'] = np.where(summary.blue_supported_ranges.eq(5), 'repeat_stars', None)
    if sky_ranges and not summary.empty:
        summary = summary.merge(pooled_sign_test(pairs, directions), on=PAIR, how='left', validate='one_to_one')
        wanted = set(summary[NIGHT].itertuples(index=False, name=None))
        wanted.update(summary[['field', 'reference_mjd']].itertuples(index=False, name=None))
        sky_all = read_oxygen(wanted)
        ranges = pd.DataFrame([
            dict(field=field, mjd=now, reference_mjd=ref, **sky_range_breadth(
                sky_all.get((field, now), {}), sky_all.get((field, ref), {}), signs.loc[(field, now, ref)], sigma))
            for field, now, ref in summary[PAIR].itertuples(index=False, name=None)
        ])
        summary = summary.merge(ranges, on=PAIR, how='left', validate='one_to_one')
        sky_route = summary.breadth_route.isna() & summary.sky_range_breadth.eq(True) & summary.pooled_tail.lt(.01)
        summary.loc[sky_route, 'breadth_route'] = 'sky_ranges'
    candidates = summary.loc[summary.breadth_route.notna(), PAIR]
    routes = summary.set_index(PAIR).breadth_route
    nights = set(candidates[NIGHT].itertuples(index=False, name=None))
    nights.update(candidates[['field', 'reference_mjd']].itertuples(index=False, name=None))
    verdicts = []
    na_ranges = pd.DataFrame(columns=blue_ranges.columns)
    if nights:
        sky = read_oxygen(nights)
        fibres = blue.loc[pd.MultiIndex.from_frame(blue[NIGHT]).isin(nights), [*VISIT, 'fibre']]
        na = read_checked_na(fibres)
        na_pairs = paired_ranges(candidates, na)
        na_ranges = agreement_by_range(na_pairs, directions)
        na_opposite = agreement_by_range(na_pairs, directions.assign(sign=-directions.sign))
        na_direction = direction_sign_test(na_pairs, directions).set_index(PAIR)
        for field, now, ref in candidates.itertuples(index=False, name=None):
            selected = (field, now, ref)
            sign = signs.loc[selected]
            current, reference = [sky.get((field, mjd), {}) for mjd in (now, ref)]
            delta = current.get('delta_kms', np.nan) - reference.get('delta_kms', np.nan)
            scale = np.hypot(current.get('scale_kms', np.nan), reference.get('scale_kms', np.nan))
            sky_shift = signed_shift(sign * delta, scale, sigma)
            na_supported = int(na_ranges.loc[na_ranges[PAIR].eq(selected).all(axis=1), 'supported'].sum())
            na_disagrees = bool(na_opposite.loc[na_opposite[PAIR].eq(selected).all(axis=1), 'supported'].any())
            sky_support = reference.get('state') == 'zero_compatible' and sky_shift == 'positive'
            # A usable reference oxygen measurement can corroborate the sign.
            # A confidently displaced reference requires another comparison.
            ref_usable = reference.get('state') not in ('positive', 'negative')
            sky_disagrees = reference.get('state') == 'zero_compatible' and sky_shift == 'negative'
            direction = na_direction.loc[selected] if selected in na_direction.index else None
            na_tail = float(direction.na_direction_tail) if direction is not None else np.nan
            if routes.loc[selected] == 'sky_ranges':
                # Sky already sets the breadth, so checked Na supplies the corroboration.
                corroborated = na_tail < .01
            else:
                corroborated = sky_support or na_supported == 5
            withhold = ref_usable and corroborated and not (sky_disagrees or na_disagrees)
            verdicts.append(dict(field=field, mjd=now, reference_mjd=ref, oi5577_change=delta, oi5577_scale=scale,
                                 reference_oi5577=reference.get('state'), oi5577_support=sky_support,
                                 na_supported_ranges=na_supported, na_disagrees=na_disagrees,
                                 na_same_sign=None if direction is None else int(direction.na_same_sign),
                                 na_opposite_sign=None if direction is None else int(direction.na_opposite_sign),
                                 na_direction_tail=na_tail, trial_withhold_blue=withhold))
    columns = [*PAIR, 'oi5577_change', 'oi5577_scale', 'reference_oi5577', 'oi5577_support',
               'na_supported_ranges', 'na_disagrees', 'na_same_sign', 'na_opposite_sign', 'na_direction_tail',
               'trial_withhold_blue']
    summary = summary.merge(pd.DataFrame(verdicts, columns=columns), on=PAIR, how='left', validate='one_to_one')
    summary['trial_withhold_blue'] = summary.trial_withhold_blue.eq(True)

    return summary, candidates, blue_ranges, na_ranges


SKY_RANGE_COLUMNS = ['breadth_route', 'pooled_stars', 'pooled_moving', 'pooled_against', 'pooled_tail', 'sky_ranges',
                     'sky_ranges_agree', 'sky_ranges_oppose', 'sky_range_breadth', 'na_same_sign', 'na_opposite_sign',
                     'na_direction_tail']


def assess_field_shifts(comparisons, broad, blue, repeats, oxygen, read_checked_na, read_oxygen, sigma,
                        sky_ranges=False):
    """Decide which arms to withhold across each field night."""
    decisions = assess(comparisons, broad, repeats, oxygen).rename(columns={'trial_flag': 'flag_over_30'})
    small, _, _, _ = assess_small_blue_shifts(comparisons, blue, read_checked_na, read_oxygen, sigma, sky_ranges)
    extra = [column for column in SKY_RANGE_COLUMNS if sky_ranges and column in small]
    small = small[PAIR + ['blue_median', 'blue_supported_ranges', 'oi5577_change', 'oi5577_scale',
                          'na_supported_ranges', 'na_disagrees', *extra, 'trial_withhold_blue']]
    small = small.rename(columns={'trial_withhold_blue': 'flag_under_30'}).assign(arm='blue')
    decisions = decisions.merge(small, on=KEYS, how='left', validate='one_to_one')
    decisions['flag_under_30'] = decisions.flag_under_30.eq(True)
    decisions['withhold'] = decisions.flag_over_30 | decisions.flag_under_30
    return decisions
