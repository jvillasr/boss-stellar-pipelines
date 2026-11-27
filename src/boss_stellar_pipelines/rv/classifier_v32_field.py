"""Field RV diagnostics for v3.2, based on saved visit measurements."""

from math import comb

import numpy as np
import pandas as pd

from boss_stellar_pipelines.rv.classifier_v32_calibration import ARMS, oxygen_state, pair_rvs, peer_evidence, reference_sky_check


CHANNELS = ('full', *ARMS, 'sdss', 'combined_full')
FIELD_FIBRE_EDGES = (0, 100, 200, 300, 400, 500)
REFERENCE_MIN_REPEATS_PER_RANGE = 2
SUBSET_MIN_STARS = 3
SUBSET_TRIAL_PROBABILITY = .01


def repeat_pair_tables(stellar, sdss, now, ref, star):
    """Keep each estimator separate, then fill missing full-RAVEL pairs from SDSS."""
    rv_columns = {'minato_rv': 'rv', 'minato_rv_err': 'error'}
    tables = {
        family: pair_rvs(stellar.loc[stellar.family.eq(family)].rename(columns=rv_columns),
                         now, ref, star)
        for family in ('full', *ARMS)
    }
    tables['sdss'] = pair_rvs(sdss[['SDSS_ID', 'mjd', 'rv', 'error']].drop_duplicates(),
                             now, ref, star)
    full = tables['full'].assign(source='RAVEL')
    other = tables['sdss'].loc[~tables['sdss'].SDSS_ID.isin(full.SDSS_ID)].assign(source='SDSS')
    if full.empty or other.empty:
        tables['combined_full'] = other if full.empty else full
    else:
        tables['combined_full'] = pd.concat([full, other], ignore_index=True)
    return tables


def reference_nights(dates, sky_by_night, field, now, sigma, sky_check=None):
    """Record sky eligibility for comparison nights.

    Eligibility describes the oxygen checks on the shared sky model.
    Assess the quality of stellar RVs on those nights independently.
    ``sky_check`` (trial of 2026-11-22) also requires the night's own
    [O I] 5577 to pass ``reference_sky_check`` in that mode.
    """
    nights = []
    tonight = sky_by_night.get((field, now), {})
    for date in sorted(set(dates) - {now}):
        sky = sky_by_night.get((field, date), {})
        states = {arm: oxygen_state(sky, arm, sigma) for arm in ARMS}
        night = {'reference_mjd': int(date), 'sky': states,
                 'eligible': all(state == 'zero_compatible' for state in states.values())}
        if sky_check is not None:
            night['sky_reference_check'] = reference_sky_check(sky, tonight, sigma, sky_check)
            night['eligible'] = night['eligible'] and night['sky_reference_check']['sky_reference_ok']
        nights.append(night)
    return nights


def normalise_fibre_metadata(sdss):
    """Collapse repeated fibre tokens when they identify one same-night fibre."""
    rows = sdss.copy()
    rows[['FIBERID_LIST', 'MJD_LIST']] = rows[['FIBERID_LIST', 'MJD_LIST']].astype('string')
    fibres = rows.FIBERID_LIST.str.split()
    dates = rows.MJD_LIST.str.split()
    unambiguous = pd.Series([
        isinstance(ids, list) and isinstance(days, list) and len(ids) == len(days)
        and len(set(ids)) == 1 and set(days) == {str(int(mjd))}
        for ids, days, mjd in zip(fibres, dates, rows.mjd)
    ], index=rows.index, dtype=bool)
    rows.loc[unambiguous, 'FIBERID_LIST'] = fibres.loc[unambiguous].str[0]
    rows.loc[unambiguous, 'MJD_LIST'] = dates.loc[unambiguous].str[0]
    return rows


def unique_visit_fibres(stellar, sdss):
    """Return unambiguous fibre matches within a single field."""
    columns = ['SDSS_ID', 'mjd', 'SPEC_FILE', 'MJD_LIST', 'FIBERID_LIST']
    fibres = stellar[['SDSS_ID', 'mjd', 'epoch']].iloc[:0].assign(fibre=np.nan)
    if set(columns).issubset(sdss.columns):
        meta = normalise_fibre_metadata(sdss[columns].dropna(subset=['SDSS_ID']).drop_duplicates())
        meta['fibre'] = pd.to_numeric(meta.FIBERID_LIST, errors='coerce')
        meta = meta.loc[meta.fibre.between(1, FIELD_FIBRE_EDGES[-1]) & meta.fibre.mod(1).eq(0)
                        & pd.to_numeric(meta.MJD_LIST, errors='coerce').eq(meta.mjd)]
        meta = meta.loc[~meta.duplicated(['SDSS_ID', 'mjd'], keep=False)
                        & ~meta.duplicated(['mjd', 'fibre'], keep=False)]
        fibres = meta.assign(epoch=meta.SPEC_FILE.str.removesuffix('.fits'))[
            ['SDSS_ID', 'mjd', 'epoch', 'fibre']
        ]

    return fibres


def arm_rvs(stellar, arm):
    visits = stellar.loc[stellar.family.eq(arm), ['SDSS_ID', 'mjd', 'epoch', 'minato_rv', 'minato_rv_err']]
    return visits.loc[visits.SDSS_ID.notna() & ~visits.duplicated(['SDSS_ID', 'mjd'], keep=False)
                      & np.isfinite(visits.minato_rv) & np.isfinite(visits.minato_rv_err)
                      & visits.minato_rv_err.gt(0)]


def rank_field_references(stellar, sdss, sky_by_night, field, now, sigma, sky_check=None):
    """Rank field dates by usable repeat coverage, independently of the target."""
    references = reference_nights(set(stellar.mjd) | set(sdss.mjd), sky_by_night, field, now, sigma, sky_check)
    fibres = unique_visit_fibres(stellar, sdss)
    counts, fibre_counts, ranges = {}, {}, {}
    for arm in ARMS:
        visits = arm_rvs(stellar, arm).merge(fibres, on=['SDSS_ID', 'mjd', 'epoch'],
                                           how='left', validate='one_to_one')
        current = visits.loc[visits.mjd.eq(now), ['SDSS_ID', 'fibre']].rename(columns={'fibre': 'current_fibre'})
        pairs = visits.loc[visits.mjd.ne(now)].merge(current, on='SDSS_ID', validate='many_to_one')
        counts[arm] = pairs.groupby('mjd').size()
        matched = pairs.dropna(subset=['fibre', 'current_fibre']).assign(
            fibre_range=lambda rows: pd.cut(rows.current_fibre, FIELD_FIBRE_EDGES),
        )
        fibre_counts[arm] = matched.groupby('mjd').size()
        ranges[arm] = matched.groupby(['mjd', 'fibre_range'], observed=True).size()
    shared = (pd.concat(ranges, axis=1).fillna(0).ge(REFERENCE_MIN_REPEATS_PER_RANGE)
              .all(axis=1).groupby(level='mjd').sum())
    for row in references:
        date = row['reference_mjd']
        row['shared_fibre_ranges'] = int(shared.get(date, 0))
        row['fibre_repeat_counts'] = {arm: int(fibre_counts[arm].get(date, 0)) for arm in ARMS}
        row['repeat_counts'] = {arm: int(counts[arm].get(date, 0)) for arm in ARMS}
    # Ordinary repeat counts resolve ties and provide a ranking when fibre data are absent.
    references.sort(key=lambda row: (
        -row['shared_fibre_ranges'], -min(row['fibre_repeat_counts'].values()),
        -min(row['repeat_counts'].values()), row['reference_mjd'],
    ))
    rank = 0
    for row in references:
        if row['eligible']:
            rank += 1
        row['coverage_rank'] = rank if row['eligible'] else None
    return references


def scope_counts(pairs, direction, sigma, offset=None):
    """Count decisive signs and stars whose errors exclude a proposed shift."""
    signed = direction * pairs.delta_kms
    limit = sigma * pairs.error_kms
    movers = signed > limit
    opposite = signed < -limit
    witnesses = opposite if offset is None else ~movers & (signed + limit < abs(offset))
    return {'movers': int(movers.sum()), 'opposite': int(opposite.sum()),
            'witnesses': int(witnesses.sum()),
            'inconclusive': int((~movers & ~witnesses).sum())}


def fibre_matches(stellar, sdss, now, arm):
    """Return unique scalar fibre IDs matched to the actual current spectra."""
    columns = ['SDSS_ID', 'SPEC_FILE', 'MJD_LIST', 'FIBERID_LIST']
    if not set(columns).issubset(sdss.columns):
        return pd.DataFrame(columns=['SDSS_ID', 'fibre'])
    meta = sdss.loc[sdss.mjd.eq(now), columns].drop_duplicates()
    meta['epoch'] = meta.SPEC_FILE.str.removesuffix('.fits')
    meta['fibre'] = pd.to_numeric(meta.FIBERID_LIST, errors='coerce')
    # Check that each spectrum identifies one same-night fibre before dropping ambiguity.
    meta = meta.loc[~meta.duplicated(['SDSS_ID', 'epoch'], keep=False)]
    meta = meta.loc[pd.to_numeric(meta.MJD_LIST, errors='coerce').eq(now)
                    & meta.fibre.ge(0) & meta.fibre.mod(1).eq(0)]
    visits = stellar.loc[stellar.family.eq(arm) & stellar.mjd.eq(now), ['SDSS_ID', 'epoch']]
    visits = visits.loc[~visits.SDSS_ID.duplicated(keep=False)]
    fibres = visits.merge(meta[['SDSS_ID', 'epoch', 'fibre']], on=['SDSS_ID', 'epoch'],
                          validate='one_to_one')
    return fibres.loc[~fibres.fibre.duplicated(keep=False), ['SDSS_ID', 'fibre']]


def subset_check(stellar, sdss, now, star, arm, comparisons, sigma):
    """Search consecutive sampled fibres for a repeated same-sign RV shift."""
    fibres = fibre_matches(stellar, sdss, now, arm)
    available = []
    for date, pairs, summaries in comparisons:
        matched = pairs[arm].merge(fibres, on='SDSS_ID', validate='one_to_one')
        if len(matched) >= SUBSET_MIN_STARS:
            available.append((date, matched.set_index('SDSS_ID'), summaries[arm]['state']))
    # Comparisons arrive in field coverage order.
    chosen = available[:2]
    dates = [date for date, _, _ in chosen]
    result = {'reference_mjds': dates, 'eligible_fibre_references': len(available),
              'state': 'unassessed', 'runs': []}
    if not chosen:
        return result

    common = chosen[0][1].sort_values('fibre').index
    for _, matched, _ in chosen[1:]:
        common = common.intersection(matched.index, sort=False)
    result['peers_with_fibres'] = len(common)
    if len(common) < SUBSET_MIN_STARS:
        return result
    result['state'] = 'no_subset_candidate'
    ordered_fibres = chosen[0][1].loc[common, 'fibre'].to_numpy(dtype=int)
    values = np.array([matched.loc[common, 'delta_kms'] for _, matched, _ in chosen])
    errors = np.array([matched.loc[common, 'error_kms'] for _, matched, _ in chosen])
    target_fibre = fibres.loc[fibres.SDSS_ID.eq(star), 'fibre']
    target_fibre = None if target_fibre.empty else int(target_fibre.iloc[0])
    target_visits = stellar.loc[stellar.family.eq(arm) & stellar.SDSS_ID.eq(star)].rename(
        columns={'minato_rv': 'rv', 'minato_rv_err': 'error'})
    target_pairs = [pair_rvs(target_visits, now, date, None) for date in dates]
    for direction, name in ((1, 'positive'), (-1, 'negative')):
        if all(state == name for _, _, state in chosen):
            continue
        movers = (direction * values > sigma * errors).all(axis=0)
        starts, stops = np.flatnonzero(np.diff(np.r_[False, movers, False])).reshape(-1, 2).T
        if not len(starts):
            continue
        best = int(np.argmax(stops - starts))
        start, stop = int(starts[best]), int(stops[best])
        size, total, moved = stop - start, len(common), int(movers.sum())
        # Union bound over starting positions and both signs, conditional on the mover count.
        probability = min(1., 2 * (total - size + 1) * comb(moved, size) / comb(total, size))
        candidate = size >= SUBSET_MIN_STARS and probability <= SUBSET_TRIAL_PROBABILITY
        fibre_min, fibre_max = int(ordered_fibres[start]), int(ordered_fibres[stop - 1])
        target_in_span = target_fibre is not None and fibre_min <= target_fibre <= fibre_max
        target_moves = all(
            len(pair) == 1 and direction * pair.delta_kms.iloc[0] > sigma * pair.error_kms.iloc[0]
            for pair in target_pairs
        )
        offset = float(np.median(values[:, start:stop]))
        # A contradiction requires a precise enough measurement on at least one date.
        witnesses = ~movers & (direction * values + sigma * errors < abs(offset)).any(axis=0)
        result['runs'].append({
            'direction': name, 'stars_in_run': size, 'movers': moved,
            'witnesses': int(witnesses.sum()), 'inconclusive': int((~movers & ~witnesses).sum()),
            'nominal_probability_bound': probability, 'candidate': candidate,
            'fibre_min': fibre_min, 'fibre_max': fibre_max, 'target_fibre': target_fibre,
            'target_in_span_and_moves': bool(target_in_span and target_moves),
            'median_change_kms': offset, 'peer_ids_in_run': common[start:stop].tolist(),
        })
        if candidate:
            result['state'] = 'subset_candidate' if len(dates) == 2 else 'single_reference_candidate'
    return result


def field_rv_evidence(stellar, sdss, sky_by_night, star, field, now, primary, sigma, coverage, *, references=None):
    """Compare eligible reference dates and describe the scope of peer shifts."""
    if references is None:
        references = rank_field_references(stellar, sdss, sky_by_night, field, now, sigma)
    references = [row.copy() for row in references]
    snr_columns = [band for band in ('snr_g', 'snr_r') if band in sdss]
    snr = sdss.groupby('mjd')[snr_columns].median()
    comparisons = []
    for reference in references:
        date = reference['reference_mjd']
        reference.update(is_primary=date == primary, target_observed=bool(
            (stellar.SDSS_ID.eq(star) & stellar.mjd.eq(date)).any()))
        reference['median_snr'] = {band: float(snr.at[date, band]) for band in snr_columns
                                   if date in snr.index and np.isfinite(snr.at[date, band])}
        if not reference['eligible']:
            continue
        pairs = repeat_pair_tables(stellar, sdss, now, date, star)
        summaries = {channel: peer_evidence(pairs[channel], sigma, coverage) for channel in CHANNELS}
        for channel, summary in summaries.items():
            cohort = pairs[channel]
            summary['significant_positive'] = int((cohort.delta_kms > sigma * cohort.error_kms).sum())
            summary['significant_negative'] = int((cohort.delta_kms < -sigma * cohort.error_kms).sum())
            if 'median_kms' in summary:
                summary['central_scatter_to_error'] = ((summary['q84_kms'] - summary['q16_kms'])
                                                       / (2 * summary['median_error_kms']))
            if summary['state'] in ('positive', 'negative'):
                sign = 1 if summary['state'] == 'positive' else -1
                summary['scope_counts'] = scope_counts(cohort, sign, sigma, summary['median_kms'])
        reference['channels'] = summaries
        comparisons.append((date, pairs, summaries))
    channel_states = {}
    for channel in CHANNELS:
        states = [summary[channel]['state'] for _, _, summary in comparisons
                  if summary[channel]['state'] != 'unassessed']
        channel_states[channel] = ('unassessed' if not states else 'one_reference' if len(states) == 1
                                   else 'consistent' if len(set(states)) == 1 else 'varies_by_reference')
    return {
        'median_snr': {band: float(snr.at[now, band]) for band in snr_columns
                       if now in snr.index and np.isfinite(snr.at[now, band])},
        'references': references, 'channel_agreement': channel_states,
        'arm_subsets': {arm: subset_check(stellar, sdss, now, star, arm, comparisons, sigma)
                        for arm in ARMS},
    }
