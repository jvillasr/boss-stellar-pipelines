"""Run the v3.2 wavelength and target RV checks on saved measurements.

Input paths are supplied on the command line. The field diagnostics use
saved visits on other dates in the same field. No classifier tables or
previously assessed visits are inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from boss_stellar_pipelines.rv.classifier_v32_calibration import (
    ARMS, ARM_DISAGREEMENT_MIN_KMS, ARM_DISAGREEMENT_MIN_X, NA_ASYMMETRY_WARNING_RATIO,
    NA_CHECK_WINDOW_AIR, REFERENCE_SKY_CHECKS, assess_na_warning_trial, calibration_checks, measure_sky, na_change,
    na_visit, oxygen_state, pair_rvs, peer_evidence, sky_offsets_by_range, stellar_rv_difference,
    strong_arm_disagreement, target_rv_use,
)
from boss_stellar_pipelines.rv.classifier_v32_field import (
    FIELD_FIBRE_EDGES, REFERENCE_MIN_REPEATS_PER_RANGE, SUBSET_MIN_STARS,
    SUBSET_TRIAL_PROBABILITY, arm_rvs, field_rv_evidence, normalise_fibre_metadata, rank_field_references,
    repeat_pair_tables, unique_visit_fibres,
)
from boss_stellar_pipelines.rv.classifier_v32_field_shifts import (
    FIELD_SHIFT_KMS, NIGHT, PAIR, VISIT, assess_field_shifts, breadth, field_test_runs, fibre_comparisons,
    pair_summary,
)


SKY_COLUMNS = [
    'field', 'mjd', 'spectrum_name', 'line_id', 'arm', 'reference_kind',
    'air_reference_angstrom', 'file_load_status', 'vacuum_header', 'sky_fit_status',
    'search_boundary', 'wavelength_residual_kms', 'wavelength_uncertainty_kms',
    'sky_amplitude_snr',
]
FIT_COLUMNS = [
    'SDSS_ID', 'epoch', 'MJD', 'family', 'minato_rv', 'minato_rv_err',
    'minato_rv_err_minus', 'minato_rv_err_plus', 'posterior_method', 'lines_used',
    'na_warning_reasons', 'na_posterior_warning', 'na_quality_flag', 'na_chains_rejected',
]
FIELD_REJECTION_REASON = 'corroborated_wavelength_fault_both_arms'


def parse_fits(rows):
    coords = rows.epoch.str.extract(r'^spec-(\d+)-(\d+)-')
    if coords.isna().any().any():
        raise ValueError('Expected epoch names of the form spec-FIELD-MJD-ID')
    rows = rows.assign(field=coords[0].astype(int), mjd=coords[1].astype(int),
                       SDSS_ID=rows.SDSS_ID.astype(str))
    if rows.duplicated(['SDSS_ID', 'epoch', 'family']).any():
        raise ValueError('Duplicate stellar fit key')
    return rows


def read_sky(archives, field_dates, *, line_ids=None):
    """Locate saved rows by shard manifest and apply later recovery inputs."""
    retained = pd.DataFrame(columns=SKY_COLUMNS)
    filters = [('field', 'in', sorted({f'{f:06d}' for f, _ in field_dates})),
               ('mjd', 'in', sorted({m for _, m in field_dates}))]
    wanted = pd.MultiIndex.from_tuples([(f'{f:06d}', m) for f, m in sorted(field_dates)])
    for manifest, parts in archives:
        chunks = []
        registry = pd.read_parquet(
            manifest, columns=['field', 'mjd', 'spectrum_name', 'manifest_shard_id'],
            filters=filters, use_threads=False,
        )
        registry = registry.loc[pd.MultiIndex.from_frame(registry[['field', 'mjd']]).isin(wanted)]
        for shard, group in registry.groupby('manifest_shard_id'):
            path = parts / f'sky_rv_shard_{shard:04d}.parquet'
            names = group.spectrum_name.unique().tolist()
            row_filters = [('spectrum_name', 'in', names)]
            if line_ids is not None:
                row_filters.append(('line_id', 'in', line_ids))
            block = pd.read_parquet(path, columns=SKY_COLUMNS, filters=row_filters, use_threads=False)
            if line_ids is None and set(block.spectrum_name) != set(names):
                raise ValueError(f'Sky shard {shard} does not match its manifest')
            if block.duplicated(['spectrum_name', 'line_id']).any():
                raise ValueError(f'Duplicate sky line in shard {shard}')
            chunks.append(block)
        if chunks:
            updated = pd.concat(chunks, ignore_index=True)
            if updated.duplicated(['spectrum_name', 'line_id']).any():
                raise ValueError('Duplicate sky spectrum/line within an archive')
            retained = pd.concat([retained.loc[~retained.spectrum_name.isin(updated.spectrum_name)], updated],
                                 ignore_index=True) if not retained.empty else updated
    if retained.empty:
        return {}
    return {(int(field), int(mjd)): group for (field, mjd), group in retained.groupby(['field', 'mjd'])}


def read_sdss(paths, fields, dates=None):
    columns = ['SDSS_ID', 'FIELD', 'MJD', 'XCSAO_RV', 'XCSAO_ERV']
    if not paths:
        return pd.DataFrame(columns=['SDSS_ID', 'field', 'mjd', 'rv', 'error']).astype(
            {'rv': float, 'error': float}
        )
    optional = ('SPEC_FILE', 'MJD_LIST', 'FIBERID_LIST', 'snr_g', 'snr_r')
    filters = [('FIELD', 'in', fields)]
    if dates is not None:
        filters.append(('MJD', 'in', dates))
    tables = []
    for path in paths:
        schema = pq.ParquetFile(path).schema_arrow.names
        tables.append(pd.read_parquet(path, columns=columns + [col for col in optional if col in schema],
                                      use_threads=False, filters=filters))
    rows = pd.concat(tables, ignore_index=True).drop_duplicates()
    rows['SDSS_ID'] = rows.SDSS_ID.astype(str)
    return rows.rename(columns={'FIELD': 'field', 'MJD': 'mjd', 'XCSAO_RV': 'rv', 'XCSAO_ERV': 'error'})


def read_na_pixels(root, epoch):
    path = root / f"{epoch.split('-')[1]}.h5"
    if not path.is_file():
        return None
    with h5py.File(path, 'r') as handle:
        if epoch not in handle:
            return None
        group = handle[epoch]
        wave_vac = 10 ** np.asarray(group['LOGLAM'], dtype=float)
        # SDSS vacuum-to-air convention used in the stellar fitting inputs.
        wave_air = wave_vac / (1 + 2.735182e-4 + 131.4182 / wave_vac**2 + 2.76249e8 / wave_vac**4)
        return wave_air, np.asarray(group['FLUX'], dtype=float), np.asarray(group['IVAR'], dtype=float)


def target_visit(fits, star, date, family):
    rows = fits.loc[fits.SDSS_ID.eq(star) & fits.mjd.eq(date) & fits.family.eq(family)]
    if len(rows) > 1:
        raise ValueError(f'Ambiguous target fit for {star}/{date}/{family}')
    return next(rows.itertuples(index=False), None)


def checked_na_measurements(fits, spectra, fibres, sigma, ratio, allow_broad):
    """Keep supported Na measurements for field comparisons."""
    visits = fits.loc[fits.family.eq('na') & np.isfinite(fits.minato_rv)]
    visits = visits.loc[~visits.duplicated(VISIT, keep=False)].merge(fibres, on=VISIT, validate='one_to_one')
    kept = []
    for row in visits.itertuples(index=False):
        result = assess_na_warning_trial(
            na_visit(row, read_na_pixels(spectra, row.epoch), sigma), sigma,
            asymmetry_warning_ratio=ratio, allow_broad_na_shift=allow_broad,
        )
        if result['state'] == 'supported':
            error = max(result['error_minus_kms'], result['error_plus_kms'])
            kept.append((row.field, row.mjd, row.SDSS_ID, row.fibre, result['rv_kms'], error))
    return pd.DataFrame(kept, columns=[*VISIT, 'fibre', 'rv', 'error'])


def sky_spectrum_fibres(sdss):
    """Return one unambiguous fibre per saved spectrum for the trial sky range test."""
    columns = ['field', 'mjd', 'SPEC_FILE', 'MJD_LIST', 'FIBERID_LIST']
    if not set(columns).issubset(sdss.columns):
        raise ValueError('The sky range test needs SPEC_FILE, MJD_LIST and FIBERID_LIST in the SDSS table')
    meta = normalise_fibre_metadata(sdss[columns].dropna(subset=['SPEC_FILE']).drop_duplicates())
    meta['fibre'] = pd.to_numeric(meta.FIBERID_LIST, errors='coerce')
    meta = meta.loc[meta.fibre.between(1, FIELD_FIBRE_EDGES[-1]) & meta.fibre.mod(1).eq(0)
                    & pd.to_numeric(meta.MJD_LIST, errors='coerce').eq(meta.mjd)]
    meta = meta.assign(spectrum_name=meta.SPEC_FILE.str.removesuffix('.fits'))
    meta = meta[['field', 'mjd', 'spectrum_name', 'fibre']].drop_duplicates()
    return meta.loc[~meta.duplicated('spectrum_name', keep=False)]


def add_sky_range_offsets(sky, raw, fibres, sigma):
    """Attach [O I] 5577 fibre-range summaries to each field night's sky evidence."""
    # Match each night only against its own fibres.
    by_night = {(int(field), int(mjd)): rows for (field, mjd), rows in fibres.groupby(['field', 'mjd'], sort=False)}
    empty = fibres.iloc[:0]
    for key, rows in raw.items():
        if 'oi5577' in sky.get(key, {}):
            night = by_night.get((int(key[0]), int(key[1])), empty)
            sky[key]['oi5577']['range_offsets'] = sky_offsets_by_range(rows, night, FIELD_FIBRE_EDGES, sigma)
    return sky


def check_field_shifts(stellar, sdss, sky_by_night, field, now, ref, spectra, sigma, peer_coverage,
                       ratio, allow_broad, sky_ranges=False):
    """Assess the shared field reference once, including targets with no repeat."""
    if ref is None:
        return {}
    dates = (now, ref)
    stellar = stellar.loc[stellar.mjd.isin(dates)]
    sdss = sdss.loc[sdss.mjd.isin(dates)]
    fibres = unique_visit_fibres(stellar, sdss)
    measurements, repeat_rows = {}, []
    comparison = dict(field=field, mjd=now, reference_mjd=ref)
    for arm in ARMS:
        visits = arm_rvs(stellar, arm).rename(columns={'minato_rv': 'rv', 'minato_rv_err': 'error'})
        measurements[arm] = visits.merge(
            fibres, on=['SDSS_ID', 'mjd', 'epoch'], validate='one_to_one',
        ).assign(field=field)[[*VISIT, 'fibre', 'rv', 'error']]
        repeat_rows.append(dict(comparison, arm=arm,
                                **pair_summary(pair_rvs(visits, now, ref, None), sigma, peer_coverage)))
    xcsao = sdss[['SDSS_ID', 'mjd', 'rv', 'error']].iloc[:0].assign(fibre=np.nan)
    if 'SPEC_FILE' in sdss:
        xcsao = sdss[['SDSS_ID', 'mjd', 'SPEC_FILE', 'rv', 'error']].drop_duplicates()
        xcsao = xcsao.assign(epoch=xcsao.SPEC_FILE.str.removesuffix('.fits'))
        keys = ['SDSS_ID', 'mjd', 'epoch']
        xcsao = xcsao.loc[~xcsao.duplicated(keys, keep=False)].merge(fibres, on=keys, validate='one_to_one')
        xcsao = xcsao.loc[np.isfinite(xcsao.rv) & np.isfinite(xcsao.error) & xcsao.error.gt(0)]
    measurements['xcsao'] = xcsao.assign(field=field)[[*VISIT, 'fibre', 'rv', 'error']]
    comparisons = pd.DataFrame([comparison], columns=PAIR)
    oxygen = pd.DataFrame([
        (field, date, arm, oxygen_state(sky_by_night.get((field, date), {}), arm, sigma))
        for date in dates for arm in ARMS
    ], columns=[*NIGHT, 'arm', 'oxygen_state'])
    bins = fibre_comparisons(measurements, comparisons)
    broad = breadth(bins, minimum_shift=np.nextafter(FIELD_SHIFT_KMS, np.inf))
    decisions = assess_field_shifts(
        comparisons, broad, measurements['blue'], pd.DataFrame(repeat_rows), oxygen,
        lambda rows: checked_na_measurements(stellar, spectra, rows, sigma, ratio, allow_broad),
        lambda nights: {key: sky_by_night.get(key, {}).get('oi5577', {}) for key in nights},
        sigma, sky_ranges,
    )
    decisions = decisions.set_index('arm').drop(columns=PAIR)
    return decisions.astype(object).where(decisions.notna(), None).to_dict(orient='index')


def fitted_centres(fit):
    if fit is None or pd.isna(fit.lines_used) or not fit.lines_used:
        return []
    return [float(line) for line in json.loads(fit.lines_used)]


def assess_target_rv(stellar, star, comparison_dates, now, na_at, sigma):
    """Use the highest-ranked permitted date with supported target measurements."""
    blue, red = (target_visit(stellar, star, now, arm) for arm in ARMS)
    gap = stellar_rv_difference(blue, red)
    ref = blue_change = red_change = delta_na = None
    if strong_arm_disagreement(gap) and na_at(now)['state'] == 'supported':
        for date in comparison_dates:
            ref_blue, ref_red = (target_visit(stellar, star, date, arm) for arm in ARMS)
            ref_gap = stellar_rv_difference(ref_blue, ref_red)
            if ref_gap is None or strong_arm_disagreement(ref_gap) or na_at(date)['state'] != 'supported':
                continue
            ref = int(date)
            blue_change = stellar_rv_difference(blue, ref_blue)
            red_change = stellar_rv_difference(red, ref_red)
            delta_na = na_change(na_at(now), na_at(date), sigma)
            break
    return {'reference_mjd': ref, **target_rv_use(gap, blue_change, red_change, delta_na, sigma)}


def reference_exclusions(stellar, sdss, sky, field, spectra, sigma, ratio, allow_broad):
    """Identify stellar visits that already satisfy the target wavelength-fault rule."""
    excluded = {}
    rankings = {}
    for star, rows in stellar.groupby('SDSS_ID'):
        rows = rows.loc[~rows.duplicated(['mjd', 'family'], keep=False)]
        by_date = {(row.mjd, row.family): row for row in rows.itertuples(index=False)}
        na_cache = {}

        def na_at(date):
            if date not in na_cache:
                fit = by_date.get((date, 'na'))
                pixels = read_na_pixels(spectra, fit.epoch) if fit is not None else None
                na_cache[date] = assess_na_warning_trial(
                    na_visit(fit, pixels, sigma), sigma, asymmetry_warning_ratio=ratio,
                    allow_broad_na_shift=allow_broad)
            return na_cache[date]

        dates = set(rows.mjd)
        for date in dates:
            gap = stellar_rv_difference(by_date.get((date, 'blue')), by_date.get((date, 'red')))
            if not strong_arm_disagreement(gap) or len(dates) < 2 or na_at(date)['state'] != 'supported':
                continue
            if date not in rankings:
                rankings[date] = rank_field_references(stellar, sdss, sky, field, date, sigma)
            alternatives = [ref['reference_mjd'] for ref in rankings[date] if ref['reference_mjd'] in dates
                            and not {'positive', 'negative'}.intersection(ref['sky'].values())]
            decision = assess_target_rv(rows, star, alternatives, date, na_at, sigma)
            if decision['state'] == 'withhold':
                excluded.setdefault(int(date), {})[star] = decision
    return excluded


def reference_field_test_runs(stellar, sdss, field, now, dates):
    """Trial of 2026-11-23: whether the field test above 30 km/s can run against each candidate date."""
    dates = sorted({int(date) for date in dates} - {int(now)})
    if not dates:
        return {}
    stellar = stellar.loc[stellar.mjd.isin([now, *dates])]
    sdss = sdss.loc[sdss.mjd.isin([now, *dates])]
    fibres = unique_visit_fibres(stellar, sdss)
    measurements = {}
    for arm in ARMS:
        visits = arm_rvs(stellar, arm).rename(columns={'minato_rv': 'rv', 'minato_rv_err': 'error'})
        measurements[arm] = visits.merge(
            fibres, on=['SDSS_ID', 'mjd', 'epoch'], validate='one_to_one',
        ).assign(field=field)[[*VISIT, 'fibre', 'rv', 'error']]
    # XCSAO does not enter the per-arm sampling count.
    measurements['xcsao'] = measurements[ARMS[0]].iloc[:0]
    comparisons = pd.DataFrame([dict(field=field, mjd=now, reference_mjd=date) for date in dates], columns=PAIR)
    runs = field_test_runs(fibre_comparisons(measurements, comparisons))
    return {int(date): bool(flag) for date, flag in zip(runs.reference_mjd, runs.field_test_runs)}


def reference_inputs(stellar, sdss, sky, field, now, sigma, exclusions, sky_check=None, prefer_testable=False):
    """Keep the assessed night intact and remove faulty reference RVs from every estimator."""
    keys = [(star, date) for date, stars in exclusions.items() if date != now for star in stars]
    if keys:
        index = ['SDSS_ID', 'mjd']
        stellar = stellar.copy()
        sdss = sdss.copy()
        stellar.loc[pd.MultiIndex.from_frame(stellar[index]).isin(keys), 'minato_rv'] = np.nan
        sdss.loc[pd.MultiIndex.from_frame(sdss[index]).isin(keys), 'rv'] = np.nan
    ranked = rank_field_references(stellar, sdss, sky, field, now, sigma, sky_check)
    if prefer_testable:
        # Trial of 2026-11-23: keep the coverage order, but try first the dates the field test can use.
        runs = reference_field_test_runs(stellar, sdss, field, now, [ref['reference_mjd'] for ref in ranked])
        for ref in ranked:
            ref['field_test_runs'] = runs.get(ref['reference_mjd'], False)
        ranked.sort(key=lambda ref: not ref['field_test_runs'])
    rank = 0
    for ref in ranked:
        date = ref['reference_mjd']
        rejected = exclusions.get(date, {})
        ref['excluded_stellar_visits'] = rejected
        if rejected:
            usable = stellar.loc[stellar.mjd.eq(date) & stellar.family.isin(('full', *ARMS))]
            other = sdss.loc[sdss.mjd.eq(date)]
            has_stellar = (np.isfinite(usable.minato_rv) & np.isfinite(usable.minato_rv_err)
                           & usable.minato_rv_err.gt(0)).any()
            has_sdss = (np.isfinite(other.rv) & np.isfinite(other.error) & other.error.gt(0)).any()
            if not (has_stellar or has_sdss):
                ref['eligible'] = False
        if ref['eligible']:
            rank += 1
        ref['coverage_rank'] = rank if ref['eligible'] else None
    return stellar, sdss, ranked


def evaluate_visit(fits, sdss, sky_by_night, star, field, now, spectra, sigma, peer_coverage,
                   *, asymmetry_warning_ratio=NA_ASYMMETRY_WARNING_RATIO, allow_broad_na_shift=True,
                   field_references=None, field_shifts=None, allow_unfitted_visit=False):
    stellar = fits.loc[fits.field.eq(field)]
    sdss = sdss.loc[sdss.field.eq(field)]
    dates = stellar.loc[stellar.SDSS_ID.eq(star), 'mjd'].unique()
    if now not in dates and not allow_unfitted_visit:
        raise ValueError(f'No target fits for {star}/{field}/{now}')
    if field_references is None:
        exclusions = reference_exclusions(stellar, sdss, sky_by_night, field, spectra, sigma,
                                          asymmetry_warning_ratio, allow_broad_na_shift)
        stellar, sdss, night_checks = reference_inputs(stellar, sdss, sky_by_night, field, now, sigma, exclusions)
    else:
        night_checks = field_references
    candidates = [row['reference_mjd'] for row in night_checks if row['eligible']]
    ref = candidates[0] if candidates else None
    if field_shifts is None:
        field_shifts = check_field_shifts(
            stellar, sdss, sky_by_night, field, now, ref, spectra, sigma, peer_coverage,
            asymmetry_warning_ratio, allow_broad_na_shift,
        )
    key = {'SDSS_ID': star, 'field': field, 'mjd': now, 'reference_mjd': ref}
    na_visits = {}

    def na_at(date):
        if date not in na_visits:
            row = target_visit(stellar, star, date, 'na') if date is not None else None
            visit = na_visit(row, read_na_pixels(spectra, row.epoch) if row else None, sigma)
            na_visits[date] = assess_na_warning_trial(
                visit, sigma, asymmetry_warning_ratio=asymmetry_warning_ratio,
                allow_broad_na_shift=allow_broad_na_shift,
            )
        return na_visits[date]

    target_na = {'current': na_at(now), 'reference': na_at(ref)}
    delta_na = na_change(target_na['current'], target_na['reference'], sigma)
    # A measured shift rules out a reference, while unknown sky is allowed.
    target_dates = [row['reference_mjd'] for row in night_checks
                    if row['reference_mjd'] in dates
                    and not {'positive', 'negative'}.intersection(row['sky'].values())]
    rv_use = assess_target_rv(stellar, star, target_dates, now, na_at, sigma)

    pair_tables = repeat_pair_tables(stellar, sdss, now, ref, star)
    peer_summary = {name: peer_evidence(pairs, sigma, peer_coverage) for name, pairs in pair_tables.items()}

    sky = sky_by_night.get((field, now), {})
    reference_sky = sky_by_night.get((field, ref), {})
    checks = calibration_checks(sky, reference_sky, delta_na, peer_summary, sigma)
    field_withheld = [arm for arm in ARMS if field_shifts.get(arm, {}).get('withhold')]
    if len(field_withheld) == len(ARMS):
        checks.update(field_rejection='rejected', scope='field_mjd')
    elif field_withheld and checks['field_rejection'] != 'rejected':
        checks['scope'] = 'field_arm'
    if checks['field_rejection'] == 'rejected':
        field_withheld = list(ARMS)
    for arm in field_withheld:
        checks[arm]['calibration'] = 'fault_supported'
    affected = [arm for arm in ARMS if checks[arm]['calibration'] == 'fault_supported']
    if checks['field_rejection'] == 'rejected':
        rv_use.update(state='withhold', reason=FIELD_REJECTION_REASON)
    for arm in ARMS:
        fit = target_visit(stellar, star, now, arm)
        reference_fit = target_visit(stellar, star, ref, arm) if ref is not None else None
        target_rvs = np.asarray([item.minato_rv if item else None for item in (fit, reference_fit)], dtype=float)
        checks[arm]['target_delta_kms'] = float(target_rvs[0] - target_rvs[1]) if np.isfinite(target_rvs).all() else None
        line_centres = fitted_centres(fit)
        checks[arm]['stellar_line_span_air_angstrom'] = (
            [min(line_centres), max(line_centres)] if line_centres else None
        )
        checks[arm]['nearest_oxygen_to_stellar_line_angstrom'] = min(
            (abs(centre - line['air_angstrom']) for centre in line_centres
             for line in sky.values() if line['arm'] == arm
             and line['reference_kind'] == 'atomic_line' and line['eligible_projections']),
            default=None,
        )
        checks[arm]['recovery'] = (
            'compromised' if arm in affected else 'indeterminate'
            if affected or rv_use['state'] == 'withhold'
            or checks[arm]['calibration'] == 'regional_shift_supported' else 'not_applicable'
        )

    full_fit = target_visit(stellar, star, now, 'full')
    full_arms = {'blue' if line < 6000 else 'red' for line in fitted_centres(full_fit)}
    result = {
        **key, 'reference_candidates': candidates, 'na': {'change': delta_na, **target_na},
        'target_rv_use': rv_use,
        'sky': sky, 'reference_sky': reference_sky,
        'repeat_stars': peer_summary, 'arms': {arm: checks[arm] for arm in ARMS},
        'field_withheld_arms': field_withheld,
        'field_rv': field_rv_evidence(
            stellar, sdss, sky_by_night, star, field, now, ref, sigma, peer_coverage, references=night_checks,
        ),
        'scope': checks['scope'], 'field_rejection': checks['field_rejection'],
        'full_calibration': 'fault_supported' if set(affected) & full_arms else 'no_corroborated_shift',
    }
    details = [pairs.rename(columns={'SDSS_ID': 'peer_id'}).assign(
        **key, family=family, source=pairs['source'] if 'source' in pairs else 'SDSS' if family == 'sdss' else 'RAVEL'
    ) for family, pairs in pair_tables.items()]
    return result, pd.concat(details, ignore_index=True)


def apply_field_rejections(fits, results):
    """Apply field decisions to all saved visits, including unmatched stars."""
    affected = {}
    for result in results:
        key = (result['field'], result['mjd'])
        arms = ARMS if result['field_rejection'] == 'rejected' else result.get('field_withheld_arms', ())
        if arms:
            affected.setdefault(key, set()).update(arms)
    rejected = {key for key, arms in affected.items() if set(ARMS) <= arms}
    fields = pd.DataFrame(sorted(rejected), columns=['field', 'mjd'])
    keys = ['SDSS_ID', 'field', 'mjd']
    decisions = []
    for result in results:
        key = (result['field'], result['mjd'])
        result['field_withheld_arms'] = [arm for arm in ARMS if arm in affected.get(key, ())]
        if key in rejected:
            result.update(field_rejection='rejected', scope='field_mjd')
            result['target_rv_use'].update(state='withhold', reason=FIELD_REJECTION_REASON)
        decisions.append({column: result[column] for column in keys} | {
            'target_rv_use': result['target_rv_use']['state'],
            'target_rv_reason': result['target_rv_use']['reason'],
            'field_rejection': result['field_rejection'],
        })
    visits = pd.DataFrame(decisions)
    if affected:
        affected_keys = pd.MultiIndex.from_tuples(affected)
        stellar = fits.loc[pd.MultiIndex.from_frame(fits[['field', 'mjd']]).isin(affected_keys)
                           & fits.family.isin(('full', *ARMS))]
        full_rows = stellar.loc[stellar.family.eq('full'), keys + ['lines_used']].drop_duplicates()
        full_withheld = set()
        for row in full_rows.itertuples(index=False):
            arms = {'blue' if line < 6000 else 'red' for line in fitted_centres(row)}
            if arms & affected[(row.field, row.mjd)]:
                full_withheld.add((row.SDSS_ID, row.field, row.mjd))
        extras = stellar[keys].drop_duplicates().assign(
            target_rv_use='unassessed', target_rv_reason='field_arm_withheld', field_rejection='unassessed',
        )
        visits = pd.concat([visits, extras], ignore_index=True).drop_duplicates(keys, keep='first')
        night_index = pd.MultiIndex.from_frame(visits[['field', 'mjd']])
        all_withheld = night_index.isin(rejected)
        visits.loc[all_withheld, ['target_rv_use', 'target_rv_reason', 'field_rejection']] = [
            'withhold', FIELD_REJECTION_REASON, 'rejected',
        ]
        for arm in ARMS:
            visits[f'field_withhold_{arm}'] = night_index.isin([key for key, arms in affected.items() if arm in arms])
        visits['field_withhold_full'] = all_withheld | pd.MultiIndex.from_frame(visits[keys]).isin(full_withheld)
    else:
        visits = visits.assign(field_withhold_blue=False, field_withhold_red=False, field_withhold_full=False)
    return fields, visits.sort_values(['field', 'mjd', 'SDSS_ID'])


def add_wavelength_arguments(parser):
    parser.add_argument('--sky', nargs=2, action='append', type=Path, required=True,
                        metavar=('MANIFEST', 'PARTS'), help='Sky shard sources in precedence order')
    parser.add_argument('--sdss', type=Path, action='append', default=[], help='Optional SDSS visit parquet')
    parser.add_argument('--spectra-root', type=Path, required=True, help='Directory of normalised field HDF5 files')
    parser.add_argument('--visit', nargs=3, action='append', required=True, metavar=('ID', 'FIELD', 'MJD'))
    parser.add_argument('--sigma', type=float, required=True, help='Development signal-to-error multiplier')
    parser.add_argument('--peer-coverage', type=float, required=True, help='Development peer coherence fraction')
    asymmetry = parser.add_mutually_exclusive_group()
    asymmetry.add_argument('--na-asymmetry-warning-ratio', type=float, default=NA_ASYMMETRY_WARNING_RATIO,
                           help='Advisory Na error asymmetry cutoff (default: %(default)s)')
    asymmetry.add_argument('--legacy-na-asymmetry-warning', dest='na_asymmetry_warning_ratio',
                           action='store_const', const=None,
                           help='Use archived Na asymmetry warnings as blocking checks for reproduction')
    parser.add_argument('--allow-broad-na-shift', action=argparse.BooleanOptionalAction, default=True,
                        help='Use significant broad-error Na shifts with agreeing sky and peers (default: enabled)')
    parser.add_argument('--sky-range-breadth', action='store_true',
                        help='Trial of 2026-11-21: let [O I] 5577 in each fibre range establish breadth for '
                             'blue shifts below 30 km/s, corroborated by the checked-Na direction test')
    parser.add_argument('--prefer-testable-reference', action='store_true',
                        help='Trial of 2026-11-23: among eligible reference dates, try first those giving both arms '
                             'four well-sampled fibre ranges for the field test above 30 km/s')
    parser.add_argument('--reference-sky-check', choices=REFERENCE_SKY_CHECKS,
                        help='Trial of 2026-11-22: a reference night needs its own [O I] 5577 near zero in four of '
                             'five fibre ranges (near_zero) or at most one measured range off (max_one_off); '
                             'otherwise the next ranked night is tried')
    parser.add_argument('--output', required=True, type=Path)


def requested_visits(parser, args):
    if args.output.exists() or not 0.5 < args.peer_coverage <= 1 or not np.isfinite(args.sigma) or args.sigma <= 0:
        parser.error('Use positive sigma, peer coverage in (0.5, 1], and a fresh output directory')
    ratio = args.na_asymmetry_warning_ratio
    if ratio is not None and (not np.isfinite(ratio) or ratio <= 1):
        parser.error('--na-asymmetry-warning-ratio must be finite and greater than 1')
    cases = [(star, int(field), int(mjd)) for star, field, mjd in args.visit]
    if len(cases) != len(set(cases)):
        parser.error('Visit keys must be unique')
    return cases


def read_wavelength_inputs(args, cases):
    fields = sorted({field for _, field, _ in cases})
    sdss = read_sdss(args.sdss, fields)
    # The fit table encodes field and night in its epoch key.
    epochs = pd.read_parquet(args.fits, columns=['epoch'], use_threads=False).epoch.drop_duplicates()
    coords = epochs.str.extract(r'^spec-(\d+)-(\d+)-').dropna().astype(int)
    field_dates = set(coords.loc[coords[0].isin(fields)].itertuples(index=False, name=None))
    field_dates.update(sdss[['field', 'mjd']].drop_duplicates().itertuples(index=False, name=None))
    field_dates.update((field, date) for _, field, date in cases)
    dates = sorted({date for _, date in field_dates})
    fits = parse_fits(pd.read_parquet(args.fits, columns=FIT_COLUMNS,
                                     filters=[('MJD', 'in', dates)], use_threads=False))
    fits = fits.loc[fits.field.isin(fields)]
    raw = read_sky(args.sky, field_dates)
    sky = {key: measure_sky(rows, args.sigma) for key, rows in raw.items()}
    if getattr(args, 'sky_range_breadth', False) or getattr(args, 'reference_sky_check', None):
        sky = add_sky_range_offsets(sky, raw, sky_spectrum_fibres(sdss), args.sigma)
    return fits, sdss, sky


def run_wavelength_checks(args, cases, fits, sdss, sky, *, allow_unfitted_visits=False):
    ratio = args.na_asymmetry_warning_ratio
    results, details = [None] * len(cases), [None] * len(cases)
    shift_cache = {}
    active_field = active_night = None
    for position, (star, field, date) in sorted(enumerate(cases), key=lambda item: item[1][1:]):
        if field != active_field:
            stellar = fits.loc[fits.field.eq(field)]
            field_sdss = sdss.loc[sdss.field.eq(field)]
            exclusions = reference_exclusions(stellar, field_sdss, sky, field, args.spectra_root,
                                               args.sigma, ratio, args.allow_broad_na_shift)
            active_field = field
        if (field, date) != active_night:
            screened_stellar, screened_sdss, ranked = reference_inputs(
                stellar, field_sdss, sky, field, date, args.sigma, exclusions,
                sky_check=getattr(args, 'reference_sky_check', None),
                prefer_testable=getattr(args, 'prefer_testable_reference', False))
            reference = next((row['reference_mjd'] for row in ranked if row['eligible']), None)
            shifts = check_field_shifts(
                screened_stellar, screened_sdss, sky, field, date, reference, args.spectra_root,
                args.sigma, args.peer_coverage, ratio, args.allow_broad_na_shift,
                sky_ranges=getattr(args, 'sky_range_breadth', False),
            )
            shift_cache[field, date] = (reference, shifts)
            active_night = field, date
        result, pairs = evaluate_visit(
            screened_stellar, screened_sdss, sky, star, field, date, args.spectra_root, args.sigma, args.peer_coverage,
            asymmetry_warning_ratio=ratio, allow_broad_na_shift=args.allow_broad_na_shift,
            field_references=ranked,
            field_shifts=shift_cache[field, date][1],
            allow_unfitted_visit=allow_unfitted_visits,
        )
        results[position] = result
        details[position] = pairs
    rejected_fields, visit_decisions = apply_field_rejections(fits, results)
    return rejected_fields, visit_decisions, results, details, shift_cache


def json_safe(value):
    """Replace non-finite floats with None so the evidence report stays valid JSON."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_wavelength_evidence(args, output, rejected_fields, visit_decisions, results, details, shift_cache,
                              *, visit_flags_name='visit_rv_use.csv'):
    output.mkdir()
    visit_decisions.to_csv(output / visit_flags_name, index=False)
    field_checks = [
        dict(field=field, mjd=date, reference_mjd=ref, arm=arm, **shifts.get(arm, {'withhold': None}))
        for (field, date), (ref, shifts) in shift_cache.items() for arm in ARMS
    ]
    pd.DataFrame(field_checks).to_csv(output / 'field_arm_checks.csv', index=False)
    pd.concat(details, ignore_index=True).to_csv(output / 'repeat_star_pairs.csv', index=False)
    rows = [{k: result[k] for k in ('SDSS_ID', 'field', 'mjd', 'reference_mjd', 'full_calibration', 'field_rejection')}
            | {'target_rv_use': result['target_rv_use']['state'],
               'target_rv_reason': result['target_rv_use']['reason'],
               'target_reference_mjd': result['target_rv_use']['reference_mjd'],
               'arm': arm, 'field_withhold': arm in result['field_withheld_arms'],
               **checks} for result in results for arm, checks in result['arms'].items()]
    pd.DataFrame(rows).to_csv(output / 'arm_checks.csv', index=False)
    references, subsets, exclusions = [], [], {}
    for result in results:
        key = {column: result[column] for column in ('SDSS_ID', 'field', 'mjd')}
        field_rv = result['field_rv']
        for ref in field_rv['references']:
            excluded = ref['excluded_stellar_visits']
            for star, evidence in excluded.items():
                exclusions[(result['field'], ref['reference_mjd'], star)] = evidence
            context = dict(key, reference_mjd=ref['reference_mjd'], eligible=ref['eligible'],
                           is_primary=ref['is_primary'], target_observed=ref['target_observed'],
                           excluded_stellar_visits=len(ref['excluded_stellar_visits']),
                           field_test_runs=ref.get('field_test_runs'),
                           coverage_rank=ref['coverage_rank'], shared_fibre_ranges=ref['shared_fibre_ranges'],
                           **{f'{arm}_fibre_repeats': count for arm, count in ref['fibre_repeat_counts'].items()},
                           **{f'{arm}_rv_repeats': count for arm, count in ref['repeat_counts'].items()},
                           **{f'{arm}_reference_sky': state for arm, state in ref['sky'].items()},
                           **{f'reference_{name}': value for name, value in ref.get('sky_reference_check', {}).items()},
                           **{f'median_{band}': value for band, value in field_rv['median_snr'].items()},
                           **{f'reference_median_{band}': value for band, value in ref['median_snr'].items()})
            for channel, summary in ref.get('channels', {'': {}}).items():
                counts = summary.get('scope_counts', {})
                references.append(dict(context, channel=channel, **counts,
                                       **{k: v for k, v in summary.items() if k != 'scope_counts'}))
        for arm, subset in field_rv['arm_subsets'].items():
            context = dict(key, arm=arm, state=subset['state'],
                           reference_mjds=';'.join(map(str, subset['reference_mjds'])),
                           peers_with_fibres=subset.get('peers_with_fibres', 0))
            for run in subset['runs'] or [{}]:
                run_values = dict(run)
                if 'peer_ids_in_run' in run_values:
                    run_values['peer_ids_in_run'] = ';'.join(run_values['peer_ids_in_run'])
                subsets.append(dict(context, **run_values))
    pd.DataFrame(references).to_csv(output / 'field_reference_checks.csv', index=False)
    pd.DataFrame(subsets).to_csv(output / 'field_subset_checks.csv', index=False)
    diagnostics = ('blue_minus_red', 'blue_change', 'red_change', 'na_change')
    exclusion_columns = ['field', 'mjd', 'SDSS_ID', 'comparison_mjd', 'reason',
                         *(f'{name}_{metric}' for name in diagnostics for metric in ('delta_kms', 'scale_kms'))]
    excluded_rows = [
        dict(field=field, mjd=date, SDSS_ID=star, comparison_mjd=evidence['reference_mjd'],
             reason=evidence['reason'], **{f'{name}_{metric}': value for name in diagnostics
             for metric, value in evidence[name].items() if metric in ('delta_kms', 'scale_kms')})
        for (field, date, star), evidence in sorted(exclusions.items())
    ]
    pd.DataFrame(excluded_rows, columns=exclusion_columns).to_csv(output / 'excluded_reference_visits.csv', index=False)
    report_visits = []
    for visit in results:
        field_rv = visit['field_rv']
        compact_refs = [{**ref, 'excluded_stellar_visits': len(ref['excluded_stellar_visits'])}
                        for ref in field_rv['references']]
        report_visits.append({**visit, 'field_rv': {**field_rv, 'references': compact_refs}})
    report = {'version': 'v3.2-development', 'sigma': args.sigma, 'peer_coverage': args.peer_coverage,
              'na_check_window_air_angstrom': NA_CHECK_WINDOW_AIR,
              'na_asymmetry_warning_ratio': args.na_asymmetry_warning_ratio,
              'allow_broad_na_shift': args.allow_broad_na_shift,
              'field_reference_rule': {'order': ['shared_fibre_ranges', 'minimum_fibre_repeat_count',
                                                  'minimum_rv_repeat_count', 'ascending_mjd_for_exact_ties'],
                                       'stellar_visit_exclusion': 'blue_red_disagreement_with_na_shift',
                                       'fibre_range_edges': FIELD_FIBRE_EDGES,
                                       'min_repeats_per_arm_per_range': REFERENCE_MIN_REPEATS_PER_RANGE},
              'field_shift_boundary_kms': FIELD_SHIFT_KMS, 'field_arm_checks': field_checks,
              'target_rv_use_rule': {'arm_gap_min_kms': ARM_DISAGREEMENT_MIN_KMS,
                                     'arm_gap_min_error_multiple': ARM_DISAGREEMENT_MIN_X,
                                     'na_blue_agreement': 'significant_same_direction'},
              'field_subset_trial': {'min_stars': SUBSET_MIN_STARS,
                                     'nominal_probability_bound': SUBSET_TRIAL_PROBABILITY},
              'fits': args.fits.name, 'sky': [manifest.name for manifest, _ in args.sky],
              'sdss': [path.name for path in args.sdss],
              'rejected_field_nights': rejected_fields.to_dict('records'), 'visits': report_visits}
    (output / 'wavelength_evidence.json').write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', required=True, type=Path, help='Long-form per-visit family fit parquet')
    add_wavelength_arguments(parser)
    args = parser.parse_args()
    cases = requested_visits(parser, args)
    result = run_wavelength_checks(args, cases, *read_wavelength_inputs(args, cases))
    print(write_wavelength_evidence(args, args.output, *result).to_string(index=False))


if __name__ == '__main__':
    main()
