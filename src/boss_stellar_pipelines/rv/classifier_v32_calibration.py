"""Independent v3.2 wavelength evidence from saved fits and sky measurements.

The checks are development diagnostics. They do not assign catalogue labels.
All velocity offsets and errors are in km/s. Sky wavelengths are in air.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from boss_stellar_pipelines.rv.epoch_rv_routing import scope_na_visit

from boss_stellar_pipelines.rv.na_v32 import NA_ASYMMETRY_WARNING_RATIO, NA_WINDOW_AIR, asymmetry_warnings


C_KMS = 299792.458
NA_LINES_AIR = (5889.951, 5895.924)
NA_CHECK_WINDOW_AIR = NA_WINDOW_AIR
ARMS = ('blue', 'red')
OXYGEN_ANCHORS = {'blue': ('oi5577',), 'red': ('oi6300', 'oi6364')}
NA_RV_METHODS = ('HDI', 'MODE-STATIONARY', 'MODE-AWARE')
# The established significant internal-offset limits, applied to blue vs red.
ARM_DISAGREEMENT_MIN_KMS = 30.0
ARM_DISAGREEMENT_MIN_X = 5.0


def signed_shift(delta, scale, sigma):
    if not np.isfinite([delta, scale]).all() or scale <= 0:
        return 'unassessed'
    if abs(delta) <= sigma * scale:
        return 'zero_compatible'
    return 'positive' if delta > 0 else 'negative'


def sky_measurement_mask(rows, sigma):
    """Select usable fits of sky lines in the stored model."""
    return (
        rows.file_load_status.eq('ok') & rows.vacuum_header.eq(True)
        & rows.sky_fit_status.eq('ok') & rows.search_boundary.eq(False)
        & np.isfinite(rows.wavelength_residual_kms)
        & np.isfinite(rows.wavelength_uncertainty_kms)
        & rows.wavelength_uncertainty_kms.gt(0)
        & rows.sky_amplitude_snr.ge(sigma) & np.isfinite(rows.sky_amplitude_snr)
    )


def measure_sky(rows, sigma):
    """Summarise each line once per field/night, retaining projection scatter."""
    if rows.duplicated(['spectrum_name', 'line_id']).any():
        raise ValueError('Duplicate sky spectrum/line key')
    eligible = sky_measurement_mask(rows, sigma)
    summaries = {}
    for line, all_rows in rows.groupby('line_id', sort=True):
        kept = all_rows.loc[eligible]
        delta = kept.wavelength_residual_kms
        base = {'arm': all_rows.arm.iat[0], 'air_angstrom': float(all_rows.air_reference_angstrom.iat[0]),
                'reference_kind': all_rows.reference_kind.iat[0], 'projections': len(all_rows),
                'eligible_projections': len(kept), 'state': 'unreliable'}
        if not kept.empty:
            lo, hi = delta.quantile([.16, .84])
            spread = float((hi - lo) / 2)
            formal = float(kept.wavelength_uncertainty_kms.median())
            med = float(delta.median())
            base.update(delta_kms=med, q16_kms=float(lo), q84_kms=float(hi),
                        scale_kms=max(spread, formal), formal_error_kms=formal,
                        amplitude_snr=float(kept.sky_amplitude_snr.median()),
                        state=signed_shift(med, max(spread, formal), sigma))
        summaries[line] = base
    return summaries


def sky_offsets_by_range(rows, fibres, edges, sigma, line_id='oi5577'):
    """Summarise one stored-sky line in each fibre range of a field night.

    ``fibres`` maps ``spectrum_name`` to an unambiguous fibre. Each range
    uses the measure_sky median and scale. A range needs at least three
    eligible projections for a scale; with fewer it is reported without one.
    Trial route of 2026-11-21 for blue shifts below 30 km/s.
    """
    kept = rows.loc[sky_measurement_mask(rows, sigma) & rows.line_id.eq(line_id)]
    kept = kept.merge(fibres[['spectrum_name', 'fibre']], on='spectrum_name', validate='many_to_one')
    kept = kept.assign(fibre_range=pd.cut(kept.fibre, edges, labels=edges[1:]))
    ranges = {}
    for label, group in kept.groupby('fibre_range', observed=True):
        delta = group.wavelength_residual_kms
        scale = np.nan
        if len(delta) > 2:
            lo, hi = delta.quantile([.16, .84])
            scale = max(float((hi - lo) / 2), float(group.wavelength_uncertainty_kms.median()))
        ranges[int(label)] = dict(projections=len(delta), delta_kms=float(delta.median()), scale_kms=scale)
    return ranges


# Trial of 2026-11-22 (Jaime): a reference night must have clean blue sky of its own.
# 2026-11-23: the "no worse than tonight" mode was dropped; max_one_off was added.
REFERENCE_SKY_LINE = 'oi5577'
REFERENCE_SKY_MIN_RANGES_NEAR_ZERO = 4
REFERENCE_SKY_MAX_RANGES_OFF = 1
REFERENCE_SKY_CHECKS = ('near_zero', 'max_one_off')


def sky_significance(line):
    """Return |median offset| / scale of one sky line on one night, or NaN."""
    delta, scale = (line or {}).get('delta_kms', np.nan), (line or {}).get('scale_kms', np.nan)
    if not np.isfinite([delta, scale]).all() or scale <= 0:
        return np.nan
    return abs(float(delta)) / float(scale)


def reference_sky_check(reference_sky, tonight_sky, sigma, mode):
    """Test a candidate reference night's own [O I] 5577 against the laboratory wavelength.

    A fibre range is measured when it has a scale (at least three sky spectra),
    and off when its median offset is beyond ``sigma`` x scale from zero.
    ``near_zero``: at least four measured ranges are within ``sigma`` x scale,
    so a range without enough sky spectra counts against the night.
    ``max_one_off``: at most one measured range is off; ranges without enough
    sky spectra are ignored, leaving the whole-night oxygen check to decide.
    Tonight's whole-night offset in units of its scale is reported for reference.
    """
    if mode not in REFERENCE_SKY_CHECKS:
        raise ValueError(f'Unknown reference sky check {mode!r}')
    line = (reference_sky or {}).get(REFERENCE_SKY_LINE, {})
    ranges = line.get('range_offsets')
    if ranges is None and np.isfinite(line.get('delta_kms', np.nan)):
        raise ValueError('The reference sky check needs [O I] 5577 fibre-range offsets')
    measured = [r for r in (ranges or {}).values() if np.isfinite(r['scale_kms'])]
    near = int(sum(abs(r['delta_kms']) <= sigma * r['scale_kms'] for r in measured))
    off = len(measured) - near
    near_zero = near >= REFERENCE_SKY_MIN_RANGES_NEAR_ZERO
    max_one_off = off <= REFERENCE_SKY_MAX_RANGES_OFF
    return dict(sky_ranges_near_zero=near, sky_ranges_off=off, sky_sigma=sky_significance(line),
                tonight_sky_sigma=sky_significance((tonight_sky or {}).get(REFERENCE_SKY_LINE, {})),
                sky_near_zero=bool(near_zero), sky_max_one_off=bool(max_one_off),
                sky_reference_ok=bool(near_zero if mode == 'near_zero' else max_one_off))


def oxygen_state(lines, arm, sigma):
    anchors = [lines.get(line, {}) for line in OXYGEN_ANCHORS[arm]]
    if any(line.get('reference_kind') != 'atomic_line' or line.get('arm') != arm for line in anchors):
        return 'unassessed'
    states = [line['state'] for line in anchors]
    if len(set(states)) != 1:
        return 'inconclusive'
    if len(anchors) == 2 and states[0] in ('positive', 'negative'):
        first, second = anchors
        if abs(first['delta_kms'] - second['delta_kms']) > sigma * np.hypot(
            first['scale_kms'], second['scale_kms']
        ):
            return 'inconclusive'
    return states[0]


def na_profile_support(wave, flux, ivar, rv, sigma):
    """Check absorption at both saved centres with a fixed-width local template.

    This only estimates depths and a continuum. The saved Na RV is held fixed.
    """
    lower, upper = NA_CHECK_WINDOW_AIR
    good = (
        np.isfinite(wave) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
        & (wave > lower) & (wave < upper)
    )
    wave, flux, ivar = wave[good], flux[good], ivar[good]
    centres = np.asarray(NA_LINES_AIR) * (1 + rv / C_KMS)
    width = 1.25  # Angstrom, approximate instrumental Gaussian sigma at Na D.
    result = {'native_pixels': len(wave), 'template_sigma_angstrom': width}
    if (
        len(wave) <= 4 or (np.abs(wave[:, None] - centres) <= width).sum(axis=0).min() == 0
        or not (wave < centres[0] - 2 * width).any()
        or not (wave > centres[1] + 2 * width).any()
    ):
        return {**result, 'profile_state': 'insufficient_coverage'}
    templates = np.exp(-0.5 * ((wave[:, None] - centres) / width) ** 2)
    model = np.column_stack((np.ones(len(wave)), wave - centres.mean(), -templates))
    weight = np.sqrt(ivar)
    design = model * weight[:, None]
    coefficients, _, rank, _ = np.linalg.lstsq(design, flux * weight, rcond=None)
    if rank != model.shape[1]:
        return {**result, 'profile_state': 'insufficient_coverage'}
    residual = (flux - model @ coefficients) * weight
    scatter = max(1., float(residual @ residual / (len(wave) - rank)))
    errors = np.linalg.norm(np.linalg.pinv(design), axis=1) * np.sqrt(scatter)
    significance = coefficients[2:] / errors[2:]
    return {**result, 'depth_snr': significance.tolist(),
            'profile_state': 'supported' if (significance >= sigma).all() else 'unreliable'}


def na_visit(row, pixels, sigma):
    if row is None or pixels is None:
        return {'state': 'unassessed'}
    saved = (row.na_warning_reasons, row.na_posterior_warning, row.na_quality_flag,
             row.posterior_method, row.na_chains_rejected)
    scoped = scope_na_visit(*(None if pd.isna(value) else value for value in saved))
    rv, *errors = np.asarray([row.minato_rv, row.minato_rv_err_minus, row.minato_rv_err_plus], dtype=float)
    good = np.isfinite([rv, *errors]).all() and min(errors) > 0
    if not good:
        return {'state': 'unreliable', **scoped}
    profile = na_profile_support(*pixels, rv, sigma)
    return {
        'state': 'supported' if (profile['profile_state'] == 'supported'
                                 and scoped['na_local_posterior_warning'] is False
                                 and scoped['na_local_posterior_method'] in NA_RV_METHODS)
        else 'unreliable',
        'rv_kms': float(rv), 'error_minus_kms': float(errors[0]), 'error_plus_kms': float(errors[1]),
        **scoped, **profile,
    }


def assess_na_warning_trial(visit, sigma, *, asymmetry_warning_ratio=NA_ASYMMETRY_WARNING_RATIO,
                            allow_broad_na_shift=True):
    """Apply v3.2 warning defaults while retaining the original fit warnings."""
    if 'rv_kms' not in visit or (asymmetry_warning_ratio is None and not allow_broad_na_shift):
        return visit
    saved_reasons = visit['na_local_warning_reasons']
    warnings = set(saved_reasons.split(';')) - {''}
    blocking = warnings.copy()
    ratio = max(visit['error_minus_kms'], visit['error_plus_kms']) / min(
        visit['error_minus_kms'], visit['error_plus_kms']
    )
    if asymmetry_warning_ratio is not None:
        warnings = asymmetry_warnings(warnings, ratio, asymmetry_warning_ratio)
        blocking.discard('ASYMMETRIC_ERRORS')

    state = 'unreliable'
    if visit['na_local_posterior_method'] in NA_RV_METHODS:
        if visit['profile_state'] == 'supported' and not blocking:
            state = 'supported'
        elif allow_broad_na_shift and blocking == {'BROAD_POSTERIOR'}:
            depths = visit.get('depth_snr', ())
            # Require sampled lines and continuum, absorption at both
            # centres, and at least one line that clears the usual check.
            if len(depths) == 2 and min(depths) > 0 and max(depths) >= sigma:
                state = 'conditional_shift'
    return {**visit, 'state': state, 'na_asymmetry_ratio': ratio,
            'na_saved_local_warning_reasons': saved_reasons,
            'na_local_warning_reasons': ';'.join(sorted(warnings)),
            'na_local_posterior_warning': bool(warnings)}


def na_change(current, reference, sigma):
    states = {current['state'], reference['state']}
    conditional = states == {'supported', 'conditional_shift'}
    if states != {'supported'} and not conditional:
        return {'state': 'unassessed' if 'unassessed' in (current['state'], reference['state']) else 'unreliable'}
    delta = current['rv_kms'] - reference['rv_kms']
    error = float(np.hypot(max(current['error_minus_kms'], current['error_plus_kms']),
                           max(reference['error_minus_kms'], reference['error_plus_kms'])))
    change = {'state': signed_shift(delta, error, sigma), 'delta_kms': delta, 'scale_kms': error}
    if conditional:
        change['requires_sky_and_peers'] = True
    return change


def stellar_rv_difference(left, right):
    """Return the difference and combined quoted error for two stellar RVs."""
    if left is None or right is None:
        return None
    rv = np.asarray([left.minato_rv, right.minato_rv], dtype=float)
    errors = np.asarray([left.minato_rv_err, right.minato_rv_err], dtype=float)
    if not (np.isfinite(rv).all() and np.isfinite(errors).all() and (errors > 0).all()):
        return None
    return {'delta_kms': float(rv[0] - rv[1]), 'scale_kms': float(np.hypot(*errors))}


def strong_arm_disagreement(gap):
    return gap is not None and abs(gap['delta_kms']) >= max(
        ARM_DISAGREEMENT_MIN_KMS, ARM_DISAGREEMENT_MIN_X * gap['scale_kms']
    )


def target_rv_use(gap, blue_change, red_change, na, sigma):
    """Decide whether the target's own measurements require withholding its RV."""
    evidence = {'blue_minus_red': gap, 'blue_change': blue_change,
                'red_change': red_change, 'na_change': na}
    if gap is None:
        return dict(evidence, state='unassessed', reason='missing_stellar_arm_rv')
    if not strong_arm_disagreement(gap):
        return dict(evidence, state='not_triggered', reason='no_strong_blue_red_disagreement')
    if blue_change is None or red_change is None or na is None:
        return dict(evidence, state='unassessed', reason='missing_supported_target_comparison')
    if na.get('requires_sky_and_peers') or na['state'] in ('unassessed', 'unreliable'):
        return dict(evidence, state='unassessed', reason='na_change_requires_more_evidence')

    blue_state = signed_shift(blue_change['delta_kms'], blue_change['scale_kms'], sigma)
    # Stellar motion and wavelength-dependent faults can change the relative amplitudes.
    blue_same_direction = blue_state in ('positive', 'negative') and blue_state == na['state']
    red_differs = (
        abs(red_change['delta_kms'] - na['delta_kms'])
        > sigma * np.hypot(red_change['scale_kms'], na['scale_kms'])
    )
    if blue_same_direction and red_differs:
        return dict(evidence, state='withhold', reason='blue_red_disagreement_with_na_shift')
    return dict(evidence, state='not_triggered', reason='na_does_not_isolate_blue_shift')


def pair_rvs(visits, now, ref, target):
    """Pair like estimators at both visits and exclude the reviewed target."""
    columns = ['SDSS_ID', 'rv', 'error']
    good = np.isfinite(visits.rv) & np.isfinite(visits.error) & visits.error.gt(0)
    rows = visits.loc[good & visits.SDSS_ID.ne(target) & visits.mjd.isin([now, ref])]
    # A duplicate star/night is ambiguous as a single repeat-star vote.
    rows = rows.loc[~rows.duplicated(['SDSS_ID', 'mjd'], keep=False)]
    pairs = rows.loc[rows.mjd.eq(now), columns].merge(
        rows.loc[rows.mjd.eq(ref), columns], on='SDSS_ID', suffixes=('_now', '_ref'), validate='one_to_one',
    )
    return pairs.assign(delta_kms=pairs.rv_now - pairs.rv_ref,
                        error_kms=np.hypot(pairs.error_now, pairs.error_ref))


def peer_evidence(pairs, sigma, coverage):
    if len(pairs) < 2:
        return {'state': 'unassessed', 'peers': len(pairs)}
    values = pairs.delta_kms
    centre = float(values.median())
    error = float(pairs.error_kms.median())
    required = int(np.ceil(coverage * len(pairs)))
    # The bound must be exceeded by at least the requested number of peers.
    margin = np.sort(np.sign(centre) * values - pairs.error_kms)
    bound = float(margin[len(pairs) - required])
    direction = signed_shift(centre, error, sigma)
    state = direction if direction in ('positive', 'negative') and bound > 0 else 'no_broad_shift'
    lo, hi = values.quantile([.16, .84])
    return {'state': state, 'peers': len(pairs), 'median_kms': centre, 'median_error_kms': error,
            'q16_kms': float(lo), 'q84_kms': float(hi), 'signed_coverage_margin_kms': bound,
            'positive': int(values.gt(0).sum()), 'required_peers': required}


def calibration_checks(sky, reference_sky, na, peers, sigma):
    """Corroborate an arm shift using shared sky-model evidence.

    A zero-compatible oxygen line describes the shared model at that
    wavelength. Stellar RV use and arm recovery require their own evidence.
    """
    blue, red = (oxygen_state(sky, arm, sigma) for arm in ARMS)
    blue_peer, red_peer = (peers[arm]['state'] for arm in ARMS)
    directions = ('positive', 'negative')
    # Blue sky and Na probe longward of the blue photospheric lines in the
    # development fits. The arm peers test whether the stellar RVs also shift.
    agreement = None
    if blue in directions and na['state'] in directions and 'oi5577' in reference_sky:
        line, reference = sky['oi5577'], reference_sky['oi5577']
        sky_change = line['delta_kms'] - reference['delta_kms']
        scale = np.linalg.norm([line['scale_kms'], reference['scale_kms'], na['scale_kms']])
        agreement = blue == na['state'] and abs(sky_change - na['delta_kms']) <= sigma * scale
        agreement = bool(agreement)
    blue_failure = agreement and blue == blue_peer
    conditional_na = na.get('requires_sky_and_peers', False)
    blue_na_state = 'unreliable' if conditional_na and not blue_failure else na['state']
    # Na does not directly assess red. Require both red oxygen lines plus red peers.
    red_failure = red in directions and red == red_peer
    reject_field = blue_failure and red_failure
    return {
        'blue': {'sky': blue, 'repeat_stars': blue_peer, 'na': blue_na_state,
                 'na_sky_shift_agreement': agreement,
                 'calibration': ('fault_supported' if blue_failure else 'regional_shift_supported'
                                 if agreement and not conditional_na else 'no_corroborated_shift')},
        'red': {'sky': red, 'repeat_stars': red_peer, 'na': 'not_applicable',
                'na_sky_shift_agreement': None,
                'calibration': ('fault_supported' if red_failure else 'regional_shift_supported'
                                if red in directions else 'no_corroborated_shift')},
        'scope': 'field_mjd' if reject_field else 'field_arm_evidence',
        'field_rejection': 'rejected' if reject_field else 'unassessed',
    }
