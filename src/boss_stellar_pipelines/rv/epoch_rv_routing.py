"""Route an epoch using explicit evidence about its saved RV measurements."""

import json
import math

import numpy as np

from boss_stellar_pipelines.rv.epoch_outlier_classifier_v3_core import parse_boolean


FAMILIES = ('full', 'blue', 'red')
CHECKS = ('spectrum_quality', 'fit_quality', 'wavelength_calibration')
RECOVERY_CHECKS = ('na', 'sky', 'repeat_stars')
RV_COLUMNS = ('mean_rv', 'rv_err_minus', 'rv_err_plus')
SCATTER_WARNING = 'STATIONARY_SCATTER'
CHECK_STATES = (None, 'pass', 'fail', 'unreliable', 'not_applicable')


def snr_warning(value):
    if value is None or value == '' or not math.isfinite(float(value)):
        return 'unassessed'
    snr = float(value)
    return 'strong' if snr < 10 else 'mild' if snr < 20 else 'none'


def scope_na_visit(reasons, warning, quality, method, chains_rejected):
    """Undo the archived scatter-only relabel without approving the Na mode."""
    tokens = set((reasons or '').split(';')) - {''}
    if not tokens and (parse_boolean(warning) or quality == 'POSTERIOR_WARNING'):
        tokens.add('POSTERIOR_WARNING_WITHOUT_REASON')
    scatter = SCATTER_WARNING in tokens
    local = tokens - {SCATTER_WARNING}
    local_method = (method or '').removeprefix('CHAIN-FILTERED+')
    if scatter and local_method == 'AMBIGUOUS':
        local_method = 'MODE-STATIONARY'
    return {
        'na_stationary_scatter': scatter,
        'na_local_warning_reasons': ';'.join(sorted(local)),
        'na_local_posterior_warning': bool(local) if (tokens or quality or local_method) else None,
        'na_local_posterior_method': local_method or None,
        'na_local_mode_requires_validation': local_method in ('MODE-STATIONARY', 'MODE-AWARE'),
        'na_joint_chain_filtered': (
            (chains_rejected or 0) > 0
            or quality == 'CHAIN_FILTERED'
            or (method or '').startswith('CHAIN-FILTERED+')
        ),
    }


def read_assessments(path, keys):
    """Read optional independently reviewed inputs with exact visit keys and provenance."""
    if path is None:
        return {}, {}, None
    data = json.loads(path.read_text())
    source = data['source']
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Document the independent assessment source')
    rows = {}
    for row in data.get('visits', []):
        key = (row['SDSS_ID'], row['epoch'])
        if key not in keys or key in rows:
            raise ValueError(f'Assessment key missing from selection or duplicated: {key}')
        for family, checks in row.get('families', {}).items():
            if family not in FAMILIES or set(checks) - set((*CHECKS, *RECOVERY_CHECKS)):
                raise ValueError(f'Unknown family or check in assessment for {key}: {family}')
            if any(value not in CHECK_STATES for value in checks.values()):
                raise ValueError(f'Invalid assessment state for {key}: {family}')
        rows[key] = row
    emission = data.get('emission_by_star', {})
    if set(emission) - {star for star, _ in keys} or any(
        flag is not None and not isinstance(flag, bool) for flag in emission.values()
    ):
        raise ValueError('Emission assessments must be per selected star and true, false or null')
    return rows, emission, source


def route_visit(families, *, emission=None, warnings=(), retain_full=False,
                legacy_full_rejected=False, suspect_wavelength_fault=False,
                additional_rejection_reasons=None):
    """Choose full or a supported arm. Check states come from assessed evidence."""
    if emission not in (None, True, False):
        raise ValueError('Emission assessment must be true, false or unknown')
    wavelength_fault = suspect_wavelength_fault or any(
        families[family].get('wavelength_calibration') == 'fail' for family in FAMILIES
    )
    additional_rejection_reasons = additional_rejection_reasons or {}
    outcomes, failures, recovery_gaps = {}, {}, {}
    for family in FAMILIES:
        row = families[family]
        for check in (*CHECKS, *RECOVERY_CHECKS):
            if row.get(check) not in CHECK_STATES:
                raise ValueError(f'Invalid {family} {check} assessment: {row[check]}')
        reasons = [check for check in CHECKS if row.get(check) == 'fail']
        reasons.extend(additional_rejection_reasons.get(family, ()))
        rv = np.asarray([row.get(column, np.nan) for column in RV_COLUMNS], dtype=float)
        scalar_error = row.get('rv_err', 1.0)
        if (not np.isfinite(rv).all() or min(rv[1:]) <= 0
                or scalar_error is None or not math.isfinite(scalar_error) or scalar_error <= 0):
            reasons.append('rv_unavailable')
        if family == 'full' and legacy_full_rejected and not reasons:
            reasons.append('legacy_full_rejection')
        if reasons:
            failures[family] = reasons
            outcomes[family] = 'fail'
            continue

        supported = all(row.get(check) == 'pass' for check in CHECKS[:2])
        if family == 'full':
            baseline_supported = retain_full and all(
                row.get(check) != 'unreliable' for check in CHECKS[:2]
            )
            supported = (supported or baseline_supported) and (
                not wavelength_fault or row.get('wavelength_calibration') == 'pass'
            )
        elif wavelength_fault:
            gaps = [check for check in RECOVERY_CHECKS if row.get(check) != 'pass']
            if gaps:
                recovery_gaps[family] = gaps
            supported = supported and not gaps
        outcomes[family] = 'pass' if supported else 'unassessed'

    selected = 'full' if outcomes['full'] == 'pass' else None
    if outcomes['full'] == 'fail':
        eligible = [arm for arm in FAMILIES[1:] if outcomes[arm] == 'pass']
        if len(eligible) == 1 and 'unassessed' not in outcomes.values():
            selected = eligible[0]

    warning_reasons = list(warnings)
    if selected in FAMILIES[1:]:
        warning_reasons.append('using_surviving_arm')
    if emission is True:
        warning_reasons.append('emission')
    if selected:
        status = 'usable_with_warning' if warning_reasons else 'usable'
    else:
        status = 'non_usable' if all(state == 'fail' for state in outcomes.values()) else 'indeterminate'
    return {
        'status': status,
        'rv_source': selected,
        **{column: families[selected][column] if selected else None for column in RV_COLUMNS},
        'family_outcomes': outcomes,
        'rejection_reasons_by_family': failures,
        'arm_recovery_checks_pending': recovery_gaps,
        'warnings': warning_reasons,
        'emission': emission,
        'exclude_from_binary_inference_for_emission': emission,
    }
