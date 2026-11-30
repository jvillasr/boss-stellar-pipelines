"""Run the v3.1 stellar quality checks and v3.2 wavelength checks together.

Inputs are per-visit blue, red and joint stellar RVs, available sodium RVs,
a visit manifest, population labels, saved spectra and sky measurements.
The command assesses requested visits and propagates new field-arm flags to
all saved fits on affected nights. It writes a new validation output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from boss_stellar_pipelines.rv.build_epoch_outlier_classifier_v3 import build_epoch_evidence_base, fingerprint
from boss_stellar_pipelines.rv.check_saved_calibration_v32 import (
    add_wavelength_arguments, read_wavelength_inputs, requested_visits, run_wavelength_checks,
    write_wavelength_evidence,
)
from boss_stellar_pipelines.rv.classifier_v32_spectrum_quality import (
    EFFECTIVE_SNR_REJECT_BELOW, MIN_SCATTER_PAIRS, inspect_saved_spectrum, reduced_spectrum_paths,
)
from boss_stellar_pipelines.rv.epoch_outlier_classifier_v3_core import (
    V3Thresholds, classify_measurement_validity, fit_failure_masks, parse_boolean,
)
from boss_stellar_pipelines.rv.epoch_rv_routing import CHECKS, FAMILIES, read_assessments, route_visit, snr_warning


VISIT_KEY = ['SDSS_ID', 'field', 'mjd']
ARM_SNR_BANDS = {'blue': 'g', 'red': 'r'}
ARM_SNR_REJECT_BELOW = 5.0
RV_FIELDS = {'mean_rv': 'minato_rv', 'rv_err': 'minato_rv_err',
             'rv_err_minus': 'minato_rv_err_minus', 'rv_err_plus': 'minato_rv_err_plus'}
FULL_SPECTRUM_FAILURES = {'severe_full_spectral_coverage_failure',
                          'independently_validated_full_spectral_pathology'}
FULL_NO_MEASUREMENT = {'missing_or_invalid_full_rv', 'missing_or_invalid_full_rv_error',
                       'independently_validated_no_valid_full_measurement'}


def read_stellar_quality(fit_path, manifest_path, population_path, cases, fits):
    """Rebuild v3.1 stellar checks from source measurements, including partial fits."""
    requested = pd.DataFrame(cases, columns=VISIT_KEY)
    scope = requested[['field', 'mjd']].drop_duplicates()
    observed = fits[VISIT_KEY].drop_duplicates().merge(scope, on=['field', 'mjd'])
    candidate_keys = pd.concat([requested, observed], ignore_index=True).drop_duplicates()
    valid, missing, _, _ = build_epoch_evidence_base(
        fit_path, manifest_path, population_path, None,
        star_ids=set(candidate_keys.SDSS_ID), retain_partial_fits=True,
    )
    missing['measurement_evidence_complete'] = False
    missing['measurement_evidence_missing_components'] = 'no_valid_full_measurement'
    missing['no_valid_full_measurement_evidence'] = True
    visits = pd.concat([valid, missing], ignore_index=True, sort=False)
    # The new field checks below supply calibration evidence. The v3.1
    # classification here is the local spectrum and fit decision.
    visits = classify_measurement_validity(visits, write_legacy_aliases=False)
    for family in ('blue', 'red'):
        for check, mask in fit_failure_masks(visits, family, V3Thresholds()).items():
            visits[f'{family}_failed_{check}'] = mask
    visits = visits.rename(columns={'field_id': 'field', 'mjd_id': 'mjd'})
    visits = visits.merge(candidate_keys, on=VISIT_KEY, validate='one_to_one')
    missing_keys = requested.merge(visits[VISIT_KEY], on=VISIT_KEY, how='left', indicator=True)
    if missing_keys['_merge'].ne('both').any():
        raise ValueError('Requested visits absent from the production manifest: '
                         f'{missing_keys.loc[missing_keys["_merge"].ne("both"), VISIT_KEY].to_dict("records")}')
    return visits


def clean_arms(families, additional_rejection_reasons, wavelength_arms):
    """Arms whose checks ran and found nothing: no failed spectrum, fit or wavelength check, and the
    field-night wavelength checks report no corroborated shift and need no arm recovery."""
    return [
        arm for arm in ('blue', 'red')
        if not any(families[arm].get(check) == 'fail' for check in CHECKS)
        and not additional_rejection_reasons[arm]
        and wavelength_arms.get(arm, {}).get('calibration') == 'no_corroborated_shift'
        and wavelength_arms.get(arm, {}).get('recovery') == 'not_applicable'
    ]


def classify_visit(row, wavelength, assessment=None, emission=None, *, native_quality=None,
                   accept_clean_arms=False):
    """Combine the inherited quality decision and applicable wavelength faults.

    With ``accept_clean_arms``, an arm whose checks found nothing counts as passing its spectrum and fit
    checks, so a surviving arm can be selected when the other arm fails. Reviewed assessments still win.
    """
    reviewed = (assessment or {}).get('families', {})
    hard_reasons = set(filter(None, row.measurement_hard_failure_reasons.split(';')))
    full_reasons = set(filter(None, row.measurement_validity_reasons.split(';')))
    families = {
        family: {**reviewed.get(family, {}),
                 **{key: getattr(row, f'{family}_{column}') for key, column in RV_FIELDS.items()}}
        for family in FAMILIES
    }
    quality_reasons = {'full': sorted(full_reasons), 'blue': [], 'red': []}
    additional_rejection_reasons = {family: [] for family in FAMILIES}
    native_quality = native_quality or {}
    full = families['full']
    if hard_reasons & FULL_SPECTRUM_FAILURES:
        full['spectrum_quality'] = 'fail'
    fit_failures = hard_reasons - FULL_SPECTRUM_FAILURES - FULL_NO_MEASUREMENT
    if fit_failures:
        full['fit_quality'] = 'fail'
        if 'severe_full_rv_uncertainty_pathology' in fit_failures:
            additional_rejection_reasons['full'].append('rv_uncertainty')
    elif not row.measurement_usable and full.get('fit_quality') != 'fail':
        full['fit_quality'] = 'unreliable'

    snr = {band: snr_warning(getattr(row, f'snr_{band}')) for band in 'ugriz'}
    for arm, band in ARM_SNR_BANDS.items():
        if snr[band] != 'unassessed' and float(getattr(row, f'snr_{band}')) < ARM_SNR_REJECT_BELOW:
            families[arm]['spectrum_quality'] = 'fail'
            quality_reasons[arm].append('band_snr_below_5')
            additional_rejection_reasons[arm].append('band_snr_below_5')
        native = native_quality.get(arm, {})
        if native.get('state') == 'fail':
            families[arm]['spectrum_quality'] = 'fail'
            reasons = native.get('rejection_reasons') or [native['reason']]
            quality_reasons[arm].extend(reasons)
            additional_rejection_reasons[arm].extend(reasons)
        if getattr(row, f'{arm}_failed_coverage'):
            families[arm]['spectrum_quality'] = 'fail'
            quality_reasons[arm].append('severe_spectral_coverage_failure')
        for check in ('rv_uncertainty', 'posterior', 'rv_boundary'):
            if getattr(row, f'{arm}_failed_{check}'):
                families[arm]['fit_quality'] = 'fail'
                quality_reasons[arm].append(check)
        if getattr(row, f'{arm}_failed_rv_uncertainty'):
            additional_rejection_reasons[arm].append('rv_uncertainty')

    target_withheld = row.target_rv_use == 'withhold'
    target_blue_fault = target_withheld and row.target_rv_reason == 'blue_red_disagreement_with_na_shift'
    wavelength_arms = (wavelength or {}).get('arms', {})
    affected = {
        arm for arm in ('blue', 'red')
        if getattr(row, f'field_withhold_{arm}') or wavelength_arms.get(arm, {}).get('calibration') == 'fault_supported'
        or (arm == 'blue' and target_blue_fault)
    }
    for arm in affected:
        families[arm]['wavelength_calibration'] = 'fail'
    if affected or row.field_withhold_full or target_withheld or (wavelength or {}).get('full_calibration') == 'fault_supported':
        full['wavelength_calibration'] = 'fail'

    for arm in ('blue', 'red'):
        if any(families[arm].get(check) == 'fail' for check in CHECKS):
            additional_rejection_reasons['full'].append(f'{arm}_arm_failed')

    passed_automatically = []
    if accept_clean_arms:
        for arm in clean_arms(families, additional_rejection_reasons, wavelength_arms):
            for check in CHECKS[:2]:
                if families[arm].get(check) is None:
                    families[arm][check] = 'pass'
            if all(families[arm].get(check) == 'pass' for check in CHECKS[:2]):
                passed_automatically.append(arm)

    warnings = list(filter(None, row.measurement_warning_reasons.split(';')))
    decision = route_visit(
        families, emission=emission, warnings=warnings,
        retain_full=bool(row.measurement_usable),
        suspect_wavelength_fault=parse_boolean((assessment or {}).get('suspect_wavelength_fault')),
        additional_rejection_reasons=additional_rejection_reasons,
    )
    source = decision['rv_source']
    automatic = {'arms_passed_automatically': passed_automatically} if accept_clean_arms else {}
    return {
        **{key: getattr(row, key) for key in ['epoch', *VISIT_KEY]},
        'v31_local_label': row.measurement_validity_label,
        'v31_local_use_full_rv': bool(row.measurement_usable),
        'v31_local_primary_reason': row.measurement_validity_primary_reason,
        'spectrum_fit_reasons_by_family': quality_reasons,
        'native_spectrum_quality_by_arm': native_quality,
        'wavelength_target_state': row.target_rv_use,
        'wavelength_target_reason': row.target_rv_reason,
        'wavelength_withheld_arms': sorted(affected),
        **{f'field_withhold_{family}': getattr(row, f'field_withhold_{family}') for family in FAMILIES},
        **decision,
        'rv_err': families[source]['rv_err'] if source else None,
        'full_rv_withheld': source != 'full',
        'snr_g': row.snr_g, 'snr_r': row.snr_r,
        **{f'{arm}_fitted_line_median_effective_snr': native_quality.get(arm, {}).get('fitted_line_median_effective_snr')
           for arm in ARM_SNR_BANDS},
        'snr_warnings_by_band': snr,
        'independent_assessment_used': bool(assessment),
        'use_for_rv_variability': source is not None,
        **automatic,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', required=True, type=Path, help='Parquet of per-visit RV measurements and uncertainties by line set (blue, red, full, na)')
    parser.add_argument('--manifest', required=True, type=Path, help='Star manifest with aligned visit lists')
    parser.add_argument('--population', required=True, type=Path, help='Population labels by SDSS_ID (parquet)')
    parser.add_argument('--assessments', type=Path, help='Independently reviewed spectrum, fit or recovery assessments for validation')
    parser.add_argument('--reduced-spectra-root', type=Path,
                        help='Directory of cached reduced FITS by field, overriding paths from the sky manifests')
    parser.add_argument('--accept-clean-surviving-arm', action='store_true',
                        help='Trial: count an arm whose spectrum, fit and field-night wavelength checks found nothing '
                             'as passing, so it can replace a full RV rejected because the other arm failed')
    add_wavelength_arguments(parser)
    args = parser.parse_args()
    cases = requested_visits(parser, args)
    fits, sdss, sky = read_wavelength_inputs(args, cases)
    quality = read_stellar_quality(args.fits, args.manifest, args.population, cases, fits)
    evidence = run_wavelength_checks(args, cases, fits, sdss, sky, allow_unfitted_visits=True)
    _, visit_flags, results, _, _ = evidence
    decisions = quality.merge(visit_flags, on=VISIT_KEY, how='inner', validate='one_to_one')
    if len(decisions) != len(visit_flags):
        raise ValueError('Wavelength decisions lack matching quality rows in the production manifest')
    assessments, emission, source = read_assessments(args.assessments, set(zip(decisions.SDSS_ID, decisions.epoch)))
    wavelength_by_visit = {(row['SDSS_ID'], row['field'], row['mjd']): row for row in results}
    epochs = set(decisions.epoch)
    reduced_paths = reduced_spectrum_paths(args.sky, epochs) if args.reduced_spectra_root is None else {}
    arm_rows = fits.loc[fits.epoch.isin(epochs) & fits.family.isin(('blue', 'red'))]
    arms_by_visit = {
        key: {fit.family: fit for fit in group.itertuples(index=False)}
        for key, group in arm_rows.groupby(['SDSS_ID', 'epoch'], sort=False)
    }
    records = []
    for row in decisions.itertuples(index=False):
        key = (row.SDSS_ID, row.epoch)
        reduced_path = reduced_paths.get(row.epoch)
        if args.reduced_spectra_root is not None:
            field_text = row.epoch.split('-')[1]
            reduced_path = args.reduced_spectra_root / field_text / f'{row.epoch}.fits'
            if not reduced_path.exists():
                reduced_path = args.reduced_spectra_root / str(row.field) / f'{row.epoch}.fits'
        native = inspect_saved_spectrum(row.epoch, arms_by_visit.get(key, {}), args.spectra_root, reduced_path,
                                        snr_by_arm={arm: getattr(row, f'snr_{band}')
                                                    for arm, band in ARM_SNR_BANDS.items()})
        records.append(classify_visit(row, wavelength_by_visit.get((row.SDSS_ID, row.field, row.mjd)),
                                      assessments.get(key), emission.get(row.SDSS_ID), native_quality=native,
                                      accept_clean_arms=args.accept_clean_surviving_arm))
    table = pd.DataFrame(records).sort_values(['field', 'mjd', 'SDSS_ID'])
    for column in table.columns:
        if isinstance(table[column].iloc[0], (dict, list)):
            table[column] = table[column].map(json.dumps)
    summary = {
        'version': 'v3.2-validation', 'visits_requested': cases, 'n_visits': len(table),
        'fit_input': fingerprint(args.fits),
        'manifest_input': fingerprint(args.manifest),
        'population_input': fingerprint(args.population),
        'assessment_source': source,
        'assessment_input': fingerprint(args.assessments, include_sha256=True) if args.assessments else None,
        'reduced_spectra_source': str(args.reduced_spectra_root) if args.reduced_spectra_root else 'sky_manifests',
        'v31_fit_thresholds': vars(V3Thresholds()),
        'arm_snr_bands': ARM_SNR_BANDS, 'arm_snr_reject_below': ARM_SNR_REJECT_BELOW,
        'fitted_line_median_effective_snr_reject_below': EFFECTIVE_SNR_REJECT_BELOW,
        'min_adjacent_pairs_per_snr_window': MIN_SCATTER_PAIRS,
        'status_counts': table.status.value_counts().to_dict(),
        'n_with_usable_rv': int(table.use_for_rv_variability.sum()),
    }
    if args.accept_clean_surviving_arm:
        summary['accept_clean_surviving_arm'] = True
    args.output.mkdir()
    write_wavelength_evidence(args, args.output / 'wavelength', *evidence,
                              visit_flags_name='wavelength_visit_flags.csv')
    table.to_parquet(args.output / 'visit_rv_use.parquet', index=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.output / 'visit_rv_use.parquet'),
                      'n_visits': len(table), 'status_counts': summary['status_counts']}, indent=2))


if __name__ == '__main__':
    main()
