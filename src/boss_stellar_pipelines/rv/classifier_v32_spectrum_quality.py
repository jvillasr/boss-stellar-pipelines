"""Assess fitted-line S/N, weighted spikes and missing cores on native stellar pixels."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from astropy.io import fits
from scipy.ndimage import median_filter

from boss_stellar_pipelines.rv.check_saved_calibration_v32 import fitted_centres
from boss_stellar_pipelines.rv.epoch_rv_routing import snr_warning
from boss_stellar_pipelines.rv.stellar_profile_support_v3 import (
    FAMILY_AGGREGATE_EXCLUSIONS, STELLAR_LINES, load_normalised_spectrum_hdf5,
    shifted_air_wavelength, vacuum_to_air,
)


RAW_PIXEL_FAILURE = 'weighted_raw_spike_and_missing_line_core'
EFFECTIVE_SNR_FAILURE = 'fitted_line_median_effective_snr_below_5'
EFFECTIVE_SNR_REJECT_BELOW = 5.0
MIN_SCATTER_PAIRS = 8


def window_effective_snr(wave, flux, usable, low, high, spacing):
    """Estimate S/N at unit continuum from adjacent usable native pixels in one window."""
    start = np.searchsorted(wave, low, side='right')
    stop = np.searchsorted(wave, high, side='left')
    window = slice(start, stop)
    valid = usable[window]
    pairs = valid[:-1] & valid[1:] & (np.diff(np.log(wave[window])) < 1.5 * spacing)
    differences = np.diff(flux[window])[pairs]
    n = len(differences)
    if n < MIN_SCATTER_PAIRS:
        return n, np.nan
    scatter = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2)
    return n, 1 / scatter if np.isfinite(scatter) and scatter > 0 else np.nan


def fitted_line_effective_snr(arm, fit, wave, flux, use, spacing):
    """Give each measurable fitted line in this arm one contribution to the median."""
    values = []
    line_ids = {str(int(centre)) for centre in fitted_centres(fit)}
    for line_id in line_ids - FAMILY_AGGREGATE_EXCLUSIONS.get(arm, frozenset()):
        line = STELLAR_LINES.get(line_id)
        if line is not None:
            _, snr = window_effective_snr(wave, flux, use, line.window_lo_air_angstrom,
                                          line.window_hi_air_angstrom, spacing)
            if np.isfinite(snr):
                values.append(snr)
    return (float(np.median(values)) if values else None), len(values)


def reduced_spectrum_paths(archives, epochs):
    """Resolve reduced spectra from the same archive manifests used for sky checks."""
    paths = {}
    for manifest, _ in archives:
        source = pq.ParquetFile(manifest)
        if 'raw_path' not in source.schema_arrow.names:
            continue
        rows = pq.read_table(manifest, columns=['spectrum_name', 'raw_path'],
                             filters=[('spectrum_name', 'in', sorted(epochs))],
                             use_threads=False, pre_buffer=False).to_pylist()
        for row in rows:
            if row['raw_path']:
                paths[row['spectrum_name']] = Path(row['raw_path'])
    return paths


def flagged_raw_spikes(flux, ivar, or_mask):
    """Use the established HotStarsBOSS raw-pixel spike detector on reduced flux."""
    support = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    pixels = np.flatnonzero(support)
    if not pixels.size:
        return np.zeros_like(support)
    filled = np.interp(np.arange(flux.size), pixels, flux[pixels])
    local = median_filter(filled, size=101, mode='nearest')
    scatter = 1.4826 * median_filter(np.abs(filled - local), size=101, mode='nearest')
    deviation = np.abs(flux - local)
    raw_snr = deviation * np.sqrt(np.clip(ivar, 0, None))
    return support & (or_mask != 0) & (deviation > 6 * np.maximum(np.abs(local), scatter)) & (raw_snr > 10)


def inspect_fitted_windows(fit, wave, use, spikes, *, arm_snr=None):
    """Find weighted spikes and gaps around the centres predicted by the saved RV."""
    lines = [STELLAR_LINES.get(str(int(line))) for line in fitted_centres(fit)]
    if not lines or None in lines or fit.minato_rv is None or not np.isfinite(fit.minato_rv):
        return {'state': 'unassessed', 'reason': 'missing_fit_windows_or_rv'}
    weighted_spikes = {}
    missing_line_cores = {}
    for line in lines:
        low, high = line.window_lo_air_angstrom, line.window_hi_air_angstrom
        if spikes is not None:
            spike_waves = wave[spikes & use & (wave > low) & (wave < high)]
            if len(spike_waves):
                weighted_spikes[line.line_id] = spike_waves.tolist()
        centre = shifted_air_wavelength(line.centre_air_angstrom, fit.minato_rv)
        right = int(np.searchsorted(wave, centre))
        if 0 < right < len(wave) and low < wave[right - 1] and wave[right] < high:
            if not use[right - 1:right + 1].any():
                missing_line_cores[line.line_id] = centre

    reasons = []
    if any(spike != gap for spike in weighted_spikes for gap in missing_line_cores):
        reasons.append(RAW_PIXEL_FAILURE)
    if snr_warning(arm_snr) == 'strong':
        if weighted_spikes:
            reasons.append('low_snr_and_weighted_raw_spike')
        if missing_line_cores:
            reasons.append('low_snr_and_missing_line_core')
    return {
        'state': 'fail' if reasons else 'no_failure_detected',
        'reason': reasons[0] if reasons else None,
        'rejection_reasons': reasons,
        'weighted_spike_air_angstrom': weighted_spikes,
        'missing_core_air_angstrom': missing_line_cores,
    }


def inspect_saved_spectrum(epoch, arm_fits, spectra_root, reduced_path, *, snr_by_arm=None,
                           check_effective_snr=True):
    """Compare reduced and fit-input pixels once per visit, with no refitting."""
    def unassessed(reason):
        return {arm: {'state': 'unassessed', 'reason': reason} for arm in arm_fits}

    if not arm_fits:
        return {}
    normalised_path = spectra_root / f"{epoch.split('-')[1]}.h5"
    try:
        spectrum = load_normalised_spectrum_hdf5(normalised_path, epoch)
    except (OSError, KeyError, ValueError):
        return unassessed('unreadable_normalised_spectrum')
    wave = spectrum['wavelength_air']
    if len(wave) < 2 or wave[0] <= 0 or not np.isfinite(wave).all() or np.any(np.diff(wave) <= 0):
        return unassessed('native_grid_mismatch')
    spacing = np.median(np.diff(np.log(wave)))
    use = np.isfinite(spectrum['flux']) & np.isfinite(spectrum['ivar']) & (spectrum['ivar'] > 0)
    spikes, missing = None, 'missing_reduced_spectrum'
    if reduced_path is not None and reduced_path.is_file():
        try:
            with fits.open(reduced_path, memmap=False) as handle:
                raw = handle['COADD'].data
                raw_wave = vacuum_to_air(10 ** np.asarray(raw['LOGLAM'], dtype=float))
                if np.array_equal(raw_wave, wave):
                    spikes = flagged_raw_spikes(raw['FLUX'].astype(float), raw['IVAR'].astype(float), raw['OR_MASK'])
                else:
                    missing = 'native_grid_mismatch'
        except (OSError, KeyError, ValueError):
            missing = 'unreadable_reduced_spectrum_or_mask'
    results = {}
    for arm, fit in arm_fits.items():
        result = inspect_fitted_windows(fit, wave, use, spikes, arm_snr=(snr_by_arm or {}).get(arm))
        if spikes is None:
            result['spike_check_unavailable'] = missing
            if result['state'] == 'no_failure_detected':
                result.update(state='unassessed', reason=missing)
        if check_effective_snr:
            median, count = fitted_line_effective_snr(arm, fit, wave, spectrum['flux'], use, spacing)
            result.update(fitted_line_median_effective_snr=median, measurable_snr_lines=count)
            if median is not None and median < EFFECTIVE_SNR_REJECT_BELOW:
                result.setdefault('rejection_reasons', []).append(EFFECTIVE_SNR_FAILURE)
                if result['state'] != 'fail':
                    result.update(state='fail', reason=EFFECTIVE_SNR_FAILURE)
        results[arm] = result
    return results
