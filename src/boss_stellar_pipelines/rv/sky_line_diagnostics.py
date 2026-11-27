#!/usr/bin/env python
"""Reusable night-sky diagnostics for BOSS lite coadded spectra.

The stored BOSS wavelength grid is vacuum and heliocentric.  Terrestrial sky
features therefore occur at ``lambda_vacuum / D(HELIO_RV)``.  This module
keeps that convention explicit and returns diagnostic measurements only; it
does not alter any RV classifier output.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
from scipy.optimize import least_squares


C_KMS = 299792.458
SKY_DIAGNOSTIC_VERSION = "late_b_sky_validation_v1_2"
SKY_DIAGNOSTIC_SCHEMA_VERSION = "1.2.0"


@dataclass(frozen=True)
class SkyLine:
    line_id: str
    air_angstrom: float
    arm: str
    half_window_angstrom: float = 10.0

    @property
    def vacuum_angstrom(self) -> float:
        return float(air_to_vacuum(self.air_angstrom))


ISOLATED_SKY_LINES: tuple[SkyLine, ...] = (
    SkyLine("oi5577", 5577.3387, "blue"),
    SkyLine("oi6300", 6300.3040, "red"),
    SkyLine("oi6364", 6363.7760, "red"),
)

TEMPLATE_REGIONS: Mapping[str, tuple[float, float, str]] = {
    "na_sky_template": (5860.0, 5925.0, "blue"),
    "oh_sky_template": (7000.0, 9500.0, "red"),
}

FEATURE_OUTPUT_COLUMNS = (
    "diagnostic_version",
    "schema_version",
    "spec_file",
    "feature_id",
    "feature_kind",
    "arm",
    "helio_rv_kms",
    "vacuum_reference_angstrom",
    "expected_stored_angstrom",
    "measured_stored_angstrom",
    "wavelength_residual_angstrom",
    "wavelength_residual_kms",
    "wavelength_uncertainty_kms",
    "sky_amplitude",
    "sky_amplitude_snr",
    "sky_width_angstrom",
    "sky_fit_ok",
    "sky_fit_reason",
    "pixel_count",
    "valid_pixel_count",
    "and_mask_fraction",
    "or_mask_fraction",
    "median_wdisp_angstrom",
    "median_wresl_angstrom",
    "negative_wresl_fraction",
    "flux_residual_amplitude",
    "flux_residual_z",
    "flux_positive_area",
    "flux_negative_area",
    "flux_asymmetry",
    "flux_residual_width_angstrom",
)


def relativistic_doppler_factor(rv_kms: float | np.ndarray) -> float | np.ndarray:
    """Return the longitudinal relativistic Doppler factor."""

    beta = np.asarray(rv_kms, dtype=float) / C_KMS
    if np.any(np.abs(beta) >= 1.0):
        raise ValueError("A Doppler velocity must have |v| < c")
    value = np.sqrt((1.0 + beta) / (1.0 - beta))
    return float(value) if value.ndim == 0 else value


def air_to_vacuum(wavelength_air_angstrom: float | np.ndarray) -> float | np.ndarray:
    """Invert the standard SDSS vacuum-to-air wavelength convention."""

    wave = np.asarray(wavelength_air_angstrom, dtype=float)
    if np.any(~np.isfinite(wave)) or np.any(wave <= 0.0):
        raise ValueError("Air wavelengths must be finite and positive")
    value = wave * 1.00028
    for _ in range(6):
        refractive_index = 1.0 + 2.735182e-4 + 131.4182 / value**2 + 2.76249e8 / value**4
        value = wave * refractive_index
    return float(value) if value.ndim == 0 else value


def expected_terrestrial_stored_wavelength(
    vacuum_wavelength_angstrom: float | np.ndarray,
    helio_rv_kms: float,
) -> float | np.ndarray:
    """Expected terrestrial line position on the stored heliocentric grid."""

    return np.asarray(vacuum_wavelength_angstrom) / relativistic_doppler_factor(helio_rv_kms)


def wavelength_residual_kms(measured: float, expected: float) -> float:
    """Convert a wavelength ratio into an exact relativistic velocity."""

    ratio = float(measured) / float(expected)
    beta = (ratio * ratio - 1.0) / (ratio * ratio + 1.0)
    return beta * C_KMS


def load_boss_lite_spectrum(path: str | Path) -> dict[str, np.ndarray | float | int | str]:
    """Load fields required by the pilot from one BOSS lite spectrum."""

    with fits.open(path, memmap=False) as hdul:
        header = hdul[0].header
        coadd = hdul["COADD"].data
        names = set(hdul["COADD"].columns.names)
        required = {"FLUX", "LOGLAM", "IVAR", "AND_MASK", "OR_MASK", "WDISP", "SKY", "WRESL"}
        missing = sorted(required - names)
        if missing:
            raise ValueError(f"Missing COADD fields: {missing}")
        if not bool(header.get("VACUUM", False)):
            raise ValueError("Expected a vacuum-wavelength BOSS lite spectrum")
        result: dict[str, np.ndarray | float | int | str] = {
            "wavelength": np.power(10.0, np.asarray(coadd["LOGLAM"], dtype=float)),
            "flux": np.asarray(coadd["FLUX"], dtype=float),
            "ivar": np.asarray(coadd["IVAR"], dtype=float),
            "and_mask": np.asarray(coadd["AND_MASK"], dtype=np.int64),
            "or_mask": np.asarray(coadd["OR_MASK"], dtype=np.int64),
            "wdisp": np.asarray(coadd["WDISP"], dtype=float),
            "sky": np.asarray(coadd["SKY"], dtype=float),
            "wresl": np.asarray(coadd["WRESL"], dtype=float),
            "helio_rv_kms": float(header.get("HELIO_RV", np.nan)),
            "nexp": int(header.get("NEXP", 0)),
            "vacuum": bool(header.get("VACUUM", False)),
        }
    return result


def _robust_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 3:
        return np.nan
    median = np.median(values)
    scale = 1.4826 * np.median(np.abs(values - median))
    if not np.isfinite(scale) or scale <= 0:
        scale = np.std(values)
    return float(scale)


def _fit_flux_residual(
    wavelength: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    sky_profile: np.ndarray,
    expected: float,
) -> dict[str, float]:
    valid = np.isfinite(wavelength) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    if valid.sum() < 8 or not np.any(np.isfinite(sky_profile)):
        return {key: np.nan for key in (
            "amplitude", "z", "positive_area", "negative_area", "asymmetry", "width"
        )}
    x = wavelength[valid]
    y = flux[valid]
    w = ivar[valid]
    p = np.clip(np.nan_to_num(sky_profile[valid], nan=0.0), 0.0, None)
    if np.max(p) <= 0:
        return {key: np.nan for key in (
            "amplitude", "z", "positive_area", "negative_area", "asymmetry", "width"
        )}
    p /= np.max(p)
    edge = p < 0.15
    if edge.sum() < 4:
        edge = np.abs(x - expected) > np.nanmedian(np.abs(x - expected))
    design = np.column_stack((np.ones(edge.sum()), x[edge] - expected))
    sw = np.sqrt(w[edge])
    continuum, *_ = np.linalg.lstsq(design * sw[:, None], y[edge] * sw, rcond=None)
    residual = y - (continuum[0] + continuum[1] * (x - expected))
    denom = np.sum(w * p * p)
    amplitude = np.sum(w * p * residual) / denom if denom > 0 else np.nan
    sigma_amp = np.sqrt(1.0 / denom) if denom > 0 else np.nan
    z = amplitude / sigma_amp if sigma_amp > 0 else np.nan
    dx = np.gradient(x)
    positive_area = np.sum(np.clip(residual, 0.0, None) * dx)
    negative_area = np.sum(np.clip(residual, None, 0.0) * dx)
    total_abs = positive_area - negative_area
    asymmetry = (positive_area + negative_area) / total_abs if total_abs > 0 else np.nan
    weights = np.abs(residual) * p
    width = np.sqrt(np.sum(weights * (x - expected) ** 2) / np.sum(weights)) if np.sum(weights) > 0 else np.nan
    return {
        "amplitude": float(amplitude),
        "z": float(z),
        "positive_area": float(positive_area),
        "negative_area": float(negative_area),
        "asymmetry": float(asymmetry),
        "width": float(width),
    }


def measure_isolated_sky_line(
    spectrum: Mapping[str, np.ndarray | float | int | str],
    line: SkyLine,
    *,
    spec_file: str = "",
) -> dict[str, object]:
    """Fit one isolated sky line and its residual in sky-subtracted flux."""

    wave = np.asarray(spectrum["wavelength"], dtype=float)
    sky = np.asarray(spectrum["sky"], dtype=float)
    helio = float(spectrum["helio_rv_kms"])
    expected = float(expected_terrestrial_stored_wavelength(line.vacuum_angstrom, helio))
    select = np.isfinite(wave) & np.isfinite(sky) & (np.abs(wave - expected) <= line.half_window_angstrom)
    x = wave[select]
    y = sky[select]
    fit_ok = False
    reason = "insufficient_pixels"
    centre = amplitude = sigma = centre_unc = amplitude_snr = np.nan
    model_profile = np.full(x.size, np.nan)
    if x.size >= 10:
        x0 = x - expected
        edge = np.abs(x0) > 0.55 * line.half_window_angstrom
        baseline = np.median(y[edge]) if edge.any() else np.median(y)
        noise = _robust_scale(y[edge] - baseline) if edge.sum() >= 4 else _robust_scale(y - baseline)
        peak_index = int(np.nanargmax(y - baseline))
        p0 = np.array([baseline, 0.0, max(float(y[peak_index] - baseline), max(noise, 1e-6)), x0[peak_index], 1.2])
        lower = np.array([-np.inf, -np.inf, 0.0, -7.0, 0.25])
        upper = np.array([np.inf, np.inf, np.inf, 7.0, 5.0])

        def residuals(parameters: np.ndarray) -> np.ndarray:
            base, slope, amp, offset, line_sigma = parameters
            model = base + slope * x0 + amp * np.exp(-0.5 * ((x0 - offset) / line_sigma) ** 2)
            return model - y

        try:
            fit = least_squares(residuals, p0, bounds=(lower, upper), loss="soft_l1")
            base, slope, amplitude, offset, sigma = fit.x
            centre = expected + offset
            fit_residual = residuals(fit.x)
            residual_scale = _robust_scale(fit_residual)
            dof = max(x.size - fit.x.size, 1)
            covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * np.sum(fit_residual**2) / dof
            centre_unc = np.sqrt(max(covariance[3, 3], 0.0))
            amplitude_unc = np.sqrt(max(covariance[2, 2], 0.0))
            amplitude_snr = amplitude / amplitude_unc if amplitude_unc > 0 else amplitude / residual_scale
            model_profile = np.exp(-0.5 * ((x - centre) / sigma) ** 2)
            fit_ok = bool(fit.success and amplitude_snr >= 3.0 and np.abs(offset) < 6.9)
            reason = "ok" if fit_ok else "weak_or_boundary_fit"
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            reason = "fit_failed"

    and_mask = np.asarray(spectrum["and_mask"])[select]
    or_mask = np.asarray(spectrum["or_mask"])[select]
    wdisp = np.asarray(spectrum["wdisp"], dtype=float)[select]
    wresl = np.asarray(spectrum["wresl"], dtype=float)[select]
    flux_result = _fit_flux_residual(
        x,
        np.asarray(spectrum["flux"], dtype=float)[select],
        np.asarray(spectrum["ivar"], dtype=float)[select],
        model_profile,
        expected,
    )
    residual_angstrom = centre - expected if np.isfinite(centre) else np.nan
    residual_kms = wavelength_residual_kms(centre, expected) if np.isfinite(centre) else np.nan
    uncertainty_kms = C_KMS * centre_unc / expected if np.isfinite(centre_unc) else np.nan
    return {
        "diagnostic_version": SKY_DIAGNOSTIC_VERSION,
        "schema_version": SKY_DIAGNOSTIC_SCHEMA_VERSION,
        "spec_file": spec_file,
        "feature_id": line.line_id,
        "feature_kind": "isolated_line",
        "arm": line.arm,
        "helio_rv_kms": helio,
        "vacuum_reference_angstrom": line.vacuum_angstrom,
        "expected_stored_angstrom": expected,
        "measured_stored_angstrom": centre,
        "wavelength_residual_angstrom": residual_angstrom,
        "wavelength_residual_kms": residual_kms,
        "wavelength_uncertainty_kms": uncertainty_kms,
        "sky_amplitude": amplitude,
        "sky_amplitude_snr": amplitude_snr,
        "sky_width_angstrom": 2.355 * sigma if np.isfinite(sigma) else np.nan,
        "sky_fit_ok": fit_ok,
        "sky_fit_reason": reason,
        "pixel_count": int(x.size),
        "valid_pixel_count": int(np.sum(np.isfinite(np.asarray(spectrum["flux"])[select]) & (np.asarray(spectrum["ivar"])[select] > 0))),
        "and_mask_fraction": float(np.mean(and_mask != 0)) if x.size else np.nan,
        "or_mask_fraction": float(np.mean(or_mask != 0)) if x.size else np.nan,
        "median_wdisp_angstrom": float(np.nanmedian(wdisp)) if x.size else np.nan,
        "median_wresl_angstrom": float(np.nanmedian(wresl)) if x.size else np.nan,
        "negative_wresl_fraction": float(np.mean(wresl < 0)) if x.size else np.nan,
        "flux_residual_amplitude": flux_result["amplitude"],
        "flux_residual_z": flux_result["z"],
        "flux_positive_area": flux_result["positive_area"],
        "flux_negative_area": flux_result["negative_area"],
        "flux_asymmetry": flux_result["asymmetry"],
        "flux_residual_width_angstrom": flux_result["width"],
    }


def continuum_subtracted_template_segment(
    spectrum: Mapping[str, np.ndarray | float | int | str],
    lo_vacuum: float,
    hi_vacuum: float,
    grid_vacuum: np.ndarray,
) -> np.ndarray:
    """Interpolate a high-pass sky segment onto a topocentric vacuum grid."""

    wave = np.asarray(spectrum["wavelength"], dtype=float) * relativistic_doppler_factor(float(spectrum["helio_rv_kms"]))
    sky = np.asarray(spectrum["sky"], dtype=float)
    choose = np.isfinite(wave) & np.isfinite(sky) & (wave >= lo_vacuum) & (wave <= hi_vacuum)
    if choose.sum() < 20:
        return np.full(grid_vacuum.size, np.nan)
    x = wave[choose]
    y = sky[choose]
    width = min(101, max(11, (y.size // 8) * 2 + 1))
    smooth = median_filter(y, size=width, mode="nearest")
    high_pass = y - smooth
    scale = _robust_scale(high_pass)
    if not np.isfinite(scale) or scale <= 0:
        return np.full(grid_vacuum.size, np.nan)
    return np.interp(grid_vacuum, x, high_pass / scale, left=np.nan, right=np.nan)


def build_empirical_template(segments: list[np.ndarray]) -> np.ndarray:
    """Build a robust median template from control-sky segments."""

    if not segments:
        raise ValueError("No control segments were supplied")
    stack = np.asarray(segments, dtype=float)
    template = np.nanmedian(stack, axis=0)
    template -= np.nanmedian(template)
    scale = _robust_scale(template)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The empirical template has no measurable structure")
    return template / scale


def _fit_template_flux_residual(
    spectrum: Mapping[str, np.ndarray | float | int | str],
    grid_vacuum: np.ndarray,
    template: np.ndarray,
    residual_velocity_kms: float,
) -> dict[str, float]:
    """Measure sky-shaped high-pass residuals across a template region."""

    wave_topocentric = np.asarray(spectrum["wavelength"], dtype=float) * relativistic_doppler_factor(float(spectrum["helio_rv_kms"]))
    flux = np.asarray(spectrum["flux"], dtype=float)
    ivar = np.asarray(spectrum["ivar"], dtype=float)
    choose = (
        np.isfinite(wave_topocentric)
        & np.isfinite(flux)
        & np.isfinite(ivar)
        & (ivar > 0)
        & (wave_topocentric >= grid_vacuum[0])
        & (wave_topocentric <= grid_vacuum[-1])
    )
    if choose.sum() < 20:
        return {key: np.nan for key in ("amplitude", "z", "positive_area", "negative_area", "asymmetry", "width")}
    x = wave_topocentric[choose]
    y = flux[choose]
    w = ivar[choose]
    width = min(101, max(11, (y.size // 8) * 2 + 1))
    residual = y - median_filter(y, size=width, mode="nearest")
    profile = np.interp(
        x / relativistic_doppler_factor(residual_velocity_kms),
        grid_vacuum,
        np.clip(template, 0.0, None),
        left=np.nan,
        right=np.nan,
    )
    valid = np.isfinite(profile)
    if valid.sum() < 20 or np.sum(profile[valid] ** 2) <= 0:
        return {key: np.nan for key in ("amplitude", "z", "positive_area", "negative_area", "asymmetry", "width")}
    x = x[valid]
    residual = residual[valid]
    w = w[valid]
    profile = profile[valid]
    profile /= np.max(profile)
    denom = np.sum(w * profile * profile)
    amplitude = np.sum(w * profile * residual) / denom
    sigma = np.sqrt(1.0 / denom)
    dx = np.gradient(x)
    positive_area = np.sum(np.clip(residual, 0.0, None) * dx)
    negative_area = np.sum(np.clip(residual, None, 0.0) * dx)
    total_abs = positive_area - negative_area
    centre = np.sqrt(grid_vacuum[0] * grid_vacuum[-1])
    weights = np.abs(residual) * profile
    return {
        "amplitude": float(amplitude),
        "z": float(amplitude / sigma),
        "positive_area": float(positive_area),
        "negative_area": float(negative_area),
        "asymmetry": float((positive_area + negative_area) / total_abs) if total_abs > 0 else np.nan,
        "width": float(np.sqrt(np.sum(weights * (x - centre) ** 2) / np.sum(weights))) if np.sum(weights) > 0 else np.nan,
    }


def measure_template_shift(
    spectrum: Mapping[str, np.ndarray | float | int | str],
    *,
    feature_id: str,
    grid_vacuum: np.ndarray,
    template: np.ndarray,
    arm: str,
    spec_file: str = "",
    trial_velocities_kms: np.ndarray | None = None,
) -> dict[str, object]:
    """Measure a template shift after undoing the stored HELIO_RV transform."""

    if trial_velocities_kms is None:
        trial_velocities_kms = np.arange(-120.0, 120.0 + 1.0, 2.0)
    observed = continuum_subtracted_template_segment(
        spectrum, float(grid_vacuum[0]), float(grid_vacuum[-1]), grid_vacuum
    )
    finite = np.isfinite(observed) & np.isfinite(template)
    velocities = np.asarray(trial_velocities_kms, dtype=float)
    scores = np.full(velocities.size, np.nan)
    amplitudes = np.full(velocities.size, np.nan)
    if finite.sum() >= 20:
        x = grid_vacuum[finite]
        y = observed[finite]
        y -= np.median(y)
        for index, velocity in enumerate(velocities):
            shifted = np.interp(
                x / relativistic_doppler_factor(velocity),
                grid_vacuum,
                template,
                left=np.nan,
                right=np.nan,
            )
            ok = np.isfinite(shifted)
            if ok.sum() < 20:
                continue
            t = shifted[ok] - np.mean(shifted[ok])
            denom = np.sum(t * t)
            if denom <= 0:
                continue
            amplitudes[index] = np.sum(t * y[ok]) / denom
            residual = y[ok] - amplitudes[index] * t
            scores[index] = np.sum(residual * residual)
    fit_ok = np.isfinite(scores).sum() >= 5
    best_velocity = uncertainty = amplitude = amplitude_snr = np.nan
    reason = "insufficient_template_pixels"
    if fit_ok:
        best_index = int(np.nanargmin(scores))
        best_velocity = velocities[best_index]
        amplitude = amplitudes[best_index]
        reason = "ok"
        if best_index in (0, velocities.size - 1):
            fit_ok = False
            reason = "template_shift_boundary"
        elif np.all(np.isfinite(scores[best_index - 1 : best_index + 2])):
            coeff = np.polyfit(velocities[best_index - 1 : best_index + 2], scores[best_index - 1 : best_index + 2], 2)
            if coeff[0] > 0:
                best_velocity = float(-coeff[1] / (2.0 * coeff[0]))
                residual_scale2 = scores[best_index] / max(finite.sum() - 2, 1)
                uncertainty = float(np.sqrt(residual_scale2 / coeff[0]))
        residual_scale = np.sqrt(scores[best_index] / max(finite.sum() - 2, 1))
        amplitude_snr = float(abs(amplitude) * np.sqrt(finite.sum()) / max(residual_scale, 1e-12))
        if not np.isfinite(amplitude_snr) or amplitude_snr < 3.0:
            fit_ok = False
            reason = "weak_template_match"

    helio = float(spectrum["helio_rv_kms"])
    expected_centre = float(np.sqrt(grid_vacuum[0] * grid_vacuum[-1]) / relativistic_doppler_factor(helio))
    measured_centre = expected_centre * relativistic_doppler_factor(best_velocity) if np.isfinite(best_velocity) else np.nan
    choose = (np.asarray(spectrum["wavelength"]) >= expected_centre * 0.98) & (np.asarray(spectrum["wavelength"]) <= expected_centre * 1.02)
    wresl = np.asarray(spectrum["wresl"], dtype=float)[choose]
    flux_result = _fit_template_flux_residual(
        spectrum,
        grid_vacuum,
        template,
        best_velocity if np.isfinite(best_velocity) else 0.0,
    )
    return {
        "diagnostic_version": SKY_DIAGNOSTIC_VERSION,
        "schema_version": SKY_DIAGNOSTIC_SCHEMA_VERSION,
        "spec_file": spec_file,
        "feature_id": feature_id,
        "feature_kind": "empirical_template",
        "arm": arm,
        "helio_rv_kms": helio,
        "vacuum_reference_angstrom": float(np.sqrt(grid_vacuum[0] * grid_vacuum[-1])),
        "expected_stored_angstrom": expected_centre,
        "measured_stored_angstrom": measured_centre,
        "wavelength_residual_angstrom": measured_centre - expected_centre if np.isfinite(measured_centre) else np.nan,
        "wavelength_residual_kms": best_velocity,
        "wavelength_uncertainty_kms": uncertainty,
        "sky_amplitude": amplitude,
        "sky_amplitude_snr": amplitude_snr,
        "sky_width_angstrom": np.nan,
        "sky_fit_ok": bool(fit_ok),
        "sky_fit_reason": reason,
        "pixel_count": int(finite.sum()),
        "valid_pixel_count": int(finite.sum()),
        "and_mask_fraction": float(np.mean(np.asarray(spectrum["and_mask"])[choose] != 0)) if choose.any() else np.nan,
        "or_mask_fraction": float(np.mean(np.asarray(spectrum["or_mask"])[choose] != 0)) if choose.any() else np.nan,
        "median_wdisp_angstrom": float(np.nanmedian(np.asarray(spectrum["wdisp"])[choose])) if choose.any() else np.nan,
        "median_wresl_angstrom": float(np.nanmedian(wresl)) if choose.any() else np.nan,
        "negative_wresl_fraction": float(np.mean(wresl < 0)) if choose.any() else np.nan,
        "flux_residual_amplitude": flux_result["amplitude"],
        "flux_residual_z": flux_result["z"],
        "flux_positive_area": flux_result["positive_area"],
        "flux_negative_area": flux_result["negative_area"],
        "flux_asymmetry": flux_result["asymmetry"],
        "flux_residual_width_angstrom": flux_result["width"],
    }


def ensure_feature_schema(row: Mapping[str, object]) -> dict[str, object]:
    """Return one feature row in the stable public column order."""

    missing = [column for column in FEATURE_OUTPUT_COLUMNS if column not in row]
    extra = [column for column in row if column not in FEATURE_OUTPUT_COLUMNS]
    if missing or extra:
        raise ValueError(f"Feature schema mismatch; missing={missing}, extra={extra}")
    return {column: row[column] for column in FEATURE_OUTPUT_COLUMNS}
