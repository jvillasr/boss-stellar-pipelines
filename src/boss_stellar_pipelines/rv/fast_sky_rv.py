#!/usr/bin/env python
"""Fast, diagnostic-only individual sky-feature RV measurements.

The BOSS lite ``SKY`` vector is sampled on a vacuum, heliocentric wavelength
grid.  A terrestrial feature with vacuum wavelength ``lambda_vac`` is
therefore expected at ``lambda_vac / D(HELIO_RV)`` in the stored spectrum.

This module measures every configured feature separately.  It deliberately
does not define an anomaly threshold or alter any stellar-RV classifier state.
Signal adequacy and anomaly thresholds must be calibrated from FIELD/MJD
controls after the measurements exist.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import correlate1d

from boss_stellar_pipelines.rv.sky_line_diagnostics import (
    C_KMS,
    air_to_vacuum,
    expected_terrestrial_stored_wavelength,
    relativistic_doppler_factor,
)


DIAGNOSTIC_VERSION = "sky_rv_full_scale_v1"
SCHEMA_VERSION = "1.0.0"
DEFAULT_WINDOW_HALF_PIXELS = 16
DEFAULT_MAX_SHIFT_KMS = 700.0
DEFAULT_SIGMA_PIXELS = (0.65, 0.90, 1.20, 1.60, 2.20)

OUTPUT_COLUMNS = (
    "diagnostic_version",
    "schema_version",
    "line_list_version",
    "source_registry",
    "field",
    "mjd",
    "catalogid",
    "spectrum_name",
    "spec_file",
    "raw_path",
    "manifest_shard_id",
    "line_id",
    "family",
    "arm",
    "reference_kind",
    "air_reference_angstrom",
    "vacuum_reference_angstrom",
    "helio_rv_kms",
    "expected_stored_angstrom",
    "measured_stored_angstrom",
    "wavelength_residual_angstrom",
    "wavelength_residual_kms",
    "wavelength_uncertainty_kms",
    "sky_amplitude",
    "sky_amplitude_snr",
    "sky_width_kms",
    "sky_width_angstrom",
    "baseline_noise",
    "sky_fit_status",
    "search_boundary",
    "pixel_count",
    "valid_pixel_count",
    "and_mask_fraction",
    "or_mask_fraction",
    "median_wdisp_pixels",
    "median_wresl",
    "negative_wresl_fraction",
    "vacuum_header",
    "nexp",
    "file_load_status",
    "file_error",
)


@dataclass(frozen=True)
class SkyFeature:
    """One fixed sky feature, expressed on an air-wavelength reference."""

    line_id: str
    family: str
    arm: str
    air_reference_angstrom: float
    reference_kind: str
    profile_component_air_angstroms: tuple[float, ...]
    profile_component_weights: tuple[float, ...]

    @property
    def vacuum_reference_angstrom(self) -> float:
        return float(air_to_vacuum(self.air_reference_angstrom))

    @property
    def profile_component_velocity_offsets_kms(self) -> np.ndarray:
        component_vacuum = np.asarray(
            air_to_vacuum(np.asarray(self.profile_component_air_angstroms, dtype=float)),
            dtype=float,
        )
        reference = np.full(component_vacuum.size, self.vacuum_reference_angstrom)
        return velocity_from_wavelength_ratio(component_vacuum, reference)


def load_line_list(path: str | Path) -> tuple[str, tuple[SkyFeature, ...]]:
    """Load and validate the frozen feature configuration."""

    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("wavelength_medium") != "air":
        raise ValueError("The line list must declare air reference wavelengths")
    if payload.get("stored_spectrum_medium") != "vacuum":
        raise ValueError("The line list must declare the stored vacuum grid")
    version = str(payload["line_list_version"])
    built_features = []
    for item in payload["features"]:
        reference = float(item["air_reference_angstrom"])
        components = tuple(
            float(value)
            for value in item.get("profile_component_air_angstroms", [reference])
        )
        weights = tuple(
            float(value)
            for value in item.get("profile_component_weights", [1.0] * len(components))
        )
        if len(components) != len(weights) or not components:
            raise ValueError(f"Invalid profile components for {item['line_id']}")
        if any(not np.isfinite(value) for value in (*components, *weights)):
            raise ValueError(f"Non-finite profile components for {item['line_id']}")
        if any(value <= 0.0 for value in weights):
            raise ValueError(f"Profile weights must be positive for {item['line_id']}")
        weights_array = np.asarray(weights, dtype=float)
        weights_array /= np.sum(weights_array)
        built_features.append(SkyFeature(
            line_id=str(item["line_id"]),
            family=str(item["family"]),
            arm=str(item["arm"]),
            air_reference_angstrom=reference,
            reference_kind=str(item["reference_kind"]),
            profile_component_air_angstroms=components,
            profile_component_weights=tuple(float(value) for value in weights_array),
        ))
    features = tuple(built_features)
    if not features:
        raise ValueError("The line list is empty")
    identifiers = [feature.line_id for feature in features]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Line identifiers must be unique")
    if any(feature.arm not in {"blue", "red"} for feature in features):
        raise ValueError("Every feature arm must be blue or red")
    if any(not np.isfinite(feature.air_reference_angstrom) for feature in features):
        raise ValueError("All reference wavelengths must be finite")
    return version, features


def _row_robust_scale(values: np.ndarray) -> np.ndarray:
    """Robust scale along the final axis, with an RMS fallback."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(values, axis=1)
        scale = 1.4826 * np.nanmedian(np.abs(values - median[:, None]), axis=1)
        rms = np.nanstd(values, axis=1)
    use_rms = ~np.isfinite(scale) | (scale <= 0.0)
    scale[use_rms] = rms[use_rms]
    return scale


def velocity_from_wavelength_ratio(
    measured_angstrom: np.ndarray,
    expected_angstrom: np.ndarray,
) -> np.ndarray:
    """Return the exact relativistic velocity for wavelength ratios."""

    ratio = np.asarray(measured_angstrom, dtype=float) / np.asarray(expected_angstrom, dtype=float)
    ratio2 = ratio * ratio
    return C_KMS * (ratio2 - 1.0) / (ratio2 + 1.0)


def fit_velocity_windows(
    velocity_kms: np.ndarray,
    sky: np.ndarray,
    *,
    max_shift_kms: float = DEFAULT_MAX_SHIFT_KMS,
    sigma_pixels: Sequence[float] = DEFAULT_SIGMA_PIXELS,
    component_velocity_offsets_kms: Sequence[float] = (0.0,),
    component_weights: Sequence[float] = (1.0,),
) -> dict[str, np.ndarray]:
    """Fit positive Gaussian-like emission profiles in many windows at once.

    The calculation is vectorised over spectra.  A linear baseline is fixed
    from the outer pixels, L2-normalised Gaussian profiles are correlated at
    native pixel positions, and the best peak receives a parabolic sub-pixel
    refinement.  Width is selected from the supplied profile grid.  No
    signal-to-noise adequacy threshold is applied here.
    """

    velocity = np.asarray(velocity_kms, dtype=float)
    values = np.asarray(sky, dtype=float)
    if velocity.ndim != 2 or values.shape != velocity.shape:
        raise ValueError("velocity_kms and sky must be matching two-dimensional arrays")
    if velocity.shape[1] < 15:
        raise ValueError("At least 15 pixels are required per fitting window")
    if max_shift_kms <= 0:
        raise ValueError("max_shift_kms must be positive")

    row_count, pixel_count = values.shape
    finite = np.isfinite(velocity) & np.isfinite(values)
    valid_count = finite.sum(axis=1).astype(np.int16)
    coverage_ok = valid_count >= max(15, pixel_count - 4)

    edge_limit = max_shift_kms + 100.0
    left = finite & (velocity <= -edge_limit)
    right = finite & (velocity >= edge_limit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        left_y = np.nanmedian(np.where(left, values, np.nan), axis=1)
        right_y = np.nanmedian(np.where(right, values, np.nan), axis=1)
        left_x = np.nanmedian(np.where(left, velocity, np.nan), axis=1)
        right_x = np.nanmedian(np.where(right, velocity, np.nan), axis=1)
    baseline_ok = (
        np.isfinite(left_y)
        & np.isfinite(right_y)
        & np.isfinite(left_x)
        & np.isfinite(right_x)
        & (right_x > left_x)
    )
    slope = np.full(row_count, np.nan)
    slope[baseline_ok] = (
        (right_y[baseline_ok] - left_y[baseline_ok])
        / (right_x[baseline_ok] - left_x[baseline_ok])
    )
    baseline = left_y[:, None] + slope[:, None] * (velocity - left_x[:, None])
    residual = values - baseline
    edge = finite & (np.abs(velocity) >= edge_limit)
    noise = _row_robust_scale(np.where(edge, residual, np.nan))
    noise_ok = np.isfinite(noise) & (noise > 0.0)
    work = np.where(finite, residual, 0.0)

    widths = np.asarray(tuple(float(item) for item in sigma_pixels), dtype=float)
    if widths.ndim != 1 or widths.size == 0 or np.any(widths <= 0.0):
        raise ValueError("sigma_pixels must contain positive values")
    component_offsets = np.asarray(tuple(component_velocity_offsets_kms), dtype=float)
    component_strengths = np.asarray(tuple(component_weights), dtype=float)
    if (
        component_offsets.ndim != 1
        or component_offsets.size == 0
        or component_strengths.shape != component_offsets.shape
        or np.any(~np.isfinite(component_offsets))
        or np.any(~np.isfinite(component_strengths))
        or np.any(component_strengths <= 0.0)
    ):
        raise ValueError("Profile component offsets and weights are invalid")
    component_strengths = component_strengths / np.sum(component_strengths)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pixel_step = np.nanmedian(np.diff(velocity, axis=1), axis=1)
    kernel_pixel_step = float(np.nanmedian(np.abs(pixel_step[coverage_ok])))
    if not np.isfinite(kernel_pixel_step) or kernel_pixel_step <= 0.0:
        kernel_pixel_step = C_KMS * np.log(10.0) * 1.0e-4

    responses = np.full((widths.size, row_count, pixel_count), np.nan, dtype=float)
    for width_index, width in enumerate(widths):
        component_offsets_pixels = component_offsets / kernel_pixel_step
        radius = max(
            3,
            int(np.ceil(np.max(np.abs(component_offsets_pixels)) + 4.0 * width)),
        )
        offsets = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.zeros(offsets.size, dtype=float)
        for component_offset, component_strength in zip(
            component_offsets_pixels, component_strengths
        ):
            kernel += component_strength * np.exp(
                -0.5 * ((offsets - component_offset) / width) ** 2
            )
        kernel /= np.sqrt(np.sum(kernel * kernel))
        responses[width_index] = correlate1d(
            work,
            kernel,
            axis=1,
            mode="constant",
            cval=0.0,
        )

    candidate = (
        finite
        & (np.abs(velocity) <= max_shift_kms)
        & coverage_ok[:, None]
        & baseline_ok[:, None]
        & noise_ok[:, None]
    )
    scores = np.divide(
        responses,
        noise[None, :, None],
        out=np.full_like(responses, np.nan),
        where=noise[None, :, None] > 0.0,
    )
    scores = np.where(candidate[None, :, :], scores, -np.inf)
    flattened = scores.transpose(1, 0, 2).reshape(row_count, -1)
    has_candidate = np.isfinite(flattened).any(axis=1)
    best_flat = np.argmax(flattened, axis=1)
    best_width_index = best_flat // pixel_count
    best_pixel_index = best_flat % pixel_count

    rows = np.arange(row_count)
    centre_response = responses[best_width_index, rows, best_pixel_index]
    left_index = np.maximum(best_pixel_index - 1, 0)
    right_index = np.minimum(best_pixel_index + 1, pixel_count - 1)
    response_left = responses[best_width_index, rows, left_index]
    response_right = responses[best_width_index, rows, right_index]
    curvature = response_left - 2.0 * centre_response + response_right
    subpixel = np.zeros(row_count, dtype=float)
    refine = has_candidate & np.isfinite(curvature) & (curvature < 0.0)
    subpixel[refine] = 0.5 * (
        response_left[refine] - response_right[refine]
    ) / curvature[refine]
    subpixel = np.clip(subpixel, -1.0, 1.0)

    centre_velocity = velocity[rows, best_pixel_index] + subpixel * pixel_step
    selected_sigma_pixels = widths[best_width_index]
    sigma_velocity = selected_sigma_pixels * pixel_step
    profile = np.zeros_like(velocity)
    derivative = np.zeros_like(velocity)
    for component_offset, component_strength in zip(component_offsets, component_strengths):
        component_centre = centre_velocity[:, None] + component_offset
        component_profile = np.exp(
            -0.5 * ((velocity - component_centre) / sigma_velocity[:, None]) ** 2
        )
        profile += component_strength * component_profile
        derivative += component_strength * component_profile * (
            (velocity - component_centre) / (sigma_velocity[:, None] ** 2)
        )
    profile = np.where(finite, profile, 0.0)
    denominator = np.sum(profile * profile, axis=1)
    amplitude = np.divide(
        np.sum(work * profile, axis=1),
        denominator,
        out=np.full(row_count, np.nan),
        where=denominator > 0.0,
    )
    model_residual = np.where(finite, residual - amplitude[:, None] * profile, np.nan)
    fit_noise = _row_robust_scale(model_residual)
    replace_noise = ~np.isfinite(fit_noise) | (fit_noise <= 0.0)
    fit_noise[replace_noise] = noise[replace_noise]
    amplitude_snr = np.divide(
        amplitude * np.sqrt(denominator),
        fit_noise,
        out=np.full(row_count, np.nan),
        where=np.isfinite(fit_noise) & (fit_noise > 0.0),
    )

    derivative = np.where(finite, derivative, 0.0)
    fisher = amplitude * amplitude * np.sum(derivative * derivative, axis=1)
    uncertainty = np.divide(
        fit_noise,
        np.sqrt(fisher),
        out=np.full(row_count, np.nan),
        where=np.isfinite(fisher) & (fisher > 0.0),
    )
    width_kms = 2.354820045 * sigma_velocity

    boundary = has_candidate & (
        np.abs(velocity[rows, best_pixel_index])
        >= max_shift_kms - 0.75 * np.abs(pixel_step)
    )
    status = np.full(row_count, "insufficient_coverage", dtype=object)
    status[coverage_ok & ~baseline_ok] = "insufficient_baseline"
    status[coverage_ok & baseline_ok & ~noise_ok] = "non_positive_noise"
    numeric = (
        has_candidate
        & np.isfinite(centre_velocity)
        & np.isfinite(amplitude)
        & np.isfinite(amplitude_snr)
    )
    status[numeric] = "ok"
    status[numeric & boundary] = "search_boundary"

    for array in (centre_velocity, uncertainty, amplitude, amplitude_snr, width_kms, fit_noise):
        array[~numeric] = np.nan
    boundary[~numeric] = False
    return {
        "wavelength_residual_kms": centre_velocity,
        "wavelength_uncertainty_kms": uncertainty,
        "sky_amplitude": amplitude,
        "sky_amplitude_snr": amplitude_snr,
        "sky_width_kms": width_kms,
        "baseline_noise": fit_noise,
        "sky_fit_status": status,
        "search_boundary": boundary,
        "valid_pixel_count": valid_count,
    }


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:500]


def measure_manifest_batch(
    manifest: pd.DataFrame,
    *,
    line_list_path: str | Path,
    window_half_pixels: int = DEFAULT_WINDOW_HALF_PIXELS,
    max_shift_kms: float = DEFAULT_MAX_SHIFT_KMS,
    sigma_pixels: Sequence[float] = DEFAULT_SIGMA_PIXELS,
) -> pd.DataFrame:
    """Open each FITS file once and measure all configured features in batches."""

    required_manifest = {
        "source_registry",
        "field",
        "mjd",
        "catalogid",
        "spectrum_name",
        "spec_file",
        "raw_path",
        "manifest_shard_id",
    }
    missing_manifest = sorted(required_manifest - set(manifest.columns))
    if missing_manifest:
        raise ValueError(f"Manifest is missing columns: {missing_manifest}")
    if window_half_pixels < 8:
        raise ValueError("window_half_pixels must be at least 8")

    line_list_version, features = load_line_list(line_list_path)
    spectrum_count = len(manifest)
    feature_count = len(features)
    pixel_count = 2 * window_half_pixels + 1
    shape = (feature_count, spectrum_count, pixel_count)
    velocity = np.full(shape, np.nan, dtype=np.float64)
    sky = np.full(shape, np.nan, dtype=np.float64)
    and_mask = np.full(shape, np.nan, dtype=np.float64)
    or_mask = np.full(shape, np.nan, dtype=np.float64)
    wdisp = np.full(shape, np.nan, dtype=np.float64)
    wresl = np.full(shape, np.nan, dtype=np.float64)
    expected = np.full((feature_count, spectrum_count), np.nan, dtype=np.float64)
    helio = np.full(spectrum_count, np.nan, dtype=np.float64)
    nexp = np.full(spectrum_count, -1, dtype=np.int32)
    vacuum_header = np.zeros(spectrum_count, dtype=bool)
    load_status = np.full(spectrum_count, "not_attempted", dtype=object)
    errors = np.full(spectrum_count, "", dtype=object)

    for spectrum_index, row in enumerate(manifest.itertuples(index=False)):
        path = Path(str(row.raw_path))
        if not path.is_file():
            load_status[spectrum_index] = "file_missing"
            errors[spectrum_index] = "raw FITS file is absent"
            continue
        try:
            with fits.open(path, memmap=False) as hdul:
                header = hdul[0].header
                vacuum_header[spectrum_index] = bool(header.get("VACUUM", False))
                helio[spectrum_index] = float(header.get("HELIO_RV", np.nan))
                nexp[spectrum_index] = int(header.get("NEXP", -1))
                if not vacuum_header[spectrum_index]:
                    load_status[spectrum_index] = "non_vacuum_grid"
                    errors[spectrum_index] = "VACUUM header is not true"
                    continue
                if not np.isfinite(helio[spectrum_index]):
                    load_status[spectrum_index] = "invalid_helio_rv"
                    errors[spectrum_index] = "HELIO_RV is not finite"
                    continue
                coadd_hdu = hdul["COADD"]
                required_fields = {"LOGLAM", "SKY", "AND_MASK", "OR_MASK", "WDISP", "WRESL"}
                names = set(coadd_hdu.columns.names)
                missing_fields = sorted(required_fields - names)
                if missing_fields:
                    load_status[spectrum_index] = "missing_coadd_fields"
                    errors[spectrum_index] = f"missing COADD fields: {missing_fields}"
                    continue
                coadd = coadd_hdu.data
                loglam = np.asarray(coadd["LOGLAM"], dtype=float)
                if loglam.ndim != 1 or loglam.size < pixel_count or np.any(np.diff(loglam) <= 0.0):
                    load_status[spectrum_index] = "invalid_wavelength_grid"
                    errors[spectrum_index] = "LOGLAM is not a sufficiently long increasing vector"
                    continue
                arrays = {
                    "sky": np.asarray(coadd["SKY"], dtype=float),
                    "and_mask": np.asarray(coadd["AND_MASK"], dtype=np.int64),
                    "or_mask": np.asarray(coadd["OR_MASK"], dtype=np.int64),
                    "wdisp": np.asarray(coadd["WDISP"], dtype=float),
                    "wresl": np.asarray(coadd["WRESL"], dtype=float),
                }
                for feature_index, feature in enumerate(features):
                    expected_value = float(expected_terrestrial_stored_wavelength(
                        feature.vacuum_reference_angstrom,
                        helio[spectrum_index],
                    ))
                    expected[feature_index, spectrum_index] = expected_value
                    target_loglam = np.log10(expected_value)
                    insertion = int(np.searchsorted(loglam, target_loglam))
                    candidates = [item for item in (insertion - 1, insertion) if 0 <= item < loglam.size]
                    if not candidates:
                        continue
                    centre = min(candidates, key=lambda item: abs(loglam[item] - target_loglam))
                    start = centre - window_half_pixels
                    stop = centre + window_half_pixels + 1
                    if start < 0 or stop > loglam.size:
                        continue
                    wave = np.power(10.0, loglam[start:stop])
                    velocity[feature_index, spectrum_index] = velocity_from_wavelength_ratio(
                        wave,
                        np.full(pixel_count, expected_value),
                    )
                    sky[feature_index, spectrum_index] = arrays["sky"][start:stop]
                    and_mask[feature_index, spectrum_index] = arrays["and_mask"][start:stop]
                    or_mask[feature_index, spectrum_index] = arrays["or_mask"][start:stop]
                    wdisp[feature_index, spectrum_index] = arrays["wdisp"][start:stop]
                    wresl[feature_index, spectrum_index] = arrays["wresl"][start:stop]
                load_status[spectrum_index] = "ok"
        except (OSError, KeyError, ValueError, TypeError) as error:
            load_status[spectrum_index] = "fits_read_error"
            errors[spectrum_index] = _error_text(error)

    frames: list[pd.DataFrame] = []
    base = manifest.reset_index(drop=True)
    for feature_index, feature in enumerate(features):
        fit = fit_velocity_windows(
            velocity[feature_index],
            sky[feature_index],
            max_shift_kms=max_shift_kms,
            sigma_pixels=sigma_pixels,
            component_velocity_offsets_kms=feature.profile_component_velocity_offsets_kms,
            component_weights=feature.profile_component_weights,
        )
        feature_status = np.asarray(fit["sky_fit_status"], dtype=object)
        failed_file = load_status != "ok"
        feature_status[failed_file] = load_status[failed_file]
        residual_kms = np.asarray(fit["wavelength_residual_kms"], dtype=float)
        measured = expected[feature_index] * relativistic_doppler_factor(
            np.where(np.isfinite(residual_kms), residual_kms, 0.0)
        )
        measured[~np.isfinite(residual_kms)] = np.nan
        residual_angstrom = measured - expected[feature_index]
        width_kms = np.asarray(fit["sky_width_kms"], dtype=float)
        width_angstrom = measured * width_kms / C_KMS
        feature_and = and_mask[feature_index]
        feature_or = or_mask[feature_index]
        feature_wdisp = wdisp[feature_index]
        feature_wresl = wresl[feature_index]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            and_mask_fraction = np.nanmean(
                np.where(np.isfinite(feature_and), feature_and != 0, np.nan), axis=1
            )
            or_mask_fraction = np.nanmean(
                np.where(np.isfinite(feature_or), feature_or != 0, np.nan), axis=1
            )
            median_wdisp = np.nanmedian(feature_wdisp, axis=1)
            median_wresl = np.nanmedian(feature_wresl, axis=1)
            negative_wresl_fraction = np.nanmean(
                np.where(np.isfinite(feature_wresl), feature_wresl < 0, np.nan), axis=1
            )
        frame = pd.DataFrame({
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "schema_version": SCHEMA_VERSION,
            "line_list_version": line_list_version,
            "source_registry": base["source_registry"].astype(str),
            "field": base["field"].astype(str),
            "mjd": base["mjd"].astype(np.int32),
            "catalogid": base["catalogid"].astype(str),
            "spectrum_name": base["spectrum_name"].astype(str),
            "spec_file": base["spec_file"].astype(str),
            "raw_path": base["raw_path"].astype(str),
            "manifest_shard_id": base["manifest_shard_id"].astype(np.int16),
            "line_id": feature.line_id,
            "family": feature.family,
            "arm": feature.arm,
            "reference_kind": feature.reference_kind,
            "air_reference_angstrom": feature.air_reference_angstrom,
            "vacuum_reference_angstrom": feature.vacuum_reference_angstrom,
            "helio_rv_kms": helio,
            "expected_stored_angstrom": expected[feature_index],
            "measured_stored_angstrom": measured,
            "wavelength_residual_angstrom": residual_angstrom,
            "wavelength_residual_kms": residual_kms,
            "wavelength_uncertainty_kms": fit["wavelength_uncertainty_kms"],
            "sky_amplitude": fit["sky_amplitude"],
            "sky_amplitude_snr": fit["sky_amplitude_snr"],
            "sky_width_kms": width_kms,
            "sky_width_angstrom": width_angstrom,
            "baseline_noise": fit["baseline_noise"],
            "sky_fit_status": feature_status,
            "search_boundary": fit["search_boundary"],
            "pixel_count": np.int16(pixel_count),
            "valid_pixel_count": fit["valid_pixel_count"],
            "and_mask_fraction": and_mask_fraction,
            "or_mask_fraction": or_mask_fraction,
            "median_wdisp_pixels": median_wdisp,
            "median_wresl": median_wresl,
            "negative_wresl_fraction": negative_wresl_fraction,
            "vacuum_header": vacuum_header,
            "nexp": nexp,
            "file_load_status": load_status,
            "file_error": errors,
        })
        frames.append(frame.loc[:, OUTPUT_COLUMNS])
    result = pd.concat(frames, ignore_index=True)
    expected_rows = spectrum_count * feature_count
    if len(result) != expected_rows or tuple(result.columns) != OUTPUT_COLUMNS:
        raise RuntimeError("Stable sky-RV output schema or row conservation failed")
    return result


def ensure_output_schema(table: pd.DataFrame) -> None:
    """Raise if a table does not exactly match the public long-form schema."""

    if tuple(table.columns) != OUTPUT_COLUMNS:
        missing = sorted(set(OUTPUT_COLUMNS) - set(table.columns))
        extra = sorted(set(table.columns) - set(OUTPUT_COLUMNS))
        raise ValueError(f"Sky-RV schema mismatch; missing={missing}, extra={extra}")
