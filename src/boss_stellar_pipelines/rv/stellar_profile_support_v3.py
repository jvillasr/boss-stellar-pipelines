#!/usr/bin/env python
"""Na-free stellar-line profile support diagnostics for classifier v3.

This module measures whether the saved full, blue, and red RV solutions are
supported by the stellar absorption profiles in one epoch.  It deliberately
does not inspect same-star temporal information, classifier labels, or Na I D
profiles.  The outputs are provisional diagnostics and have no classifier
side effects.

The public entry point is :func:`assess_stellar_profile_support`.  It returns
one family-level table plus traceable line- and trial-level sidecars.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import h5py
import numpy as np
import pandas as pd


C_KMS = 299792.458
STELLAR_PROFILE_SUPPORT_VERSION = "stellar_profile_support_v3"
STELLAR_PROFILE_SUPPORT_SCHEMA_VERSION = "1.1.0"
DEFAULT_TRIAL_RVS_KMS = np.arange(-500.0, 500.0 + 0.5, 10.0)
# These values are full widths at half maximum (FWHM), matching MINATO's
# stellar-profile parameterisation exactly.
DEFAULT_PROFILE_WIDTHS_ANGSTROM = np.asarray(
    [0.8, 1.5, 2.7, 4.5, 7.5, 12.0], dtype=float
)
DEFAULT_STUDENT_T_NU = 8.0
DEFAULT_DETECTION_THRESHOLD_2DLOGL = 9.0
DEFAULT_SAVED_CONSISTENCY_KMS = 60.0
DEFAULT_SAVED_MISMATCH_THRESHOLD_2DLOGL = 9.0
DEFAULT_MIN_INFORMATIVE_LINES = 2
MIN_VALID_PIXELS = 8
DEFAULT_FLUX_INTEGRITY_MIN_FINITE_POSITIVE_IVAR_FRACTION = 0.5
DEFAULT_FLUX_INTEGRITY_MAX_OUTSIDE_NOMINAL_FRACTION = 0.5
DEFAULT_NOMINAL_FLUX_RANGE = (0.2, 2.0)

DIAGNOSTIC_STATUS = "provisional_not_validated"


@dataclass(frozen=True)
class StellarLine:
    """Configuration for one air-wavelength stellar absorption line."""

    line_id: str
    centre_air_angstrom: float
    window_lo_air_angstrom: float
    window_hi_air_angstrom: float
    profile_kind: str

    def __post_init__(self) -> None:
        if self.profile_kind not in {"gaussian", "lorentzian"}:
            raise ValueError(f"Unknown profile kind {self.profile_kind!r}")
        if not self.window_lo_air_angstrom < self.window_hi_air_angstrom:
            raise ValueError(f"Invalid window for stellar line {self.line_id}")


STELLAR_LINES: dict[str, StellarLine] = {
    "4026": StellarLine("4026", 4026.22221, 4013.0, 4039.0, "gaussian"),
    "4102": StellarLine("4102", 4101.7414, 4077.0, 4128.0, "lorentzian"),
    "4144": StellarLine("4144", 4143.761, 4131.0, 4166.0, "gaussian"),
    "4340": StellarLine("4340", 4340.471, 4310.0, 4370.0, "lorentzian"),
    "4388": StellarLine("4388", 4387.9296, 4373.0, 4403.0, "gaussian"),
    "4471": StellarLine("4471", 4471.51829, 4454.0, 4487.0, "gaussian"),
    "4713": StellarLine("4713", 4713.17111, 4697.0, 4728.0, "gaussian"),
    "4542": StellarLine("4542", 4541.63924, 4533.0, 4551.0, "gaussian"),
    "4686": StellarLine("4686", 4685.70384, 4672.0, 4700.0, "gaussian"),
    "5412": StellarLine("5412", 5411.57874, 5401.0, 5415.0, "gaussian"),
    "5876": StellarLine("5876", 5875.687499, 5863.0, 5889.0, "gaussian"),
    "6678": StellarLine("6678", 6678.15174, 6658.0, 6698.0, "gaussian"),
    "9015": StellarLine("9015", 9015.0, 8990.0, 9040.0, "lorentzian"),
    "9229": StellarLine("9229", 9229.0, 9205.0, 9255.0, "lorentzian"),
    "9546": StellarLine("9546", 9546.0, 9520.0, 9575.0, "lorentzian"),
}

BLUE_LINE_IDS = ("4026", "4102", "4144", "4340", "4388", "4471", "4713")
RED_LINE_IDS = ("5876", "6678", "9015", "9229", "9546")
FULL_ADDITIONAL_LINE_IDS = ("4542", "4686", "5412")
FULL_LINE_IDS = BLUE_LINE_IDS + FULL_ADDITIONAL_LINE_IDS + RED_LINE_IDS
FAMILY_LINE_IDS: dict[str, tuple[str, ...]] = {
    "full": FULL_LINE_IDS,
    "blue": BLUE_LINE_IDS,
    "red": RED_LINE_IDS,
}

# He II 5412 has a narrow saved spectral window.  It remains visible in the
# line sidecar, but is excluded from the full-family aggregate so that the
# aggregate is population-comparable when Cloud RVs shift it out of that
# window.
FAMILY_AGGREGATE_EXCLUSIONS = {
    "full": frozenset({"5412", "5876"}),
    "red": frozenset({"5876"}),
}
FAMILY_AGGREGATE_EXCLUSION_REASONS = {
    ("full", "5412"): "population_comparability_exclusion",
    ("full", "5876"): "na_d_blend_risk_exclusion",
    ("red", "5876"): "na_d_blend_risk_exclusion",
}
# Sidecar-only lines must not veto another family through the shared
# epoch-integrity guard.  Their own window-integrity diagnostics remain
# available in the line table.
EPOCH_INTEGRITY_EXCLUDED_LINE_IDS = frozenset({"5412", "5876"})

NA_D_AIR_ANGSTROM = (5889.950, 5895.924)
for _line in STELLAR_LINES.values():
    if any(np.isclose(_line.centre_air_angstrom, value, atol=0.2) for value in NA_D_AIR_ANGSTROM):
        raise AssertionError("Na I D must be absent from stellar profile support")
for _family_lines in FAMILY_LINE_IDS.values():
    if any(line_id not in STELLAR_LINES for line_id in _family_lines):
        raise AssertionError("Family configuration references an unknown stellar line")


FAMILY_OUTPUT_COLUMNS = (
    "stellar_profile_support_version",
    "stellar_profile_support_schema_version",
    "family",
    "saved_rv_kms",
    "profile_support_assessed",
    "eligible_line_count",
    "informative_line_count",
    "saved_consistent_line_count",
    "joint_best_rv_kms",
    "joint_best_abs_offset_kms",
    "joint_saved_mismatch_2dlogl",
    "profile_support_reason",
    "diagnostic_status",
    "detection_threshold_2dlogl",
    "saved_consistency_kms",
    "saved_mismatch_threshold_2dlogl",
    "minimum_informative_lines",
    "population_label",
    "lines_used_policy",
    "lines_used_provenance_available",
    "epoch_stellar_window_pixel_count",
    "epoch_finite_positive_ivar_fraction",
    "epoch_valid_flux_outside_nominal_fraction",
    "epoch_flux_integrity_catastrophic",
    "epoch_flux_integrity_reason",
    "flux_integrity_min_finite_positive_ivar_fraction",
    "flux_integrity_max_outside_nominal_fraction",
    "nominal_flux_min",
    "nominal_flux_max",
)

LINE_OUTPUT_COLUMNS = (
    "stellar_profile_support_version",
    "stellar_profile_support_schema_version",
    "family",
    "line_id",
    "centre_air_angstrom",
    "window_lo_air_angstrom",
    "window_hi_air_angstrom",
    "profile_kind",
    "included_in_family_aggregate",
    "family_aggregate_exclusion_reason",
    "lines_used_policy",
    "lines_used_provenance_available",
    "listed_in_lines_used",
    "saved_rv_kms",
    "saved_centre_air_angstrom",
    "window_pixel_count",
    "valid_pixel_count",
    "window_finite_positive_ivar_fraction",
    "window_valid_flux_outside_nominal_fraction",
    "window_flux_integrity_catastrophic",
    "window_flux_integrity_reason",
    "line_eligible",
    "line_eligibility_reason",
    "continuum_logl",
    "line_best_logl",
    "line_best_rv_kms",
    "line_best_width_angstrom",
    "line_detection_2dlogl",
    "line_detection_threshold_pass_raw",
    "line_informative",
    "line_informative_reason",
    "line_saved_logl",
    "line_saved_mismatch_2dlogl",
    "line_best_abs_offset_kms",
    "line_saved_consistent",
    "diagnostic_status",
)

TRIAL_OUTPUT_COLUMNS = (
    "stellar_profile_support_version",
    "stellar_profile_support_schema_version",
    "family",
    "line_id",
    "lines_used_policy",
    "trial_rv_kms",
    "profile_logl",
    "best_width_angstrom",
    "trial_eligible",
    "trial_eligibility_reason",
    "is_saved_rv_trial",
    "diagnostic_status",
)


@dataclass(frozen=True)
class StellarProfileSupportResult:
    """Family summary and traceable long-form diagnostic sidecars."""

    family_summary: pd.DataFrame
    line_diagnostics: pd.DataFrame
    trial_diagnostics: pd.DataFrame


def relativistic_doppler_factor(rv_kms: float | np.ndarray) -> float | np.ndarray:
    """Return the exact longitudinal relativistic Doppler factor."""

    rv = np.asarray(rv_kms, dtype=float)
    beta = rv / C_KMS
    if np.any(np.abs(beta) >= 1.0):
        raise ValueError("Absolute RV must be smaller than the speed of light")
    factor = np.sqrt((1.0 + beta) / (1.0 - beta))
    return float(factor) if factor.ndim == 0 else factor


def compose_rvs(rv_a_kms: float, rv_b_kms: float) -> float:
    """Compose two collinear RV shifts using their exact Doppler factors."""

    factor = float(relativistic_doppler_factor(rv_a_kms)) * float(
        relativistic_doppler_factor(rv_b_kms)
    )
    factor_squared = factor * factor
    return C_KMS * (factor_squared - 1.0) / (factor_squared + 1.0)


def relative_rv(rv_kms: float, reference_rv_kms: float) -> float:
    """Return ``rv_kms`` in the exact rest frame of ``reference_rv_kms``."""

    return compose_rvs(rv_kms, -reference_rv_kms)


def shifted_air_wavelength(rest_air_angstrom: float, rv_kms: float) -> float:
    """Shift an air wavelength with the exact relativistic Doppler factor."""

    return float(rest_air_angstrom * relativistic_doppler_factor(rv_kms))


def vacuum_to_air(wavelength_vacuum: np.ndarray) -> np.ndarray:
    """Convert vacuum wavelengths in Angstrom to standard SDSS air values."""

    wavelength = np.asarray(wavelength_vacuum, dtype=float)
    if np.any(~np.isfinite(wavelength)) or np.any(wavelength <= 0.0):
        raise ValueError("Vacuum wavelengths must be finite and positive")
    return wavelength / (
        1.0
        + 2.735182e-4
        + 131.4182 / wavelength**2
        + 2.76249e8 / wavelength**4
    )


def load_normalised_spectrum_hdf5(
    h5_path: str | Path,
    group: str,
) -> dict[str, np.ndarray]:
    """Load the arrays needed by this diagnostic from one normalised spectrum.

    The canonical store uses ``LOGLAM`` in vacuum.  A direct ``WAVE_AIR``
    dataset is also accepted for small test or derived stores.
    """

    path = Path(h5_path)
    with h5py.File(path, "r") as handle:
        if group not in handle:
            raise KeyError(f"{group!r} is absent from {path}")
        node = handle[group]
        if "WAVE_AIR" in node:
            wavelength_air = np.asarray(node["WAVE_AIR"], dtype=float)
        elif "LOGLAM" in node:
            wavelength_air = vacuum_to_air(10.0 ** np.asarray(node["LOGLAM"], dtype=float))
        else:
            raise KeyError(f"{group!r} has neither WAVE_AIR nor LOGLAM")
        flux = np.asarray(node["FLUX"], dtype=float)
        ivar = np.asarray(node["IVAR"], dtype=float)
    _validate_spectrum_arrays(wavelength_air, flux, ivar)
    return {"wavelength_air": wavelength_air, "flux": flux, "ivar": ivar}


def _validate_spectrum_arrays(
    wavelength_air: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
) -> None:
    arrays = (np.asarray(wavelength_air), np.asarray(flux), np.asarray(ivar))
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Spectrum arrays must be one-dimensional")
    if not (arrays[0].shape == arrays[1].shape == arrays[2].shape):
        raise ValueError("Spectrum arrays must have matching shapes")


def _flux_integrity_diagnostics(
    flux: np.ndarray,
    ivar: np.ndarray,
    *,
    minimum_finite_positive_ivar_fraction: float,
    maximum_outside_nominal_fraction: float,
    nominal_flux_min: float,
    nominal_flux_max: float,
) -> dict[str, Any]:
    """Return diagnostic-only integrity metrics for a supplied pixel set."""

    flux_values = np.asarray(flux, dtype=float)
    ivar_values = np.asarray(ivar, dtype=float)
    if flux_values.shape != ivar_values.shape:
        raise ValueError("Flux-integrity arrays must have matching shapes")
    pixel_count = int(flux_values.size)
    if pixel_count == 0:
        return {
            "pixel_count": 0,
            "finite_positive_ivar_fraction": np.nan,
            "valid_flux_outside_nominal_fraction": np.nan,
            "flux_integrity_catastrophic": True,
            "flux_integrity_reason": "catastrophic_no_pixels",
        }

    finite_positive_ivar = np.isfinite(ivar_values) & (ivar_values > 0.0)
    ivar_fraction = float(finite_positive_ivar.mean())
    valid_flux = finite_positive_ivar & np.isfinite(flux_values)
    if valid_flux.any():
        outside_fraction = float(
            (
                (flux_values[valid_flux] < nominal_flux_min)
                | (flux_values[valid_flux] > nominal_flux_max)
            ).mean()
        )
    else:
        outside_fraction = np.nan

    reasons: list[str] = []
    if ivar_fraction < minimum_finite_positive_ivar_fraction:
        reasons.append("low_finite_positive_ivar_fraction")
    if not valid_flux.any():
        reasons.append("no_valid_flux_pixels")
    elif outside_fraction > maximum_outside_nominal_fraction:
        reasons.append("extreme_flux_fraction")
    catastrophic = bool(reasons)
    return {
        "pixel_count": pixel_count,
        "finite_positive_ivar_fraction": ivar_fraction,
        "valid_flux_outside_nominal_fraction": outside_fraction,
        "flux_integrity_catastrophic": catastrophic,
        "flux_integrity_reason": (
            "catastrophic_" + ";".join(reasons)
            if catastrophic
            else "no_catastrophic_flux_integrity_issue"
        ),
    }


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _parse_line_ids(value: Any) -> set[str] | None:
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        if not value.strip() or value.strip().lower() in {"none", "nan"}:
            return None
        if value.strip() == "[]":
            return set()
        tokens = re.findall(r"(?<!\d)(\d{4})(?!\d)", value)
    elif isinstance(value, Iterable):
        tokens = []
        for item in value:
            tokens.extend(re.findall(r"(?<!\d)(\d{4})(?!\d)", str(item)))
    else:
        tokens = re.findall(r"(?<!\d)(\d{4})(?!\d)", str(value))
    return {token for token in tokens if token in STELLAR_LINES}


def _normalise_lines_used(
    lines_used: Mapping[str, Any] | Iterable[Any] | str | None,
) -> dict[str, set[str] | None]:
    if isinstance(lines_used, Mapping):
        return {
            family: _parse_line_ids(lines_used.get(family))
            for family in FAMILY_LINE_IDS
        }
    parsed = _parse_line_ids(lines_used)
    return {family: parsed for family in FAMILY_LINE_IDS}


def _trial_grid(base_grid: np.ndarray, saved_rv_kms: float) -> np.ndarray:
    values = np.concatenate([np.asarray(base_grid, dtype=float), [saved_rv_kms]])
    values = values[np.isfinite(values)]
    return np.unique(values)


def _profile_values(
    wavelength_air: np.ndarray,
    centre_air_angstrom: float,
    width_angstrom: float,
    profile_kind: str,
) -> np.ndarray:
    delta = wavelength_air - centre_air_angstrom
    if profile_kind == "gaussian":
        sigma = float(width_angstrom) / 2.355
        return np.exp(-(delta**2) / (2.0 * sigma**2))
    if profile_kind == "lorentzian":
        fwhm_squared = float(width_angstrom) ** 2
        return fwhm_squared / (4.0 * delta**2 + fwhm_squared)
    raise ValueError(f"Unknown profile kind {profile_kind!r}")


def _solve_least_squares_with_weights(
    design: np.ndarray,
    flux: np.ndarray,
    weights: np.ndarray,
    nonnegative_coefficient: int | None = None,
) -> np.ndarray:
    sqrt_weight = np.sqrt(weights)
    coefficients, *_ = np.linalg.lstsq(
        design * sqrt_weight[:, None], flux * sqrt_weight, rcond=None
    )
    if (
        nonnegative_coefficient is not None
        and coefficients[nonnegative_coefficient] < 0.0
    ):
        retained = [
            index
            for index in range(design.shape[1])
            if index != nonnegative_coefficient
        ]
        reduced, *_ = np.linalg.lstsq(
            design[:, retained] * sqrt_weight[:, None],
            flux * sqrt_weight,
            rcond=None,
        )
        coefficients = np.zeros(design.shape[1], dtype=float)
        coefficients[retained] = reduced
    return coefficients


def _student_t_logl(residual: np.ndarray, ivar: np.ndarray, nu: float) -> float:
    standardised = residual * np.sqrt(ivar)
    return float(-0.5 * (nu + 1.0) * np.log1p(standardised**2 / nu).sum())


def _student_t_irls(
    design: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    nu: float,
    *,
    nonnegative_coefficient: int | None = None,
    maximum_iterations: int = 40,
    tolerance: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit Student-t regression deterministically by constrained IRLS."""

    coefficients = _solve_least_squares_with_weights(
        design,
        flux,
        ivar,
        nonnegative_coefficient,
    )
    previous_model = design @ coefficients
    for _ in range(maximum_iterations):
        residual = flux - previous_model
        standardised_squared = residual**2 * ivar
        robust_weight = (nu + 1.0) / (nu + standardised_squared)
        coefficients = _solve_least_squares_with_weights(
            design,
            flux,
            ivar * robust_weight,
            nonnegative_coefficient,
        )
        model = design @ coefficients
        scale = 1.0 + float(np.max(np.abs(previous_model)))
        if float(np.max(np.abs(model - previous_model))) <= tolerance * scale:
            previous_model = model
            break
        previous_model = model
    residual = flux - previous_model
    return coefficients, residual, _student_t_logl(residual, ivar, nu)


def _continuum_fit(
    x: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    nu: float,
) -> tuple[float, np.ndarray]:
    design = np.column_stack([np.ones_like(x), x])
    _, _, logl = _student_t_irls(design, flux, ivar, nu)
    return logl, design


def _profile_fit_logl(
    continuum_design: np.ndarray,
    profile: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    nu: float,
    continuum_logl: float,
) -> float:
    # The third coefficient is the non-negative absorption depth A in
    # c0 + c1*x - A*profile.
    design = np.column_stack([continuum_design, -profile])
    coefficients, _, logl = _student_t_irls(
        design,
        flux,
        ivar,
        nu,
        nonnegative_coefficient=2,
    )
    if coefficients[2] <= 0.0:
        return continuum_logl
    return max(logl, continuum_logl)


def _empty_line_row(
    family: str,
    line: StellarLine,
    saved_rv_kms: float | None,
    included_in_aggregate: bool,
    aggregate_exclusion_reason: str,
    lines_used_policy: str,
    lines_used_provenance_available: bool,
    listed: bool | None,
    reason: str,
) -> dict[str, Any]:
    saved_centre = (
        shifted_air_wavelength(line.centre_air_angstrom, saved_rv_kms)
        if saved_rv_kms is not None
        else np.nan
    )
    return {
        "stellar_profile_support_version": STELLAR_PROFILE_SUPPORT_VERSION,
        "stellar_profile_support_schema_version": (
            STELLAR_PROFILE_SUPPORT_SCHEMA_VERSION
        ),
        "family": family,
        "line_id": line.line_id,
        "centre_air_angstrom": line.centre_air_angstrom,
        "window_lo_air_angstrom": line.window_lo_air_angstrom,
        "window_hi_air_angstrom": line.window_hi_air_angstrom,
        "profile_kind": line.profile_kind,
        "included_in_family_aggregate": included_in_aggregate,
        "family_aggregate_exclusion_reason": aggregate_exclusion_reason,
        "lines_used_policy": lines_used_policy,
        "lines_used_provenance_available": lines_used_provenance_available,
        "listed_in_lines_used": pd.NA if listed is None else listed,
        "saved_rv_kms": np.nan if saved_rv_kms is None else saved_rv_kms,
        "saved_centre_air_angstrom": saved_centre,
        "window_pixel_count": 0,
        "valid_pixel_count": 0,
        "window_finite_positive_ivar_fraction": np.nan,
        "window_valid_flux_outside_nominal_fraction": np.nan,
        "window_flux_integrity_catastrophic": True,
        "window_flux_integrity_reason": "catastrophic_no_pixels",
        "line_eligible": False,
        "line_eligibility_reason": reason,
        "continuum_logl": np.nan,
        "line_best_logl": np.nan,
        "line_best_rv_kms": np.nan,
        "line_best_width_angstrom": np.nan,
        "line_detection_2dlogl": np.nan,
        "line_detection_threshold_pass_raw": False,
        "line_informative": False,
        "line_informative_reason": "line_not_assessed",
        "line_saved_logl": np.nan,
        "line_saved_mismatch_2dlogl": np.nan,
        "line_best_abs_offset_kms": np.nan,
        "line_saved_consistent": False,
        "diagnostic_status": DIAGNOSTIC_STATUS,
    }


def _assess_line(
    *,
    family: str,
    line: StellarLine,
    wavelength_air: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    saved_rv_kms: float | None,
    trial_rvs_kms: np.ndarray,
    widths_angstrom: np.ndarray,
    student_t_nu: float,
    detection_threshold_2dlogl: float,
    saved_consistency_kms: float,
    included_in_aggregate: bool,
    aggregate_exclusion_reason: str,
    lines_used_policy: str,
    lines_used_provenance_available: bool,
    listed_in_lines_used: bool | None,
    restrict_to_lines_used: bool,
    epoch_flux_integrity_catastrophic: bool,
    flux_integrity_min_finite_positive_ivar_fraction: float,
    flux_integrity_max_outside_nominal_fraction: float,
    nominal_flux_min: float,
    nominal_flux_max: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray | None]:
    window_selected = (
        (wavelength_air >= line.window_lo_air_angstrom)
        & (wavelength_air <= line.window_hi_air_angstrom)
        & np.isfinite(wavelength_air)
    )
    window_integrity = _flux_integrity_diagnostics(
        flux[window_selected],
        ivar[window_selected],
        minimum_finite_positive_ivar_fraction=(
            flux_integrity_min_finite_positive_ivar_fraction
        ),
        maximum_outside_nominal_fraction=(
            flux_integrity_max_outside_nominal_fraction
        ),
        nominal_flux_min=nominal_flux_min,
        nominal_flux_max=nominal_flux_max,
    )
    valid_selected = (
        window_selected
        & np.isfinite(flux)
        & np.isfinite(ivar)
        & (ivar > 0.0)
    )

    def empty_result(reason: str) -> tuple[dict[str, Any], list[dict[str, Any]], None]:
        row = _empty_line_row(
            family,
            line,
            saved_rv_kms,
            included_in_aggregate,
            aggregate_exclusion_reason,
            lines_used_policy,
            lines_used_provenance_available,
            listed_in_lines_used,
            reason,
        )
        row.update(
            {
                "window_pixel_count": window_integrity["pixel_count"],
                "valid_pixel_count": int(valid_selected.sum()),
                "window_finite_positive_ivar_fraction": window_integrity[
                    "finite_positive_ivar_fraction"
                ],
                "window_valid_flux_outside_nominal_fraction": window_integrity[
                    "valid_flux_outside_nominal_fraction"
                ],
                "window_flux_integrity_catastrophic": window_integrity[
                    "flux_integrity_catastrophic"
                ],
                "window_flux_integrity_reason": window_integrity[
                    "flux_integrity_reason"
                ],
            }
        )
        return row, [], None

    if saved_rv_kms is None:
        return empty_result("missing_saved_family_rv")
    if restrict_to_lines_used and listed_in_lines_used is not True:
        return empty_result("not_listed_in_lines_used_under_explicit_restriction")

    saved_centre = shifted_air_wavelength(line.centre_air_angstrom, saved_rv_kms)
    if not line.window_lo_air_angstrom <= saved_centre <= line.window_hi_air_angstrom:
        return empty_result("saved_line_centre_outside_window")

    wave = wavelength_air[valid_selected]
    local_flux = flux[valid_selected]
    local_ivar = ivar[valid_selected]
    if wave.size < MIN_VALID_PIXELS:
        return empty_result("fewer_than_eight_valid_pixels")

    midpoint = 0.5 * (line.window_lo_air_angstrom + line.window_hi_air_angstrom)
    half_width = 0.5 * (line.window_hi_air_angstrom - line.window_lo_air_angstrom)
    x = (wave - midpoint) / half_width
    continuum_logl, continuum_design = _continuum_fit(
        x, local_flux, local_ivar, student_t_nu
    )

    curve = np.full(trial_rvs_kms.size, -np.inf, dtype=float)
    best_widths = np.full(trial_rvs_kms.size, np.nan, dtype=float)
    trial_eligible = np.zeros(trial_rvs_kms.size, dtype=bool)
    for index, trial_rv in enumerate(trial_rvs_kms):
        trial_centre = shifted_air_wavelength(line.centre_air_angstrom, trial_rv)
        if not line.window_lo_air_angstrom <= trial_centre <= line.window_hi_air_angstrom:
            continue
        trial_eligible[index] = True
        width_scores = []
        for width in widths_angstrom:
            profile = _profile_values(wave, trial_centre, width, line.profile_kind)
            width_scores.append(
                _profile_fit_logl(
                    continuum_design,
                    profile,
                    local_flux,
                    local_ivar,
                    student_t_nu,
                    continuum_logl,
                )
            )
        best_width_index = int(np.argmax(width_scores))
        curve[index] = float(width_scores[best_width_index])
        best_widths[index] = float(widths_angstrom[best_width_index])

    best_index = int(np.argmax(curve))
    # The exact saved value is appended to the regular grid.  Use exact
    # equality here so a relativistically composed value lying a few m/s from
    # a regular 10 km/s point is not mistaken for two saved trials.
    saved_indices = np.flatnonzero(trial_rvs_kms == saved_rv_kms)
    if saved_indices.size != 1:
        raise RuntimeError("Saved RV must appear exactly once in the trial grid")
    saved_index = int(saved_indices[0])
    best_rv = float(trial_rvs_kms[best_index])
    best_logl = float(curve[best_index])
    saved_logl = float(curve[saved_index])
    detection = max(0.0, 2.0 * (best_logl - continuum_logl))
    mismatch = max(0.0, 2.0 * (best_logl - saved_logl))
    absolute_offset = abs(relative_rv(best_rv, saved_rv_kms))
    raw_detection_pass = detection >= detection_threshold_2dlogl
    if bool(window_integrity["flux_integrity_catastrophic"]):
        informative = False
        informative_reason = "excluded_catastrophic_window_flux_integrity"
    elif epoch_flux_integrity_catastrophic:
        informative = False
        informative_reason = "excluded_catastrophic_epoch_flux_integrity"
    elif raw_detection_pass:
        informative = True
        informative_reason = "informative"
    else:
        informative = False
        informative_reason = "detection_below_provisional_threshold"
    saved_consistent = informative and absolute_offset <= saved_consistency_kms

    line_row = {
        "stellar_profile_support_version": STELLAR_PROFILE_SUPPORT_VERSION,
        "stellar_profile_support_schema_version": (
            STELLAR_PROFILE_SUPPORT_SCHEMA_VERSION
        ),
        "family": family,
        "line_id": line.line_id,
        "centre_air_angstrom": line.centre_air_angstrom,
        "window_lo_air_angstrom": line.window_lo_air_angstrom,
        "window_hi_air_angstrom": line.window_hi_air_angstrom,
        "profile_kind": line.profile_kind,
        "included_in_family_aggregate": included_in_aggregate,
        "family_aggregate_exclusion_reason": aggregate_exclusion_reason,
        "lines_used_policy": lines_used_policy,
        "lines_used_provenance_available": lines_used_provenance_available,
        "listed_in_lines_used": (
            pd.NA if listed_in_lines_used is None else listed_in_lines_used
        ),
        "saved_rv_kms": saved_rv_kms,
        "saved_centre_air_angstrom": saved_centre,
        "window_pixel_count": int(window_integrity["pixel_count"]),
        "valid_pixel_count": int(wave.size),
        "window_finite_positive_ivar_fraction": window_integrity[
            "finite_positive_ivar_fraction"
        ],
        "window_valid_flux_outside_nominal_fraction": window_integrity[
            "valid_flux_outside_nominal_fraction"
        ],
        "window_flux_integrity_catastrophic": window_integrity[
            "flux_integrity_catastrophic"
        ],
        "window_flux_integrity_reason": window_integrity[
            "flux_integrity_reason"
        ],
        "line_eligible": True,
        "line_eligibility_reason": "eligible",
        "continuum_logl": continuum_logl,
        "line_best_logl": best_logl,
        "line_best_rv_kms": best_rv,
        "line_best_width_angstrom": float(best_widths[best_index]),
        "line_detection_2dlogl": detection,
        "line_detection_threshold_pass_raw": raw_detection_pass,
        "line_informative": informative,
        "line_informative_reason": informative_reason,
        "line_saved_logl": saved_logl,
        "line_saved_mismatch_2dlogl": mismatch,
        "line_best_abs_offset_kms": absolute_offset,
        "line_saved_consistent": saved_consistent,
        "diagnostic_status": DIAGNOSTIC_STATUS,
    }
    trial_rows = []
    for rv, logl, width, eligible in zip(
        trial_rvs_kms, curve, best_widths, trial_eligible, strict=True
    ):
        trial_rows.append(
            {
                "stellar_profile_support_version": STELLAR_PROFILE_SUPPORT_VERSION,
                "stellar_profile_support_schema_version": (
                    STELLAR_PROFILE_SUPPORT_SCHEMA_VERSION
                ),
                "family": family,
                "line_id": line.line_id,
                "lines_used_policy": lines_used_policy,
                "trial_rv_kms": float(rv),
                "profile_logl": float(logl) if eligible else np.nan,
                "best_width_angstrom": float(width) if eligible else np.nan,
                "trial_eligible": bool(eligible),
                "trial_eligibility_reason": (
                    "eligible"
                    if eligible
                    else "trial_line_centre_outside_window"
                ),
                "is_saved_rv_trial": bool(rv == saved_rv_kms),
                "diagnostic_status": DIAGNOSTIC_STATUS,
            }
        )
    return line_row, trial_rows, curve


def assess_stellar_profile_support(
    wavelength_air: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    saved_family_rvs: Mapping[str, Any],
    *,
    lines_used: Mapping[str, Any] | Iterable[Any] | str | None = None,
    population_label: str | None = None,
    trial_rvs_kms: np.ndarray = DEFAULT_TRIAL_RVS_KMS,
    profile_widths_angstrom: np.ndarray = DEFAULT_PROFILE_WIDTHS_ANGSTROM,
    student_t_nu: float = DEFAULT_STUDENT_T_NU,
    detection_threshold_2dlogl: float = DEFAULT_DETECTION_THRESHOLD_2DLOGL,
    saved_consistency_kms: float = DEFAULT_SAVED_CONSISTENCY_KMS,
    saved_mismatch_threshold_2dlogl: float = (
        DEFAULT_SAVED_MISMATCH_THRESHOLD_2DLOGL
    ),
    minimum_informative_lines: int = DEFAULT_MIN_INFORMATIVE_LINES,
    restrict_to_lines_used: bool = False,
    flux_integrity_min_finite_positive_ivar_fraction: float = (
        DEFAULT_FLUX_INTEGRITY_MIN_FINITE_POSITIVE_IVAR_FRACTION
    ),
    flux_integrity_max_outside_nominal_fraction: float = (
        DEFAULT_FLUX_INTEGRITY_MAX_OUTSIDE_NOMINAL_FRACTION
    ),
    nominal_flux_range: tuple[float, float] = DEFAULT_NOMINAL_FLUX_RANGE,
) -> StellarProfileSupportResult:
    """Assess direct stellar profile support for one epoch.

    Parameters are deliberately restricted to one-epoch spectral arrays and
    saved stellar-family RVs.  Extra saved RV keys, including a possible
    legacy ``na`` key, are ignored.  Production ``lines_used`` metadata are
    star-wide and therefore provenance-only by default; the explicit
    ``restrict_to_lines_used`` switch exists only for diagnostic comparisons.
    No result from this function is a validated pathology or an adopted
    classifier label.
    """

    wavelength = np.asarray(wavelength_air, dtype=float)
    flux_values = np.asarray(flux, dtype=float)
    ivar_values = np.asarray(ivar, dtype=float)
    _validate_spectrum_arrays(wavelength, flux_values, ivar_values)
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    flux_values = flux_values[order]
    ivar_values = ivar_values[order]

    base_trials = np.asarray(trial_rvs_kms, dtype=float)
    widths = np.asarray(profile_widths_angstrom, dtype=float)
    if base_trials.ndim != 1 or not np.isfinite(base_trials).all():
        raise ValueError("Trial RVs must be a finite one-dimensional array")
    if (
        widths.ndim != 1
        or widths.size == 0
        or not np.isfinite(widths).all()
        or np.any(widths <= 0.0)
    ):
        raise ValueError("Profile widths must be finite and positive")
    if student_t_nu <= 0.0:
        raise ValueError("Student-t degrees of freedom must be positive")
    if (
        detection_threshold_2dlogl < 0.0
        or saved_consistency_kms < 0.0
        or saved_mismatch_threshold_2dlogl < 0.0
    ):
        raise ValueError("Diagnostic thresholds must be non-negative")
    if minimum_informative_lines < 1:
        raise ValueError("minimum_informative_lines must be positive")
    if not 0.0 <= flux_integrity_min_finite_positive_ivar_fraction <= 1.0:
        raise ValueError("Minimum finite positive-IVAR fraction must lie in [0, 1]")
    if not 0.0 <= flux_integrity_max_outside_nominal_fraction <= 1.0:
        raise ValueError("Maximum outside-nominal flux fraction must lie in [0, 1]")
    if len(nominal_flux_range) != 2:
        raise ValueError("nominal_flux_range must contain two bounds")
    nominal_flux_min, nominal_flux_max = map(float, nominal_flux_range)
    if not (
        np.isfinite(nominal_flux_min)
        and np.isfinite(nominal_flux_max)
        and nominal_flux_min < nominal_flux_max
    ):
        raise ValueError("Nominal flux bounds must be finite and increasing")

    # The epoch integrity diagnostic covers the union of configured stellar
    # windows, not arbitrary wavelengths such as Na I D.  This preserves the
    # diagnostic's explicit Na independence.
    epoch_stellar_window = np.zeros(wavelength.size, dtype=bool)
    for line_id, line in STELLAR_LINES.items():
        if line_id in EPOCH_INTEGRITY_EXCLUDED_LINE_IDS:
            continue
        epoch_stellar_window |= (
            (wavelength >= line.window_lo_air_angstrom)
            & (wavelength <= line.window_hi_air_angstrom)
            & np.isfinite(wavelength)
        )
    epoch_integrity = _flux_integrity_diagnostics(
        flux_values[epoch_stellar_window],
        ivar_values[epoch_stellar_window],
        minimum_finite_positive_ivar_fraction=(
            flux_integrity_min_finite_positive_ivar_fraction
        ),
        maximum_outside_nominal_fraction=(
            flux_integrity_max_outside_nominal_fraction
        ),
        nominal_flux_min=nominal_flux_min,
        nominal_flux_max=nominal_flux_max,
    )

    selected_lines = _normalise_lines_used(lines_used)
    if restrict_to_lines_used and lines_used is None:
        raise ValueError(
            "restrict_to_lines_used=True requires explicit lines_used provenance"
        )
    if restrict_to_lines_used:
        selected_lines = {
            family: (set() if values is None else values)
            for family, values in selected_lines.items()
        }
    lines_used_policy = (
        "explicit_diagnostic_restriction"
        if restrict_to_lines_used
        else "star_wide_provenance_only"
    )
    family_rows: list[dict[str, Any]] = []
    line_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []

    for family, line_ids in FAMILY_LINE_IDS.items():
        saved_rv = _finite_number(saved_family_rvs.get(family))
        family_trials = (
            _trial_grid(base_trials, saved_rv)
            if saved_rv is not None
            else np.unique(base_trials)
        )
        family_line_rows: list[dict[str, Any]] = []
        informative_curves: list[np.ndarray] = []
        line_allowlist = selected_lines[family]
        lines_used_provenance_available = line_allowlist is not None
        exclusions = FAMILY_AGGREGATE_EXCLUSIONS.get(family, frozenset())

        for line_id in line_ids:
            line = STELLAR_LINES[line_id]
            included = line_id not in exclusions
            aggregate_exclusion_reason = FAMILY_AGGREGATE_EXCLUSION_REASONS.get(
                (family, line_id), "included"
            )
            listed = None if line_allowlist is None else line_id in line_allowlist
            line_row, line_trial_rows, curve = _assess_line(
                family=family,
                line=line,
                wavelength_air=wavelength,
                flux=flux_values,
                ivar=ivar_values,
                saved_rv_kms=saved_rv,
                trial_rvs_kms=family_trials,
                widths_angstrom=widths,
                student_t_nu=student_t_nu,
                detection_threshold_2dlogl=detection_threshold_2dlogl,
                saved_consistency_kms=saved_consistency_kms,
                included_in_aggregate=included,
                aggregate_exclusion_reason=aggregate_exclusion_reason,
                lines_used_policy=lines_used_policy,
                lines_used_provenance_available=lines_used_provenance_available,
                listed_in_lines_used=listed,
                restrict_to_lines_used=restrict_to_lines_used,
                epoch_flux_integrity_catastrophic=bool(
                    epoch_integrity["flux_integrity_catastrophic"]
                ),
                flux_integrity_min_finite_positive_ivar_fraction=(
                    flux_integrity_min_finite_positive_ivar_fraction
                ),
                flux_integrity_max_outside_nominal_fraction=(
                    flux_integrity_max_outside_nominal_fraction
                ),
                nominal_flux_min=nominal_flux_min,
                nominal_flux_max=nominal_flux_max,
            )
            family_line_rows.append(line_row)
            line_rows.append(line_row)
            trial_rows.extend(line_trial_rows)
            if included and bool(line_row["line_informative"]) and curve is not None:
                informative_curves.append(curve)

        eligible_count = sum(
            bool(row["line_eligible"]) and bool(row["included_in_family_aggregate"])
            for row in family_line_rows
        )
        informative_count = len(informative_curves)
        saved_consistent_count = sum(
            bool(row["line_saved_consistent"])
            and bool(row["included_in_family_aggregate"])
            for row in family_line_rows
        )
        catastrophic_window_raw_pass_count = sum(
            bool(row["line_detection_threshold_pass_raw"])
            and bool(row["included_in_family_aggregate"])
            and bool(row["window_flux_integrity_catastrophic"])
            for row in family_line_rows
        )
        assessed = saved_rv is not None and informative_count >= minimum_informative_lines

        joint_best_rv = np.nan
        joint_offset = np.nan
        joint_mismatch = np.nan
        if saved_rv is None:
            reason = "not_assessed_missing_saved_family_rv"
        elif bool(epoch_integrity["flux_integrity_catastrophic"]):
            reason = "not_assessed_catastrophic_epoch_flux_integrity"
        elif catastrophic_window_raw_pass_count > 0 and informative_count == 0:
            reason = "not_assessed_catastrophic_stellar_window_integrity"
        elif informative_count == 0:
            reason = "not_assessed_no_informative_stellar_lines"
        elif not assessed:
            reason = "not_assessed_fewer_than_minimum_informative_stellar_lines"
        else:
            joint_curve = np.sum(np.vstack(informative_curves), axis=0)
            joint_best_index = int(np.argmax(joint_curve))
            saved_indices = np.flatnonzero(family_trials == saved_rv)
            if saved_indices.size != 1:
                raise RuntimeError("Saved RV must appear exactly once in the family grid")
            saved_index = int(saved_indices[0])
            joint_best_rv = float(family_trials[joint_best_index])
            joint_offset = abs(relative_rv(joint_best_rv, saved_rv))
            joint_mismatch = max(
                0.0,
                2.0 * float(joint_curve[joint_best_index] - joint_curve[saved_index]),
            )
            if joint_offset <= saved_consistency_kms:
                reason = "diagnostic_saved_rv_supported"
            elif joint_mismatch >= saved_mismatch_threshold_2dlogl:
                reason = (
                    "diagnostic_saved_rv_disagreement_candidate_unvalidated"
                )
            else:
                reason = "diagnostic_saved_rv_weak_disagreement_indeterminate"

        family_rows.append(
            {
                "stellar_profile_support_version": STELLAR_PROFILE_SUPPORT_VERSION,
                "stellar_profile_support_schema_version": (
                    STELLAR_PROFILE_SUPPORT_SCHEMA_VERSION
                ),
                "family": family,
                "saved_rv_kms": np.nan if saved_rv is None else saved_rv,
                "profile_support_assessed": assessed,
                "eligible_line_count": int(eligible_count),
                "informative_line_count": int(informative_count),
                "saved_consistent_line_count": int(saved_consistent_count),
                "joint_best_rv_kms": joint_best_rv,
                "joint_best_abs_offset_kms": joint_offset,
                "joint_saved_mismatch_2dlogl": joint_mismatch,
                "profile_support_reason": reason,
                "diagnostic_status": DIAGNOSTIC_STATUS,
                "detection_threshold_2dlogl": float(detection_threshold_2dlogl),
                "saved_consistency_kms": float(saved_consistency_kms),
                "saved_mismatch_threshold_2dlogl": float(
                    saved_mismatch_threshold_2dlogl
                ),
                "minimum_informative_lines": int(minimum_informative_lines),
                "population_label": population_label,
                "lines_used_policy": lines_used_policy,
                "lines_used_provenance_available": (
                    lines_used_provenance_available
                ),
                "epoch_stellar_window_pixel_count": int(
                    epoch_integrity["pixel_count"]
                ),
                "epoch_finite_positive_ivar_fraction": epoch_integrity[
                    "finite_positive_ivar_fraction"
                ],
                "epoch_valid_flux_outside_nominal_fraction": epoch_integrity[
                    "valid_flux_outside_nominal_fraction"
                ],
                "epoch_flux_integrity_catastrophic": epoch_integrity[
                    "flux_integrity_catastrophic"
                ],
                "epoch_flux_integrity_reason": epoch_integrity[
                    "flux_integrity_reason"
                ],
                "flux_integrity_min_finite_positive_ivar_fraction": float(
                    flux_integrity_min_finite_positive_ivar_fraction
                ),
                "flux_integrity_max_outside_nominal_fraction": float(
                    flux_integrity_max_outside_nominal_fraction
                ),
                "nominal_flux_min": nominal_flux_min,
                "nominal_flux_max": nominal_flux_max,
            }
        )

    family_table = pd.DataFrame(family_rows, columns=FAMILY_OUTPUT_COLUMNS)
    line_table = pd.DataFrame(line_rows, columns=LINE_OUTPUT_COLUMNS)
    trial_table = pd.DataFrame(trial_rows, columns=TRIAL_OUTPUT_COLUMNS)
    return StellarProfileSupportResult(family_table, line_table, trial_table)


# A concise alias for callers that use "measure" terminology.
measure_stellar_profile_support = assess_stellar_profile_support


__all__ = [
    "BLUE_LINE_IDS",
    "C_KMS",
    "DEFAULT_DETECTION_THRESHOLD_2DLOGL",
    "DEFAULT_FLUX_INTEGRITY_MAX_OUTSIDE_NOMINAL_FRACTION",
    "DEFAULT_FLUX_INTEGRITY_MIN_FINITE_POSITIVE_IVAR_FRACTION",
    "DEFAULT_MIN_INFORMATIVE_LINES",
    "DEFAULT_NOMINAL_FLUX_RANGE",
    "DEFAULT_PROFILE_WIDTHS_ANGSTROM",
    "DEFAULT_SAVED_CONSISTENCY_KMS",
    "DEFAULT_SAVED_MISMATCH_THRESHOLD_2DLOGL",
    "DEFAULT_STUDENT_T_NU",
    "DEFAULT_TRIAL_RVS_KMS",
    "DIAGNOSTIC_STATUS",
    "FAMILY_LINE_IDS",
    "FAMILY_AGGREGATE_EXCLUSIONS",
    "FAMILY_AGGREGATE_EXCLUSION_REASONS",
    "FAMILY_OUTPUT_COLUMNS",
    "FULL_ADDITIONAL_LINE_IDS",
    "FULL_LINE_IDS",
    "LINE_OUTPUT_COLUMNS",
    "NA_D_AIR_ANGSTROM",
    "RED_LINE_IDS",
    "STELLAR_LINES",
    "STELLAR_PROFILE_SUPPORT_SCHEMA_VERSION",
    "STELLAR_PROFILE_SUPPORT_VERSION",
    "StellarLine",
    "StellarProfileSupportResult",
    "TRIAL_OUTPUT_COLUMNS",
    "assess_stellar_profile_support",
    "compose_rvs",
    "load_normalised_spectrum_hdf5",
    "measure_stellar_profile_support",
    "relative_rv",
    "relativistic_doppler_factor",
    "shifted_air_wavelength",
    "vacuum_to_air",
]
