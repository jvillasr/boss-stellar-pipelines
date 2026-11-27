"""Core measurement-validity and RV-variability logic for classifier v3.

The central design rule is that same-star temporal RV displacement is
astrophysical evidence, not measurement-pathology evidence.  The measurement
classifier therefore reads only local fit/spectrum evidence and independently
validated field/MJD common-mode evidence.  Temporal summaries are produced by
``add_variability_evidence`` after measurement validity has been decided.

This module is deliberately free of file-system side effects so that builders,
injection tests, and validation-set tools can reuse the same decision path.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


CLASSIFIER_VERSION = "epoch_outlier_classifier_v3"
SCHEMA_VERSION = "3.1.0"

MEASUREMENT_VALIDITY_LABELS = (
    "valid",
    "usable_with_warning",
    "indeterminate_measurement",
    "secure_spurious_epoch",
    "secure_spurious_field_mjd",
    "no_valid_full_measurement",
)

USABLE_MEASUREMENT_LABELS = frozenset({"valid", "usable_with_warning"})
HARD_EXCLUSION_LABELS = frozenset(
    {
        "secure_spurious_epoch",
        "secure_spurious_field_mjd",
        "no_valid_full_measurement",
    }
)

V2_COMPATIBILITY_LABELS = {
    "valid": "secure_clean",
    "usable_with_warning": "secure_clean",
    "indeterminate_measurement": "ambiguous",
    "secure_spurious_epoch": "secure_spurious_epoch",
    "secure_spurious_field_mjd": "secure_spurious_field_mjd",
    "no_valid_full_measurement": "insufficient_context",
}

# Optional direct-evidence inputs understood by the v3 core.  Their presence
# means the corresponding mechanism was explicitly assessed; absence is
# recorded in output contract fields rather than silently presented as an
# assessed negative result.
DIRECT_EVIDENCE_INPUT_HOOKS = (
    "full_posterior_pathology",
    "full_coverage_failure",
    "severe_coverage_failure",
    "spectral_window_failure",
    "invalid_spectral_coverage",
    "validated_spectral_pathology",
    "full_measurement_pathology",
    "full_fit_boundary_pathology",
    "full_compromising_internal_evidence",
    "full_agrees_with_clean_arm",
    "no_valid_full_measurement_evidence",
)

DIRECT_EVIDENCE_CONTRACT_VERSION = "v3_candidate_20260714"
DIRECT_RULE_CANDIDATE_STATUS = "diagnostic_not_adopted"
DIRECT_RULE_CANDIDATE_COLUMNS = (
    "candidate_no_measurement_proxy",
    "candidate_compound_full_boundary_hard",
    "candidate_family_severe_disagreement_review",
    "candidate_one_arm_guard_override_review",
    "candidate_broad_raw_disagreement_rejected",
)

REQUIRED_INPUT_COLUMNS = (
    "SDSS_ID",
    "epoch",
    "full_minato_rv",
    "full_minato_rv_err",
)

# These are the evidence columns understood by the core.  They are optional so
# that synthetic/injection fixtures can exercise one mechanism at a time.
DEFAULT_INPUT_COLUMNS = REQUIRED_INPUT_COLUMNS + (
    "MJD",
    "field_id",
    "mjd_id",
    "population_label",
    "field_mjd_spurious_key",
    "field_context_available",
    "measurement_evidence_complete",
    "full_posterior_method",
    "posterior_ambiguous",
    "posterior_not_hdi",
    "full_posterior_pathology",
    "full_flags",
    "full_fit_severe_error_flag",
    "full_minato_rv_err_large_side",
    "full_minato_rv_err_asymmetry_ratio",
    "full_coverage_flag",
    "partial_line_coverage",
    "full_coverage_failure",
    "severe_coverage_failure",
    "spectral_window_failure",
    "invalid_spectral_coverage",
    "validated_spectral_pathology",
    "full_measurement_pathology",
    "no_valid_full_measurement_evidence",
    "full_fit_boundary_rv",
    "full_fit_boundary_pathology",
    "any_stellar_fit_boundary_rv",
    "weak_snr_epoch",
    "very_low_snr_epoch",
    "snr_min_griz",
    "blue_minato_rv",
    "blue_minato_rv_err",
    "blue_minato_rv_err_asymmetry_ratio",
    "blue_coverage_flag",
    "blue_posterior_method",
    "red_minato_rv",
    "red_minato_rv_err",
    "red_minato_rv_err_asymmetry_ratio",
    "red_coverage_flag",
    "red_posterior_method",
    "blue_flags",
    "red_flags",
    "blue_minato_rv_err_large_side",
    "red_minato_rv_err_large_side",
    "blue_one_arm_pathology",
    "red_one_arm_pathology",
    "full_agrees_with_clean_arm",
    "full_agrees_with_blue_for_one_arm_guard",
    "full_agrees_with_red_for_one_arm_guard",
    "full_compromising_internal_evidence",
    "blue_full_fit_abs_delta_rv",
    "red_full_fit_abs_delta_rv",
    "blue_full_fit_x",
    "red_full_fit_x",
    "blue_red_fit_abs_delta_rv",
    "blue_red_fit_x",
    "large_raw_internal_offset",
    "significant_internal_offset",
    "severe_internal_offset",
    "internal_fit_disagreement_flag",
    "internal_error_imbalance",
    "internal_fit_max_abs_delta_rv",
    "internal_fit_max_x",
    "family_rv_error_severe",
    "full_rv_central_value_usable_for_one_arm_guard",
    # Na and temporal fields are retained only so callers can request a complete
    # input projection.  They are never read as measurement-veto evidence.
    "na_na_posterior_warning",
    "na_na_quality_flag",
    "na_na_chains_rejected",
    "na_relative_x",
    "na_valid_epochs",
    "cloud_na_protected",
    "na_bad_rv_support",
    "na_fit_pathology_support",
    "support_na",
    "support_temporal",
    "temporal_context_flag",
    "temporal_isolated_epoch",
    "consensus_ambiguous_x5",
    "max_involving_x",
    "full_rv_other_epoch_median",
    "full_rv_abs_delta_from_other_epoch_median",
)


@dataclass(frozen=True)
class V3Thresholds:
    """Transparent deterministic thresholds used by the rule-based v3 core."""

    severe_full_rv_error_kms: float = 50.0
    severe_full_error_asymmetry_ratio: float = 10.0
    fit_boundary_abs_rv_kms: float = 450.0
    secure_full_fit_boundary_abs_rv_kms: float = 499.0
    weak_snr: float = 10.0
    full_compromising_internal_abs_delta_rv_kms: float = 50.0
    full_compromising_internal_x: float = 8.0
    arm_consensus_abs_delta_rv_kms: float = 30.0
    arm_consensus_x: float = 5.0
    one_arm_guard_max_abs_delta_rv_kms: float = 50.0
    one_arm_guard_max_x: float = 5.0
    variability_significance_threshold: float = 3.0
    variability_significance_comparator: str = ">"


TRUE_STRINGS = frozenset({"true", "t", "1", "yes", "y"})
FALSE_STRINGS = frozenset({"false", "f", "0", "no", "n"})
MISSING_STRINGS = frozenset({"", "none", "null", "nan", "na", "<na>"})


def parse_boolean(value: object, *, default: bool | None = False) -> bool:
    """Parse a scalar boolean without treating the string ``"False"`` as true.

    Missing values return ``default``.  Unexpected non-missing values raise a
    ``ValueError`` so that a schema change cannot silently alter classifier
    behaviour.
    """

    if value is None or value is pd.NA:
        if default is None:
            raise ValueError("Missing boolean value has no default.")
        return bool(default)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            if default is None:
                raise ValueError("Missing boolean value has no default.")
            return bool(default)
        if value in (0.0, 1.0):
            return bool(int(value))
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in TRUE_STRINGS:
            return True
        if normalised in FALSE_STRINGS:
            return False
        if normalised in MISSING_STRINGS:
            if default is None:
                raise ValueError("Missing boolean value has no default.")
            return bool(default)
    raise ValueError(f"Cannot parse boolean value {value!r}.")


def parse_boolean_series(
    values: pd.Series,
    *,
    default: bool | None = False,
) -> pd.Series:
    """Return a strictly parsed boolean series with the original index."""

    parsed = [parse_boolean(value, default=default) for value in values.tolist()]
    return pd.Series(parsed, index=values.index, dtype=bool)


def parse_nullable_boolean_series(values: pd.Series) -> pd.Series:
    """Parse Boolean-like values while preserving unassessed missing values."""

    parsed: list[object] = []
    for value in values.tolist():
        missing = value is None or value is pd.NA
        if isinstance(value, (float, np.floating)) and np.isnan(value):
            missing = True
        if isinstance(value, str) and value.strip().lower() in MISSING_STRINGS:
            missing = True
        parsed.append(pd.NA if missing else parse_boolean(value, default=False))
    return pd.Series(pd.array(parsed, dtype="boolean"), index=values.index)


def required_input_columns() -> tuple[str, ...]:
    """Return the minimal columns required by ``classify_measurement_validity``."""

    return REQUIRED_INPUT_COLUMNS


def default_input_columns() -> tuple[str, ...]:
    """Return the complete input projection understood by the v3 core."""

    return DEFAULT_INPUT_COLUMNS


def rebuild_na_evidence(
    data: pd.DataFrame,
    *,
    relative_outlier_x: float = 7.0,
    profile_complexity_x: float = 5.0,
) -> pd.DataFrame:
    """Rebuild Na diagnostics with strict booleans and diagnostic-only policy.

    The v2 table stores ``na_na_posterior_warning`` as the strings ``"True"``
    and ``"False"``.  Generic ``astype(bool)`` makes both strings true.  This
    helper fixes that parsing defect, preserves pre-existing derived values for
    provenance, and ensures Na cannot veto a v3 stellar-RV measurement.
    """

    out = data.copy()
    for column in [
        "na_fit_problem_flag",
        "na_relative_outlier_flag",
        "na_profile_complexity_flag",
        "na_bad_rv_support",
        "na_fit_pathology_support",
        "cloud_na_protected",
        "support_na",
    ]:
        provenance_column = f"{column}_v2_input"
        if column in out and provenance_column not in out:
            out[provenance_column] = out[column]

    na_warning = (
        parse_boolean_series(out["na_na_posterior_warning"], default=False)
        if "na_na_posterior_warning" in out
        else _empty_bool(out.index)
    )
    quality = _text(out, "na_na_quality_flag").str.upper()
    chains_rejected = _numeric(out, "na_na_chains_rejected").fillna(0).gt(0)
    chain_filtered = quality.str.contains("CHAIN", regex=False, na=False)
    nonroutine_quality = ~quality.isin(["", "CLEAN", "POSTERIOR_WARNING"])
    fit_problem = na_warning | chains_rejected | chain_filtered | nonroutine_quality

    relative_x = _numeric(out, "na_relative_x")
    valid_epochs = _numeric(out, "na_valid_epochs").fillna(0)
    relative_outlier = valid_epochs.ge(2) & relative_x.ge(relative_outlier_x)
    profile_complexity = valid_epochs.ge(2) & (
        relative_x.ge(profile_complexity_x)
        | chains_rejected
        | chain_filtered
        | nonroutine_quality
        | (na_warning & relative_x.ge(3.0))
    )
    cloud = _text(out, "population_label").str.lower().isin(
        ["lmc", "smc", "cloud_ambiguous"]
    )

    out["na_posterior_warning_parsed"] = na_warning
    out["na_fit_problem_flag"] = fit_problem
    out["na_relative_outlier_flag"] = relative_outlier
    out["na_profile_complexity_flag"] = profile_complexity
    out["na_bad_rv_support"] = ~cloud & relative_outlier & ~fit_problem
    out["na_fit_pathology_support"] = ~cloud & relative_outlier & fit_problem
    out["cloud_na_protected"] = cloud & profile_complexity
    # Kept for v2-column compatibility, but deliberately disabled as a v3 veto.
    out["support_na"] = False
    out["na_evidence_policy"] = "diagnostic_only_not_a_measurement_veto"
    out["na_evidence_used_as_measurement_veto"] = False
    return out


def _empty_bool(index: pd.Index, value: bool = False) -> pd.Series:
    return pd.Series(value, index=index, dtype=bool)


def _flag(data: pd.DataFrame, column: str, *, default: bool = False) -> pd.Series:
    if column not in data:
        return _empty_bool(data.index, default)
    return parse_boolean_series(data[column], default=default)


def _numeric(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data:
        return pd.Series(np.nan, index=data.index, dtype=float)
    return pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _text(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data:
        return pd.Series("", index=data.index, dtype="object")
    return data[column].fillna("").astype(str)


def _family_fit_technically_clean(
    data: pd.DataFrame,
    family: str,
    config: V3Thresholds,
) -> pd.Series:
    """Return the strict same-epoch quality gate used by the one-arm guard.

    This is deliberately narrower than general v3 usability.  A family can be
    usable with a warning elsewhere, but it can resolve a strong blue/red
    disagreement only when its RV and uncertainty are finite, it is away from
    the fitted RV boundary, and its fit metadata contain no coverage,
    posterior, or uncertainty warning.
    """

    rv = _numeric(data, f"{family}_minato_rv")
    err = _numeric(data, f"{family}_minato_rv_err")
    large_side = _numeric(data, f"{family}_minato_rv_err_large_side")
    asymmetry = _numeric(data, f"{family}_minato_rv_err_asymmetry_ratio")
    flags = _text(data, f"{family}_flags").str.strip()
    coverage = _text(data, f"{family}_coverage_flag").str.strip()
    posterior = _text(data, f"{family}_posterior_method").str.strip()

    return (
        rv.notna()
        & rv.abs().lt(config.fit_boundary_abs_rv_kms)
        & err.notna()
        & err.gt(0.0)
        & err.lt(config.severe_full_rv_error_kms)
        & large_side.notna()
        & large_side.gt(0.0)
        & large_side.lt(config.severe_full_rv_error_kms)
        & asymmetry.notna()
        & asymmetry.le(config.severe_full_error_asymmetry_ratio)
        & flags.eq("")
        & coverage.eq("")
        & posterior.eq("HDI")
    ).fillna(False)


def _nullable_flag(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data:
        return pd.Series(
            pd.array([pd.NA] * len(data), dtype="boolean"), index=data.index
        )
    return parse_nullable_boolean_series(data[column])


def _nullable_numeric(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data:
        return pd.Series(np.nan, index=data.index, dtype=float)
    return pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _nullable_candidate(condition: pd.Series, assessed: pd.Series) -> pd.Series:
    assessed_bool = assessed.fillna(False).astype(bool)
    result = pd.Series(
        pd.array([pd.NA] * len(condition), dtype="boolean"), index=condition.index
    )
    result.loc[assessed_bool] = condition.loc[assessed_bool].fillna(False).astype(bool)
    return result


def materialise_direct_evidence_input_contract(data: pd.DataFrame) -> pd.DataFrame:
    """Preserve unassessed direct hooks as nullable rather than false.

    Classification continues to require positive evidence for a veto.  These
    columns make the input-assessment state explicit without changing legacy
    rows merely because a new hook was unavailable when they were built.
    """

    out = data.copy()
    missing_components = pd.Series("", index=out.index, dtype="object")
    assessed_columns: list[pd.Series] = []
    for hook in DIRECT_EVIDENCE_INPUT_HOOKS:
        values = _nullable_flag(out, hook)
        out[hook] = values
        assessed = values.notna().astype(bool)
        out[f"{hook}_assessed"] = assessed
        assessed_columns.append(assessed)
        missing = ~assessed
        if missing.any():
            existing = missing_components.loc[missing]
            missing_components.loc[missing] = np.where(
                existing.eq(""), hook, existing + ";" + hook
            )

    assessed_count = pd.concat(assessed_columns, axis=1).sum(axis=1)
    n_hooks = len(DIRECT_EVIDENCE_INPUT_HOOKS)
    status = pd.Series("some_recognised_hooks_absent", index=out.index, dtype="object")
    status.loc[assessed_count.eq(0)] = "recognised_hooks_absent"
    status.loc[assessed_count.eq(n_hooks)] = "all_recognised_hooks_present"
    out["direct_evidence_input_contract_version"] = DIRECT_EVIDENCE_CONTRACT_VERSION
    out["direct_evidence_input_contract_status"] = status
    out["direct_evidence_input_contract_complete"] = assessed_count.eq(n_hooks)
    out["direct_evidence_input_hooks_missing"] = missing_components
    return out


def add_direct_rule_candidate_evidence(data: pd.DataFrame) -> pd.DataFrame:
    """Add transparent P0/C2 and unsafe-shortcut diagnostics without relabelling."""

    # Always rebuild the contract.  Trusting a pre-existing status column alone
    # would allow stale frames to bypass newly added hooks or assessment fields.
    out = materialise_direct_evidence_input_contract(data)

    blue_pathology = _nullable_flag(out, "blue_one_arm_pathology")
    red_pathology = _nullable_flag(out, "red_one_arm_pathology")
    significant_internal = _nullable_flag(out, "significant_internal_offset")
    severe_internal = _nullable_flag(out, "severe_internal_offset")
    internal_disagreement = _nullable_flag(out, "internal_fit_disagreement_flag")
    large_raw = _nullable_flag(out, "large_raw_internal_offset")
    full_boundary = _nullable_flag(out, "full_fit_boundary_rv")
    partial_coverage = _nullable_flag(out, "partial_line_coverage")
    family_severe = _nullable_flag(out, "family_rv_error_severe")
    very_low_snr = _nullable_flag(out, "very_low_snr_epoch")
    full_central_guard = _nullable_flag(
        out, "full_rv_central_value_usable_for_one_arm_guard"
    )
    full_agrees_blue = _nullable_flag(
        out, "full_agrees_with_blue_for_one_arm_guard"
    )
    full_agrees_red = _nullable_flag(out, "full_agrees_with_red_for_one_arm_guard")
    snr = _nullable_numeric(out, "snr_min_griz")
    max_internal_abs = _nullable_numeric(out, "internal_fit_max_abs_delta_rv")
    max_internal_x = _nullable_numeric(out, "internal_fit_max_x")

    strong_assessed = (
        significant_internal.notna()
        & severe_internal.notna()
        & internal_disagreement.notna()
    )
    strong_internal = (
        significant_internal.fillna(False)
        | severe_internal.fillna(False)
        | internal_disagreement.fillna(False)
    )
    one_arm_assessed = blue_pathology.notna() & red_pathology.notna()
    exactly_one_arm = blue_pathology.fillna(False) ^ red_pathology.fillna(False)
    both_arms = blue_pathology.fillna(False) & red_pathology.fillna(False)
    raw_ge_100 = max_internal_abs.ge(100.0).fillna(False)

    out["direct_strong_internal"] = _nullable_candidate(
        strong_internal, strong_assessed
    )
    out["direct_large_raw_ge_100"] = _nullable_candidate(
        raw_ge_100, max_internal_abs.notna()
    )
    out["direct_exactly_one_arm_pathology"] = _nullable_candidate(
        exactly_one_arm, one_arm_assessed
    )
    out["direct_both_arm_pathology"] = _nullable_candidate(
        both_arms, one_arm_assessed
    )

    p0_assessed = (
        snr.notna()
        & very_low_snr.notna()
        & family_severe.notna()
        & full_central_guard.notna()
    )
    p0 = (
        snr.le(0).fillna(False)
        & very_low_snr.fillna(False)
        & family_severe.fillna(False)
        & ~full_central_guard.fillna(False)
    )
    out["candidate_no_measurement_proxy_assessed"] = p0_assessed
    out["candidate_no_measurement_proxy"] = _nullable_candidate(p0, p0_assessed)

    c2_assessed = (
        large_raw.notna()
        & full_boundary.notna()
        & partial_coverage.notna()
        & family_severe.notna()
        & very_low_snr.notna()
    )
    c2 = (
        large_raw.fillna(False)
        & full_boundary.fillna(False)
        & (
            partial_coverage.fillna(False)
            | family_severe.fillna(False)
            | very_low_snr.fillna(False)
        )
    )
    out["candidate_compound_full_boundary_hard_assessed"] = c2_assessed
    out["candidate_compound_full_boundary_hard"] = _nullable_candidate(
        c2, c2_assessed
    )

    family_review_assessed = (
        large_raw.notna() & family_severe.notna() & internal_disagreement.notna()
    )
    family_review = (
        large_raw.fillna(False)
        & family_severe.fillna(False)
        & internal_disagreement.fillna(False)
    )
    out["candidate_family_severe_disagreement_review_assessed"] = (
        family_review_assessed
    )
    out["candidate_family_severe_disagreement_review"] = _nullable_candidate(
        family_review, family_review_assessed
    )

    one_arm_review_assessed = (
        one_arm_assessed
        & severe_internal.notna()
        & max_internal_x.notna()
        & full_agrees_blue.notna()
        & full_agrees_red.notna()
    )
    inferred_clean_arm_agreement = (
        blue_pathology.fillna(False)
        & ~red_pathology.fillna(False)
        & full_agrees_red.fillna(False)
    ) | (
        red_pathology.fillna(False)
        & ~blue_pathology.fillna(False)
        & full_agrees_blue.fillna(False)
    )
    one_arm_review = (
        exactly_one_arm
        & severe_internal.fillna(False)
        & max_internal_x.ge(8.0).fillna(False)
        & inferred_clean_arm_agreement
    )
    out["candidate_one_arm_guard_override_review_assessed"] = one_arm_review_assessed
    out["candidate_one_arm_guard_override_review"] = _nullable_candidate(
        one_arm_review, one_arm_review_assessed
    )

    broad_assessed = large_raw.notna() & max_internal_abs.notna() & max_internal_x.notna()
    broad = (
        large_raw.fillna(False)
        & raw_ge_100
        & max_internal_x.ge(3.0).fillna(False)
    )
    out["candidate_broad_raw_disagreement_rejected_assessed"] = broad_assessed
    out["candidate_broad_raw_disagreement_rejected"] = _nullable_candidate(
        broad, broad_assessed
    )

    out["direct_rule_candidate_status"] = DIRECT_RULE_CANDIDATE_STATUS
    out["candidate_rules_use_temporal_evidence"] = False
    out["candidate_rules_use_na_evidence"] = False
    return out


def _contains_any(values: pd.Series, tokens: Iterable[str]) -> pd.Series:
    upper = values.str.upper()
    result = _empty_bool(values.index)
    for token in tokens:
        result |= upper.str.contains(token.upper(), regex=False, na=False)
    return result


def _append_reason(target: pd.Series, mask: pd.Series, reason: str) -> None:
    mask = mask.fillna(False).astype(bool)
    if not mask.any():
        return
    existing = target.loc[mask]
    target.loc[mask] = np.where(existing.eq(""), reason, existing + ";" + reason)


def _combine_reason_columns(columns: Iterable[pd.Series], index: pd.Index) -> pd.Series:
    combined = pd.Series("", index=index, dtype="object")
    for column in columns:
        nonempty = column.ne("")
        combined.loc[nonempty] = np.where(
            combined.loc[nonempty].eq(""),
            column.loc[nonempty],
            combined.loc[nonempty] + ";" + column.loc[nonempty],
        )
    return combined


def _propagate_field_mjd_keys(data: pd.DataFrame, raw_flag: pd.Series) -> pd.Series:
    """Promote any supported field/MJD row to a whole-key hard flag."""

    result = raw_flag.copy()
    if not {"field_id", "mjd_id"}.issubset(data.columns):
        return result
    valid_key = data["field_id"].notna() & data["mjd_id"].notna()
    if valid_key.any():
        keyed = data.loc[valid_key, ["field_id", "mjd_id"]].copy()
        keyed["_flag"] = raw_flag.loc[valid_key].to_numpy(dtype=bool)
        propagated = keyed.groupby(["field_id", "mjd_id"], dropna=False)["_flag"].transform("any")
        result.loc[valid_key] = propagated.to_numpy(dtype=bool)
    return result


def fit_failure_masks(data: pd.DataFrame, family: str, config: V3Thresholds) -> dict[str, pd.Series]:
    """Evaluate the inherited hard measurement checks for a single stellar fit."""
    flags = _text(data, f"{family}_flags")
    return {
        "rv_uncertainty": (
            _numeric(data, f"{family}_minato_rv_err").ge(config.severe_full_rv_error_kms)
            | _numeric(data, f"{family}_minato_rv_err_large_side").ge(config.severe_full_rv_error_kms)
            | _numeric(data, f"{family}_minato_rv_err_asymmetry_ratio").gt(config.severe_full_error_asymmetry_ratio)
            | _contains_any(flags, ("RV_ERR_LARGE_SIDE_SEVERE", "RV_ERR_ASYM_PATHOLOGICAL"))
        ).fillna(False),
        "posterior": _flag(data, f"{family}_posterior_pathology") | _contains_any(
            _text(data, f"{family}_posterior_method"), ("AMBIGUOUS", "FAILED", "INVALID", "UNRESOLVED")
        ),
        "coverage": _flag(data, f"{family}_coverage_failure") | _contains_any(
            _text(data, f"{family}_coverage_flag"), ("NO_USABLE", "NO_LINE_COVERAGE", "INVALID", "FAILED", "SEVERE")
        ),
        "rv_boundary": (
            _flag(data, f"{family}_fit_boundary_pathology")
            | _numeric(data, f"{family}_minato_rv").abs().ge(config.secure_full_fit_boundary_abs_rv_kms).fillna(False)
            | _contains_any(flags, ("RV_BOUNDARY_PATHOLOGY", "RV_AT_HARD_BOUND"))
        ),
    }


def classify_measurement_validity(
    data: pd.DataFrame,
    *,
    thresholds: V3Thresholds | Mapping[str, object] | None = None,
    write_legacy_aliases: bool = True,
) -> pd.DataFrame:
    """Classify epoch-level measurement validity using non-temporal evidence.

    Same-star temporal columns, including all ``support_temporal`` and
    other-epoch-baseline fields, are intentionally ignored.  Na diagnostics are
    also diagnostic-only unless a separate, independently validated stellar-RV
    spectral pathology is supplied through ``validated_spectral_pathology``.

    Decision precedence is whole field/MJD failure, no valid full measurement,
    secure local pathology, indeterminate evidence, warning, then valid.
    """

    missing = sorted(set(REQUIRED_INPUT_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required v3 classifier columns: {missing}")
    if thresholds is None:
        config = V3Thresholds()
    elif isinstance(thresholds, V3Thresholds):
        config = thresholds
    else:
        config = V3Thresholds(**dict(thresholds))
    if config.variability_significance_comparator != ">":
        raise ValueError("v3 candidate-variable comparator must be the strict '>' operator.")

    out = materialise_direct_evidence_input_contract(data)
    out = rebuild_na_evidence(out)
    out = add_direct_rule_candidate_evidence(out)
    if write_legacy_aliases:
        if "measurement_qc_label" in out and "measurement_qc_label_v2_input" not in out:
            out["measurement_qc_label_v2_input"] = out["measurement_qc_label"]
        if "use_for_rv_variability" in out and "use_for_rv_variability_v2_input" not in out:
            out["use_for_rv_variability_v2_input"] = out["use_for_rv_variability"]

    full_rv = _numeric(out, "full_minato_rv")
    full_err = _numeric(out, "full_minato_rv_err")
    full_flags = _text(out, "full_flags")
    posterior_method = _text(out, "full_posterior_method")
    coverage_flag = _text(out, "full_coverage_flag")

    raw_field_flag = _flag(out, "field_mjd_spurious_key")
    field_mjd_failure = _propagate_field_mjd_keys(out, raw_field_flag)

    missing_full_rv = full_rv.isna()
    invalid_full_error = full_err.isna() | full_err.le(0)
    explicit_no_valid_full = _flag(out, "no_valid_full_measurement_evidence")
    no_valid_full = missing_full_rv | invalid_full_error | explicit_no_valid_full

    failures = fit_failure_masks(out, "full", config)
    severe_error = _flag(out, "full_fit_severe_error_flag") | failures["rv_uncertainty"]
    severe_posterior = _flag(out, "posterior_ambiguous") | failures["posterior"]
    severe_coverage = (
        failures["coverage"]
        | _flag(out, "severe_coverage_failure")
        | _flag(out, "spectral_window_failure")
        | _flag(out, "invalid_spectral_coverage")
    )
    validated_spectral_pathology = (
        _flag(out, "validated_spectral_pathology")
        | _flag(out, "full_measurement_pathology")
    )
    secure_full_boundary_pathology = failures["rv_boundary"]

    blue_full_abs = _numeric(out, "blue_full_fit_abs_delta_rv")
    red_full_abs = _numeric(out, "red_full_fit_abs_delta_rv")
    blue_full_x = _numeric(out, "blue_full_fit_x")
    red_full_x = _numeric(out, "red_full_fit_x")
    blue_red_abs = _numeric(out, "blue_red_fit_abs_delta_rv")
    blue_red_x = _numeric(out, "blue_red_fit_x")
    arms_form_consensus = (
        blue_red_abs.le(config.arm_consensus_abs_delta_rv_kms)
        & blue_red_x.le(config.arm_consensus_x)
    ).fillna(False)
    derived_full_compromise = (
        blue_full_abs.ge(config.full_compromising_internal_abs_delta_rv_kms)
        & red_full_abs.ge(config.full_compromising_internal_abs_delta_rv_kms)
        & blue_full_x.ge(config.full_compromising_internal_x)
        & red_full_x.ge(config.full_compromising_internal_x)
        & arms_form_consensus
    ).fillna(False)
    full_compromising_internal = (
        _flag(out, "full_compromising_internal_evidence") | derived_full_compromise
    )

    blue_pathology = _flag(out, "blue_one_arm_pathology") | (
        _numeric(out, "blue_minato_rv").abs().ge(config.fit_boundary_abs_rv_kms).fillna(False)
        | _numeric(out, "blue_minato_rv_err_large_side")
        .ge(config.severe_full_rv_error_kms)
        .fillna(False)
        | _contains_any(
            _text(out, "blue_flags"),
            ("RV_ERR_LARGE_SIDE_SEVERE", "RV_ERR_ASYM_PATHOLOGICAL"),
        )
    )
    red_pathology = _flag(out, "red_one_arm_pathology") | (
        _numeric(out, "red_minato_rv").abs().ge(config.fit_boundary_abs_rv_kms).fillna(False)
        | _numeric(out, "red_minato_rv_err_large_side")
        .ge(config.severe_full_rv_error_kms)
        .fillna(False)
        | _contains_any(
            _text(out, "red_flags"),
            ("RV_ERR_LARGE_SIDE_SEVERE", "RV_ERR_ASYM_PATHOLOGICAL"),
        )
    )
    one_arm_pathology = blue_pathology ^ red_pathology
    strong_internal = (
        _flag(out, "significant_internal_offset")
        | _flag(out, "severe_internal_offset")
        | _flag(out, "internal_fit_disagreement_flag")
    )

    # A strong blue/red disagreement is resolved by the one-arm guard only
    # when the bad arm has a documented technical pathology, the retained arm
    # and full fit are themselves technically clean, and their RVs meet both
    # the raw and normalised agreement limits.  Saved v2 agreement flags used
    # an OR rule and are retained as provenance only; they cannot override this
    # stricter same-epoch decision.
    blue_technically_clean = _family_fit_technically_clean(out, "blue", config)
    red_technically_clean = _family_fit_technically_clean(out, "red", config)
    full_technically_clean = _family_fit_technically_clean(out, "full", config)
    full_agrees_blue_strict = (
        blue_full_abs.lt(config.one_arm_guard_max_abs_delta_rv_kms)
        & blue_full_x.lt(config.one_arm_guard_max_x)
    ).fillna(False)
    full_agrees_red_strict = (
        red_full_abs.lt(config.one_arm_guard_max_abs_delta_rv_kms)
        & red_full_x.lt(config.one_arm_guard_max_x)
    ).fillna(False)
    strict_one_arm_guard_candidate = (
        strong_internal & one_arm_pathology & ~full_compromising_internal
    )
    strict_one_arm_guard_resolved = strict_one_arm_guard_candidate & (
        full_technically_clean
        & (
            (
                blue_pathology
                & ~red_pathology
                & red_technically_clean
                & full_agrees_red_strict
            )
            | (
                red_pathology
                & ~blue_pathology
                & blue_technically_clean
                & full_agrees_blue_strict
            )
        )
    )
    clean_arm_full_agreement = strict_one_arm_guard_resolved
    unresolved_strong_internal = (
        strong_internal & ~full_compromising_internal & ~clean_arm_full_agreement
    )
    internal_warning = (
        _flag(out, "large_raw_internal_offset")
        | _flag(out, "internal_error_imbalance")
        | (strong_internal & clean_arm_full_agreement)
    ) & ~full_compromising_internal & ~unresolved_strong_internal

    full_boundary = (
        _flag(out, "full_fit_boundary_rv")
        | full_rv.abs().ge(config.fit_boundary_abs_rv_kms).fillna(False)
    ) & ~secure_full_boundary_pathology
    any_boundary = (
        _flag(out, "any_stellar_fit_boundary_rv") | full_boundary
    ) & ~secure_full_boundary_pathology
    partial_coverage = (
        _flag(out, "partial_line_coverage")
        | _contains_any(coverage_flag, ("PARTIAL_LINE_COVERAGE",))
        | _contains_any(full_flags, ("PARTIAL_LINE_COVERAGE",))
    )
    posterior_warning = (
        _flag(out, "posterior_not_hdi")
        | (posterior_method.ne("") & ~posterior_method.eq("HDI") & ~severe_posterior)
    )
    error_warning = _contains_any(
        full_flags,
        ("RV_ERR_LARGE_SIDE_WARN", "RV_ERR_ASYM_NONGAUSSIAN", "RV_ERR_ASYM_UNRELIABLE"),
    ) & ~severe_error
    weak_snr = (
        _flag(out, "weak_snr_epoch")
        | _flag(out, "very_low_snr_epoch")
        | _numeric(out, "snr_min_griz").lt(config.weak_snr).fillna(False)
    )
    missing_field_context = (
        ~_flag(out, "field_context_available", default=True)
        if "field_context_available" in out
        else _empty_bool(out.index)
    )

    evidence_complete = (
        _flag(out, "measurement_evidence_complete", default=False)
        if "measurement_evidence_complete" in out
        else pd.Series(False, index=out.index, dtype=bool)
    )
    indeterminate = ~evidence_complete | unresolved_strong_internal

    local_hard = (
        severe_error
        | severe_posterior
        | severe_coverage
        | validated_spectral_pathology
        | secure_full_boundary_pathology
        | full_compromising_internal
    )
    any_warning = (
        full_boundary
        | any_boundary
        | partial_coverage
        | posterior_warning
        | error_warning
        | weak_snr
        | one_arm_pathology
        | internal_warning
        | missing_field_context
    )

    field_reasons = pd.Series("", index=out.index, dtype="object")
    no_measurement_reasons = pd.Series("", index=out.index, dtype="object")
    hard_reasons = pd.Series("", index=out.index, dtype="object")
    indeterminate_reasons = pd.Series("", index=out.index, dtype="object")
    warning_reasons = pd.Series("", index=out.index, dtype="object")
    one_arm_guard_failure_reasons = pd.Series("", index=out.index, dtype="object")

    _append_reason(
        one_arm_guard_failure_reasons,
        strict_one_arm_guard_candidate & ~full_technically_clean,
        "full_fit_not_technically_clean",
    )
    _append_reason(
        one_arm_guard_failure_reasons,
        strict_one_arm_guard_candidate & blue_pathology & ~red_technically_clean,
        "red_counterpart_not_technically_clean",
    )
    _append_reason(
        one_arm_guard_failure_reasons,
        strict_one_arm_guard_candidate & red_pathology & ~blue_technically_clean,
        "blue_counterpart_not_technically_clean",
    )
    _append_reason(
        one_arm_guard_failure_reasons,
        strict_one_arm_guard_candidate
        & full_technically_clean
        & (
            (blue_pathology & red_technically_clean & ~full_agrees_red_strict)
            | (red_pathology & blue_technically_clean & ~full_agrees_blue_strict)
        ),
        "full_and_clean_arm_do_not_meet_both_agreement_limits",
    )

    _append_reason(field_reasons, field_mjd_failure, "validated_field_mjd_common_mode_failure")
    _append_reason(no_measurement_reasons, missing_full_rv, "missing_or_invalid_full_rv")
    _append_reason(no_measurement_reasons, invalid_full_error, "missing_or_invalid_full_rv_error")
    _append_reason(
        no_measurement_reasons,
        explicit_no_valid_full,
        "independently_validated_no_valid_full_measurement",
    )
    _append_reason(hard_reasons, severe_error, "severe_full_rv_uncertainty_pathology")
    _append_reason(hard_reasons, severe_posterior, "severe_full_posterior_pathology")
    _append_reason(hard_reasons, severe_coverage, "severe_full_spectral_coverage_failure")
    _append_reason(
        hard_reasons,
        validated_spectral_pathology,
        "independently_validated_full_spectral_pathology",
    )
    _append_reason(
        hard_reasons,
        secure_full_boundary_pathology,
        "secure_full_fit_boundary_pathology",
    )
    _append_reason(
        hard_reasons,
        full_compromising_internal,
        "full_compromising_internal_family_disagreement",
    )
    _append_reason(
        indeterminate_reasons,
        ~evidence_complete,
        "measurement_evidence_incomplete",
    )
    _append_reason(
        indeterminate_reasons,
        unresolved_strong_internal,
        "unresolved_strong_internal_family_disagreement",
    )
    _append_reason(warning_reasons, full_boundary, "full_fit_at_rv_boundary")
    _append_reason(
        warning_reasons,
        any_boundary & ~full_boundary,
        "one_or_more_arm_fits_at_rv_boundary",
    )
    _append_reason(warning_reasons, partial_coverage, "partial_spectral_coverage")
    _append_reason(warning_reasons, posterior_warning, "nonstandard_full_posterior")
    _append_reason(warning_reasons, error_warning, "full_rv_uncertainty_warning")
    _append_reason(warning_reasons, weak_snr, "weak_snr")
    _append_reason(
        warning_reasons,
        one_arm_pathology & ~unresolved_strong_internal,
        "one_arm_only_pathology",
    )
    _append_reason(
        warning_reasons,
        internal_warning,
        "internal_family_disagreement_without_full_compromise",
    )
    _append_reason(warning_reasons, missing_field_context, "field_context_unavailable")

    label = pd.Series("valid", index=out.index, dtype="object")
    label.loc[any_warning] = "usable_with_warning"
    label.loc[indeterminate] = "indeterminate_measurement"
    label.loc[local_hard] = "secure_spurious_epoch"
    label.loc[no_valid_full] = "no_valid_full_measurement"
    # Whole-key support has highest precedence, including over no measurement.
    label.loc[field_mjd_failure] = "secure_spurious_field_mjd"

    tier = label.map(
        {
            "valid": "tier_4_valid",
            "usable_with_warning": "tier_3_usable_warning",
            "indeterminate_measurement": "tier_2_indeterminate",
            "secure_spurious_epoch": "tier_1_secure_spurious",
            "secure_spurious_field_mjd": "tier_1_secure_spurious",
            "no_valid_full_measurement": "tier_0_no_measurement",
        }
    )
    all_reasons = _combine_reason_columns(
        [field_reasons, no_measurement_reasons, hard_reasons, indeterminate_reasons, warning_reasons],
        out.index,
    )
    primary_reason = pd.Series("valid_measurement", index=out.index, dtype="object")
    for reasons in [warning_reasons, indeterminate_reasons, hard_reasons, no_measurement_reasons, field_reasons]:
        first = reasons.str.split(";").str[0]
        primary_reason.loc[reasons.ne("")] = first.loc[reasons.ne("")]

    out["classifier_version"] = CLASSIFIER_VERSION
    out["schema_version"] = SCHEMA_VERSION
    out["classifier_thresholds_json"] = json.dumps(asdict(config), sort_keys=True)
    out["measurement_validity_label"] = label
    out["measurement_qc_label_v3"] = label
    out["measurement_evidence_tier"] = tier
    out["measurement_validity_tier"] = tier
    out["measurement_validity_primary_reason"] = primary_reason
    out["measurement_validity_reasons"] = all_reasons
    out["measurement_hard_failure_reasons"] = _combine_reason_columns(
        [field_reasons, no_measurement_reasons, hard_reasons], out.index
    )
    out["measurement_warning_reasons"] = warning_reasons
    out["measurement_indeterminate_reasons"] = indeterminate_reasons
    out["evidence_field_mjd_common_mode"] = field_mjd_failure
    out["evidence_no_valid_full_measurement"] = no_valid_full
    out["evidence_explicit_no_valid_full_measurement"] = explicit_no_valid_full
    out["evidence_direct_severe_full_pathology"] = (
        severe_error
        | severe_posterior
        | severe_coverage
        | validated_spectral_pathology
        | secure_full_boundary_pathology
    )
    out["evidence_full_compromising_internal"] = full_compromising_internal
    out["evidence_unresolved_strong_internal"] = unresolved_strong_internal
    out["evidence_blue_fit_technically_clean_for_one_arm_guard"] = (
        blue_technically_clean
    )
    out["evidence_red_fit_technically_clean_for_one_arm_guard"] = (
        red_technically_clean
    )
    out["evidence_full_fit_technically_clean_for_one_arm_guard"] = (
        full_technically_clean
    )
    out["evidence_full_agrees_with_blue_strict_one_arm_guard"] = (
        full_agrees_blue_strict
    )
    out["evidence_full_agrees_with_red_strict_one_arm_guard"] = (
        full_agrees_red_strict
    )
    out["evidence_strict_one_arm_guard_candidate"] = strict_one_arm_guard_candidate
    out["evidence_strict_one_arm_guard_resolved"] = strict_one_arm_guard_resolved
    out["one_arm_guard_failure_reasons"] = one_arm_guard_failure_reasons
    out["evidence_measurement_incomplete"] = ~evidence_complete
    out["evidence_measurement_warning"] = any_warning
    out["temporal_evidence_used_for_measurement_validity"] = False
    out["na_evidence_used_as_measurement_veto"] = False

    measurement_usable = label.isin(USABLE_MEASUREMENT_LABELS)
    hard_exclusion = label.isin(HARD_EXCLUSION_LABELS)
    out["measurement_use_state"] = label.map(
        {
            "valid": "usable",
            "usable_with_warning": "usable_with_warning",
            "indeterminate_measurement": "review",
            "secure_spurious_epoch": "exclude",
            "secure_spurious_field_mjd": "exclude",
            "no_valid_full_measurement": "exclude",
        }
    )
    out["measurement_usable"] = measurement_usable
    out["hard_exclusion"] = hard_exclusion
    out["hard_exclusion_scope"] = label.map(
        {
            "valid": "none",
            "usable_with_warning": "none",
            "indeterminate_measurement": "none",
            "secure_spurious_epoch": "epoch",
            "secure_spurious_field_mjd": "field_mjd",
            "no_valid_full_measurement": "no_measurement",
        }
    )
    out["p_measurement_valid"] = pd.Series(
        pd.array([pd.NA] * len(out), dtype="Float64"), index=out.index
    )
    out["p_measurement_valid_status"] = "not_calibrated"
    out["use_for_rv_variability"] = measurement_usable
    out["discard_epoch"] = hard_exclusion
    out["discard_field_mjd"] = label.eq("secure_spurious_field_mjd")
    out["needs_manual_review"] = label.isin(
        {"usable_with_warning", "indeterminate_measurement"}
    )
    out["measurement_qc_label_v2_compat"] = label.map(V2_COMPATIBILITY_LABELS)
    if write_legacy_aliases:
        out["measurement_qc_label"] = out["measurement_qc_label_v2_compat"]
    return out


def add_variability_evidence(
    data: pd.DataFrame,
    *,
    rv_col: str = "full_minato_rv",
    error_col: str = "full_minato_rv_err",
    usable_col: str = "use_for_rv_variability",
    star_id_col: str = "SDSS_ID",
    epoch_col: str = "epoch",
    mjd_col: str = "MJD",
    significance_threshold: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Add separate astrophysical RV-variability evidence.

    Two star-level significance definitions are retained:

    ``drv_max_pair_significance``
        Significance of the pair producing the largest absolute dRV.
    ``max_pairwise_rv_significance``
        Largest significance over all pairs, which can be a different pair.

    Both are invariant to adding a common RV offset to every epoch.  Neither is
    consumed by ``classify_measurement_validity``.
    """

    required = {star_id_col, epoch_col, rv_col, error_col, usable_col}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing variability-evidence columns: {missing}")

    epochs = data.copy()
    usable = parse_boolean_series(epochs[usable_col], default=False)
    rv = pd.to_numeric(epochs[rv_col], errors="coerce")
    error = pd.to_numeric(epochs[error_col], errors="coerce")
    finite = usable & np.isfinite(rv) & np.isfinite(error) & error.gt(0)

    epochs["n_usable_epochs_for_variability"] = 0
    epochs["max_epoch_abs_delta_rv"] = np.nan
    epochs["max_epoch_pairwise_rv_significance"] = np.nan
    epochs["variability_evidence_label"] = "not_usable_for_variability"
    epochs["candidate_variable"] = False
    epochs["variability_significance_threshold"] = float(significance_threshold)
    epochs["variability_significance_comparator"] = ">"

    pair_records: list[dict[str, object]] = []
    star_records: list[dict[str, object]] = []

    for star_id, all_group in epochs.groupby(star_id_col, sort=False, dropna=False):
        group = all_group.loc[finite.loc[all_group.index]].copy()
        n_usable = len(group)
        epochs.loc[all_group.index, "n_usable_epochs_for_variability"] = n_usable
        if n_usable < 2:
            epochs.loc[group.index, "variability_evidence_label"] = "insufficient_usable_epochs"
            star_records.append(
                {
                    star_id_col: star_id,
                    "n_usable_epochs_for_variability": n_usable,
                    "drv_max": np.nan,
                    "drv_max_pair_significance": np.nan,
                    "max_pairwise_rv_significance": np.nan,
                    "drv_max_epoch_i": pd.NA,
                    "drv_max_epoch_j": pd.NA,
                    "max_significance_epoch_i": pd.NA,
                    "max_significance_epoch_j": pd.NA,
                    "variability_evidence_label": "insufficient_usable_epochs",
                    "candidate_variable": False,
                    "variability_significance_threshold": float(significance_threshold),
                    "variability_significance_comparator": ">",
                }
            )
            continue

        group_rv = pd.to_numeric(group[rv_col], errors="coerce").to_numpy(dtype=float)
        group_error = pd.to_numeric(group[error_col], errors="coerce").to_numpy(dtype=float)
        group_epochs = group[epoch_col].astype(str).to_numpy()
        group_indices = group.index.to_numpy()
        group_mjd = (
            pd.to_numeric(group[mjd_col], errors="coerce").to_numpy(dtype=float)
            if mjd_col in group
            else np.full(n_usable, np.nan)
        )
        idx_i, idx_j = np.triu_indices(n_usable, k=1)
        delta = group_rv[idx_i] - group_rv[idx_j]
        abs_delta = np.abs(delta)
        pair_sigma = np.hypot(group_error[idx_i], group_error[idx_j])
        pair_significance = np.divide(
            abs_delta,
            pair_sigma,
            out=np.full_like(abs_delta, np.nan),
            where=pair_sigma > 0,
        )

        for position in range(len(idx_i)):
            pair_records.append(
                {
                    star_id_col: star_id,
                    "epoch_i": group_epochs[idx_i[position]],
                    "epoch_j": group_epochs[idx_j[position]],
                    "mjd_i": group_mjd[idx_i[position]],
                    "mjd_j": group_mjd[idx_j[position]],
                    "rv_i": group_rv[idx_i[position]],
                    "rv_j": group_rv[idx_j[position]],
                    "rv_err_i": group_error[idx_i[position]],
                    "rv_err_j": group_error[idx_j[position]],
                    "delta_rv": delta[position],
                    "abs_delta_rv": abs_delta[position],
                    "pair_sigma_quadrature": pair_sigma[position],
                    "pairwise_rv_significance": pair_significance[position],
                    "variability_significance_threshold": float(significance_threshold),
                    "variability_significance_comparator": ">",
                }
            )

        max_delta_position = int(np.nanargmax(abs_delta))
        max_significance_position = int(np.nanargmax(pair_significance))
        max_delta = float(abs_delta[max_delta_position])
        max_delta_significance = float(pair_significance[max_delta_position])
        max_significance = float(pair_significance[max_significance_position])
        candidate_variable = bool(max_significance > significance_threshold)
        star_label = "candidate_variable" if candidate_variable else "no_significant_variability"
        star_records.append(
            {
                star_id_col: star_id,
                "n_usable_epochs_for_variability": n_usable,
                "drv_max": max_delta,
                "drv_max_pair_significance": max_delta_significance,
                "max_pairwise_rv_significance": max_significance,
                "drv_max_epoch_i": group_epochs[idx_i[max_delta_position]],
                "drv_max_epoch_j": group_epochs[idx_j[max_delta_position]],
                "max_significance_epoch_i": group_epochs[idx_i[max_significance_position]],
                "max_significance_epoch_j": group_epochs[idx_j[max_significance_position]],
                "variability_evidence_label": star_label,
                "candidate_variable": candidate_variable,
                "variability_significance_threshold": float(significance_threshold),
                "variability_significance_comparator": ">",
            }
        )

        epoch_max_delta = {index: 0.0 for index in group_indices}
        epoch_max_significance = {index: 0.0 for index in group_indices}
        for left, right, drv, significance in zip(
            idx_i, idx_j, abs_delta, pair_significance, strict=True
        ):
            left_index = group_indices[left]
            right_index = group_indices[right]
            epoch_max_delta[left_index] = max(epoch_max_delta[left_index], float(drv))
            epoch_max_delta[right_index] = max(epoch_max_delta[right_index], float(drv))
            epoch_max_significance[left_index] = max(
                epoch_max_significance[left_index], float(significance)
            )
            epoch_max_significance[right_index] = max(
                epoch_max_significance[right_index], float(significance)
            )
        for index in group_indices:
            epochs.loc[index, "max_epoch_abs_delta_rv"] = epoch_max_delta[index]
            epochs.loc[index, "max_epoch_pairwise_rv_significance"] = epoch_max_significance[index]
            epoch_candidate = bool(epoch_max_significance[index] > significance_threshold)
            epochs.loc[index, "candidate_variable"] = epoch_candidate
            epochs.loc[index, "variability_evidence_label"] = (
                "candidate_variable_epoch" if epoch_candidate else "no_significant_variability"
            )

    pairs = pd.DataFrame(pair_records)
    stars = pd.DataFrame(star_records)
    return epochs, pairs, stars


def _default_schema_path() -> Path:
    return Path(__file__).with_name("epoch_outlier_classifier_v3_1_schema.json")


def _validate_optional_candidate_contract(
    data: pd.DataFrame,
    schema: Mapping[str, object],
) -> bool:
    """Validate the complete diagnostic contract when any of it is present."""

    optional = set(dict(schema.get("optional_candidate_output_columns", {})))
    present = optional & set(data.columns)
    if not present:
        return False
    missing = sorted(optional - set(data.columns))
    if missing:
        raise ValueError(
            "Partial v3 diagnostic candidate contract; missing columns: "
            f"{missing}"
        )

    assessed_columns: list[pd.Series] = []
    expected_missing = pd.Series("", index=data.index, dtype="object")
    for hook in DIRECT_EVIDENCE_INPUT_HOOKS:
        values = parse_nullable_boolean_series(data[hook])
        assessed = parse_boolean_series(data[f"{hook}_assessed"], default=False)
        expected_assessed = values.notna().astype(bool)
        if not assessed.equals(expected_assessed):
            raise ValueError(f"{hook}_assessed disagrees with nullable hook state.")
        assessed_columns.append(assessed)
        unassessed = ~assessed
        if unassessed.any():
            existing = expected_missing.loc[unassessed]
            expected_missing.loc[unassessed] = np.where(
                existing.eq(""), hook, existing + ";" + hook
            )

    assessed_count = pd.concat(assessed_columns, axis=1).sum(axis=1)
    expected_complete = assessed_count.eq(len(DIRECT_EVIDENCE_INPUT_HOOKS))
    complete = parse_boolean_series(
        data["direct_evidence_input_contract_complete"], default=False
    )
    if not complete.equals(expected_complete):
        raise ValueError(
            "direct_evidence_input_contract_complete disagrees with hook assessment."
        )

    expected_status = pd.Series(
        "some_recognised_hooks_absent", index=data.index, dtype="object"
    )
    expected_status.loc[assessed_count.eq(0)] = "recognised_hooks_absent"
    expected_status.loc[expected_complete] = "all_recognised_hooks_present"
    status = data["direct_evidence_input_contract_status"].fillna("").astype(str)
    if not status.equals(expected_status):
        raise ValueError(
            "direct_evidence_input_contract_status disagrees with hook assessment."
        )
    versions = set(
        data["direct_evidence_input_contract_version"].dropna().astype(str)
    )
    if versions != {DIRECT_EVIDENCE_CONTRACT_VERSION}:
        raise ValueError(
            "Unexpected direct-evidence contract version: " f"{sorted(versions)}"
        )
    missing_hooks = data["direct_evidence_input_hooks_missing"].fillna("").astype(str)
    if not missing_hooks.equals(expected_missing):
        raise ValueError(
            "direct_evidence_input_hooks_missing disagrees with hook assessment."
        )

    for candidate in DIRECT_RULE_CANDIDATE_COLUMNS:
        values = parse_nullable_boolean_series(data[candidate])
        assessed = parse_boolean_series(data[f"{candidate}_assessed"], default=False)
        if not values.notna().astype(bool).equals(assessed):
            raise ValueError(
                f"{candidate} must be null exactly when its predicate is unassessed."
            )

    candidate_status = set(data["direct_rule_candidate_status"].dropna().astype(str))
    if candidate_status != {DIRECT_RULE_CANDIDATE_STATUS}:
        raise ValueError(
            f"Unexpected direct_rule_candidate_status: {sorted(candidate_status)}"
        )
    for column in (
        "candidate_rules_use_temporal_evidence",
        "candidate_rules_use_na_evidence",
    ):
        values = parse_nullable_boolean_series(data[column])
        if values.isna().any() or values.fillna(False).any():
            raise ValueError(f"{column} must be an assessed false value.")

    explicit = parse_nullable_boolean_series(
        data["evidence_explicit_no_valid_full_measurement"]
    )
    expected_explicit = parse_nullable_boolean_series(
        data["no_valid_full_measurement_evidence"]
    ).fillna(False)
    if explicit.isna().any() or not explicit.astype(bool).equals(
        expected_explicit.astype(bool)
    ):
        raise ValueError(
            "evidence_explicit_no_valid_full_measurement disagrees with its hook."
        )
    return True


def validate_v3_schema(
    data: pd.DataFrame,
    schema_path: str | Path | None = None,
) -> dict[str, object]:
    """Validate required columns, label/mask invariants, and whole-key flags."""

    path = Path(schema_path) if schema_path is not None else _default_schema_path()
    schema = json.loads(path.read_text())
    required_outputs = set(schema["required_output_columns"])
    missing = sorted(required_outputs - set(data.columns))
    if missing:
        raise ValueError(f"Missing required v3 output columns: {missing}")

    candidate_contract_validated = _validate_optional_candidate_contract(data, schema)

    labels = set(data["measurement_validity_label"].dropna().astype(str))
    unknown = sorted(labels - set(schema["measurement_validity_labels"]))
    if unknown:
        raise ValueError(f"Unknown v3 measurement-validity labels: {unknown}")
    if data["measurement_validity_label"].isna().any():
        raise ValueError("Null v3 measurement-validity labels found.")

    for column, expected in [
        ("classifier_version", CLASSIFIER_VERSION),
        ("schema_version", SCHEMA_VERSION),
    ]:
        values = set(data[column].dropna().astype(str))
        if values != {expected}:
            raise ValueError(f"{column} is not constant at {expected!r}: {sorted(values)}")

    allowed_tiers = set(schema["measurement_validity_tiers"])
    tiers = set(data["measurement_evidence_tier"].dropna().astype(str))
    unknown_tiers = sorted(tiers - allowed_tiers)
    if unknown_tiers or data["measurement_evidence_tier"].isna().any():
        raise ValueError(f"Invalid v3 evidence tiers: {unknown_tiers}")
    if not data["measurement_validity_tier"].equals(data["measurement_evidence_tier"]):
        raise ValueError("measurement_validity_tier alias disagrees with evidence tier.")
    if not data["measurement_qc_label_v3"].equals(data["measurement_validity_label"]):
        raise ValueError("measurement_qc_label_v3 disagrees with validity label.")

    if set(schema["primary_key"]).issubset(data.columns):
        duplicate_count = int(data.duplicated(schema["primary_key"]).sum())
        if duplicate_count:
            raise ValueError(f"Found {duplicate_count} duplicate v3 primary-key rows.")
    else:
        duplicate_count = 0

    usable = parse_boolean_series(data["use_for_rv_variability"], default=False)
    expected_usable = data["measurement_validity_label"].isin(USABLE_MEASUREMENT_LABELS)
    if not usable.equals(expected_usable.astype(bool)):
        raise ValueError("use_for_rv_variability is inconsistent with v3 validity labels.")

    measurement_usable = parse_boolean_series(data["measurement_usable"], default=False)
    if not measurement_usable.equals(expected_usable.astype(bool)):
        raise ValueError("measurement_usable is inconsistent with v3 validity labels.")

    expected_hard = data["measurement_validity_label"].isin(HARD_EXCLUSION_LABELS)
    hard = parse_boolean_series(data["hard_exclusion"], default=False)
    discard_epoch = parse_boolean_series(data["discard_epoch"], default=False)
    if not hard.equals(expected_hard.astype(bool)):
        raise ValueError("hard_exclusion is inconsistent with v3 validity labels.")
    if not discard_epoch.equals(expected_hard.astype(bool)):
        raise ValueError("discard_epoch is inconsistent with v3 validity labels.")

    expected_use_state = data["measurement_validity_label"].map(
        {
            "valid": "usable",
            "usable_with_warning": "usable_with_warning",
            "indeterminate_measurement": "review",
            "secure_spurious_epoch": "exclude",
            "secure_spurious_field_mjd": "exclude",
            "no_valid_full_measurement": "exclude",
        }
    )
    if not data["measurement_use_state"].equals(expected_use_state):
        raise ValueError("measurement_use_state is inconsistent with v3 labels.")
    expected_scope = data["measurement_validity_label"].map(
        {
            "valid": "none",
            "usable_with_warning": "none",
            "indeterminate_measurement": "none",
            "secure_spurious_epoch": "epoch",
            "secure_spurious_field_mjd": "field_mjd",
            "no_valid_full_measurement": "no_measurement",
        }
    )
    if not data["hard_exclusion_scope"].equals(expected_scope):
        raise ValueError("hard_exclusion_scope is inconsistent with v3 labels.")

    expected_compat = data["measurement_validity_label"].map(V2_COMPATIBILITY_LABELS)
    if not data["measurement_qc_label_v2_compat"].equals(expected_compat):
        raise ValueError("measurement_qc_label_v2_compat mapping is inconsistent.")

    discard_field = parse_boolean_series(data["discard_field_mjd"], default=False)
    expected_field = data["measurement_validity_label"].eq("secure_spurious_field_mjd")
    if not discard_field.equals(expected_field.astype(bool)):
        raise ValueError("discard_field_mjd is inconsistent with field/MJD labels.")

    partial_field_keys = 0
    if {"field_id", "mjd_id"}.issubset(data.columns):
        keyed = data.loc[data["field_id"].notna() & data["mjd_id"].notna()].copy()
        if len(keyed):
            states = keyed.groupby(["field_id", "mjd_id"], dropna=False)[
                "discard_field_mjd"
            ].nunique()
            partial_field_keys = int(states.gt(1).sum())
            if partial_field_keys:
                raise ValueError("Field/MJD secure-spurious labels are not whole-key labels.")

    temporal_used = parse_boolean_series(
        data["temporal_evidence_used_for_measurement_validity"], default=False
    )
    if temporal_used.any():
        raise ValueError("Temporal evidence was marked as measurement-validity evidence.")

    na_veto = parse_boolean_series(data["na_evidence_used_as_measurement_veto"], default=False)
    if na_veto.any():
        raise ValueError("Na evidence was marked as a measurement veto.")

    hard_reasons = data["measurement_hard_failure_reasons"].fillna("").astype(str)
    if hard_reasons.loc[expected_hard].eq("").any():
        raise ValueError("A hard exclusion is missing a direct hard-failure reason.")
    if hard_reasons.str.contains("temporal", case=False, regex=False).any():
        raise ValueError("A temporal reason appears in measurement hard failures.")

    probability = pd.to_numeric(data["p_measurement_valid"], errors="coerce")
    finite_probability = probability.notna()
    if ((probability.loc[finite_probability] < 0) | (probability.loc[finite_probability] > 1)).any():
        raise ValueError("p_measurement_valid contains values outside [0, 1].")
    probability_status = data["p_measurement_valid_status"].fillna("").astype(str)
    allowed_probability_status = {
        "not_calibrated",
        "calibrated",
        "out_of_domain",
        "not_applicable_hard_exclusion",
    }
    unknown_probability_status = sorted(
        set(probability_status) - allowed_probability_status
    )
    if unknown_probability_status:
        raise ValueError(
            f"Unknown p_measurement_valid_status values: {unknown_probability_status}"
        )
    if probability.loc[probability_status.eq("not_calibrated")].notna().any():
        raise ValueError("Uncalibrated measurement probabilities must be null.")

    return {
        "schema_path": str(path),
        "rows": int(len(data)),
        "duplicate_primary_key_rows": duplicate_count,
        "partial_field_mjd_keys": partial_field_keys,
        "classifier_version": CLASSIFIER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "unknown_evidence_tiers": unknown_tiers,
        "non_null_measurement_probabilities": int(finite_probability.sum()),
        "diagnostic_candidate_contract_validated": candidate_contract_validated,
        "label_counts": data["measurement_validity_label"].value_counts().to_dict(),
        "schema_valid": True,
    }


__all__ = [
    "CLASSIFIER_VERSION",
    "DIRECT_EVIDENCE_CONTRACT_VERSION",
    "DIRECT_EVIDENCE_INPUT_HOOKS",
    "DIRECT_RULE_CANDIDATE_COLUMNS",
    "DIRECT_RULE_CANDIDATE_STATUS",
    "SCHEMA_VERSION",
    "MEASUREMENT_VALIDITY_LABELS",
    "USABLE_MEASUREMENT_LABELS",
    "V2_COMPATIBILITY_LABELS",
    "V3Thresholds",
    "add_direct_rule_candidate_evidence",
    "add_variability_evidence",
    "classify_measurement_validity",
    "default_input_columns",
    "materialise_direct_evidence_input_contract",
    "parse_boolean",
    "parse_boolean_series",
    "parse_nullable_boolean_series",
    "rebuild_na_evidence",
    "required_input_columns",
    "validate_v3_schema",
]
