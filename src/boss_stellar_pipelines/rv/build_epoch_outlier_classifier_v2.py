from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SNR_COLUMNS = ["snr_u", "snr_g", "snr_r", "snr_i", "snr_z"]

STELLAR_FITS = ["blue", "red", "full"]

INTERNAL_FIT_PAIRS = [("blue", "red"), ("blue", "full"), ("red", "full")]

DEFAULT_THRESHOLDS = {
    "temporal_agreement_x": 5.0,
    "temporal_isolated_x": 5.0,
    "temporal_surprise": 2.0,
    "temporal_contrast": 1.0,
    "internal_x": 8.0,
    "internal_abs_delta_rv": 30.0,
    "internal_large_raw_delta_rv": 50.0,
    "internal_significant_x": 5.0,
    "internal_significant_abs_delta_rv": 30.0,
    "internal_severe_x": 8.0,
    "blue_red_sigma_ratio_watch": 3.0,
    "blue_red_sigma_ratio_imbalance": 5.0,
    "na_relative_x_galactic": 7.0,
    "na_abs_rv_watch_galactic": 100.0,
    "na_abs_rv_extreme_galactic": 200.0,
    "same_field_min_repeat_context": 10,
    "same_field_strong_repeat_context": 20,
    "same_field_very_strong_repeat_context": 50,
    "same_field_large_abs_residual": 30.0,
    "same_field_large_x": 5.0,
    "same_field_same_sign_fraction": 0.70,
    "same_field_low_n_same_sign_fraction": 0.80,
    "neighbour_min_repeat_context": 10,
    "neighbour_min_fields": 2,
    "neighbour_large_abs_residual": 25.0,
    "neighbour_large_x": 4.0,
    "neighbour_same_sign_fraction": 0.70,
    "neighbour_kinematic_min_field_context": 10,
    "neighbour_kinematic_min_context": 30,
    "neighbour_kinematic_min_fields": 2,
    "neighbour_kinematic_large_delta_rv": 30.0,
    "neighbour_kinematic_large_delta_x": 3.0,
    "neighbour_kinematic_min_parallax_half_width": 0.20,
    "neighbour_kinematic_fractional_parallax_half_width": 0.50,
    "low_snr": 10.0,
    "very_low_snr": 5.0,
    "good_snr": 20.0,
    "large_full_rv_error": 50.0,
    "fit_boundary_abs_rv": 450.0,
    "field_mjd_min_ravel_stars": 10,
    "field_mjd_min_other_mjds": 2,
    "field_mjd_ravel_large_abs_delta_rv": 50.0,
    "field_mjd_short_history_max_mjds": 3,
    "field_mjd_short_history_multi_shift_min_keys": 2,
    "one_arm_full_clean_agreement_abs_delta_rv": 50.0,
    "one_arm_full_clean_agreement_x": 5.0,
    "one_arm_clean_fallback_max_delta_from_other_full": 100.0,
    "one_arm_clean_fallback_min_full_excess_delta": 100.0,
    "one_arm_stable_other_epoch_min_count": 5,
    "one_arm_stable_other_epoch_max_span": 30.0,
    "one_arm_stable_baseline_large_full_delta_rv": 150.0,
    "temporal_internal_stable_other_epoch_min_count": 5,
    "temporal_internal_stable_other_epoch_max_span": 30.0,
    "temporal_internal_stable_baseline_large_full_delta_rv": 150.0,
    "temporal_internal_severe_abs_delta_rv": 150.0,
    "temporal_internal_severe_x": 15.0,
}

def as_list(value: object) -> list[object]:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return [np.nan]
    return [value]

def normalise_epoch_name(value: object) -> str:
    text = str(value)
    return text[:-5] if text.endswith(".fits") else text

def field_id(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").round().astype("Int64")

def mjd_id(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").round().astype("Int64")

def read_star_rows(path, columns, star_ids):
    """Push the star selection down to parquet for both integer and text IDs."""
    filters = None
    if star_ids is not None:
        dtype = pq.ParquetFile(path).schema_arrow.field("SDSS_ID").type
        values = [int(key) for key in star_ids] if pa.types.is_integer(dtype) else list(star_ids)
        filters = [("SDSS_ID", "in", values)]
    return pd.read_parquet(path, columns=columns, filters=filters)


def load_epoch_wide(
    epoch_path: Path, star_ids: set[str] | None = None, *, require_full: bool = True,
) -> pd.DataFrame:
    values = [
        "minato_rv",
        "minato_rv_err",
        "minato_rv_err_minus",
        "minato_rv_err_plus",
        "minato_rv_err_large_side",
        "minato_rv_err_asymmetry_ratio",
        "abs_rv_over_minato_rv_err",
        "posterior_method",
        "coverage_flag",
        "dropped_lines",
        "lines_used",
        "na_chains_rejected",
        "na_quality_flag",
        "na_posterior_warning",
        "na_warning_reasons",
        "flags",
    ]
    ids = ["SDSS_ID", "epoch", "MJD", "n_epochs", "xp_teff", "Teff_source", "SN_max"]
    epoch = read_star_rows(epoch_path, [*ids, "family", *values], star_ids)
    epoch["SDSS_ID"] = epoch["SDSS_ID"].astype(str)
    if star_ids is not None:
        epoch = epoch.loc[epoch["SDSS_ID"].isin(star_ids)].copy()
    keys = ["SDSS_ID", "epoch", "MJD"]
    metadata = epoch[ids].drop_duplicates()
    if metadata.duplicated(keys).any():
        raise ValueError("Inconsistent visit metadata between fit families")
    wide = epoch.pivot(index=keys, columns="family", values=values)
    wide.columns = [f"{family}_{value}" for value, family in wide.columns]
    wide = metadata.merge(wide.reset_index(), on=keys, validate="one_to_one")
    for family in (*STELLAR_FITS, "na"):
        for value in values[:7]:
            col = f"{family}_{value}"
            if col in wide:
                wide[col] = pd.to_numeric(wide[col], errors="raise").replace([np.inf, -np.inf], np.nan)
    wide["SDSS_ID"] = wide["SDSS_ID"].astype(str)
    wide["epoch"] = wide["epoch"].astype(str).map(normalise_epoch_name)
    if require_full:
        wide = wide.dropna(subset=["full_minato_rv", "full_minato_rv_err"])
        wide = wide.loc[wide["full_minato_rv_err"].gt(0)].copy()
    else:
        family_columns = [f"{family}_{value}" for family in (*STELLAR_FITS, "na") for value in values]
        wide = wide.reindex(columns=[*ids, *family_columns])
    wide["mjd_id"] = mjd_id(wide["MJD"])
    return wide.sort_values(["SDSS_ID", "MJD", "epoch"]).reset_index(drop=True)

def load_manifest_epoch_table(path: Path, star_ids: set[str] | None) -> tuple[pd.DataFrame, dict[str, int]]:
    columns = [
        "SDSS_ID",
        "ra",
        "dec",
        "GAIA_ID",
        "GAIA_G_MAG",
        "GAIA_BP_MAG",
        "GAIA_RP_MAG",
        "MJD",
        "SPEC_FILE",
        "FIELD",
        "PROGRAMNAME",
        *SNR_COLUMNS,
    ]
    parent = pd.read_parquet(path, columns=columns)
    parent["SDSS_ID"] = parent["SDSS_ID"].astype(str)
    total_rows = len(parent)
    total_unique = parent["SDSS_ID"].nunique()
    if star_ids is not None:
        parent = parent.loc[parent["SDSS_ID"].isin(star_ids)].copy()
    list_columns = ["MJD", "SPEC_FILE", "FIELD", "PROGRAMNAME", *SNR_COLUMNS]
    for column in list_columns:
        parent[column] = parent[column].map(as_list)
    length_mismatch = 0
    for row in parent[list_columns].itertuples(index=False, name=None):
        if len({len(value) for value in row}) != 1:
            length_mismatch += 1
    if length_mismatch:
        raise AssertionError(f"Manifest has {length_mismatch} rows with misaligned visit-list columns.")
    exploded = parent.explode(list_columns, ignore_index=True)
    exploded["epoch"] = exploded["SPEC_FILE"].astype(str).map(normalise_epoch_name)
    exploded["field_id"] = field_id(exploded["FIELD"])
    exploded["mjd_id"] = mjd_id(exploded["MJD"])
    for column in SNR_COLUMNS:
        exploded[column] = pd.to_numeric(exploded[column], errors="coerce")
    exploded["snr_median_ugriz"] = exploded[SNR_COLUMNS].median(axis=1)
    duplicates = int(exploded.duplicated(["SDSS_ID", "epoch"]).sum())
    if duplicates:
        raise AssertionError(f"Manifest exploded table has {duplicates} duplicate SDSS_ID, epoch rows.")
    keep = [
        "SDSS_ID",
        "epoch",
        "field_id",
        "mjd_id",
        "SPEC_FILE",
        "PROGRAMNAME",
        "ra",
        "dec",
        "GAIA_ID",
        "GAIA_G_MAG",
        "GAIA_BP_MAG",
        "GAIA_RP_MAG",
        *SNR_COLUMNS,
        "snr_median_ugriz",
    ]
    diagnostics = {
        "manifest_rows": int(total_rows),
        "manifest_unique_stars": int(total_unique),
        "manifest_subset_rows": int(len(parent)),
        "manifest_exploded_rows": int(len(exploded)),
        "manifest_list_length_mismatch_rows": int(length_mismatch),
        "manifest_duplicate_sdss_epoch_after_explode": duplicates,
    }
    return exploded[keep], diagnostics

def load_population_table(path: Path) -> pd.DataFrame:
    data = pd.read_parquet(path, columns=["SDSS_ID", "population_label"])
    labels = {"galactic", "lmc", "smc", "cloud_ambiguous", "unclassified"}
    if data["SDSS_ID"].isna().any() or not data["population_label"].isin(labels).all():
        raise ValueError("Population table contains missing IDs or unknown population labels")
    data["SDSS_ID"] = data["SDSS_ID"].astype(str)
    return data

def add_internal_fit_evidence(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    for left, right in INTERNAL_FIT_PAIRS:
        delta = out[f"{left}_minato_rv"] - out[f"{right}_minato_rv"]
        sigma = np.sqrt(out[f"{left}_minato_rv_err"] ** 2 + out[f"{right}_minato_rv_err"] ** 2)
        xval = np.where(sigma > 0, delta.abs() / sigma, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.maximum(
                out[f"{left}_minato_rv_err"] / out[f"{right}_minato_rv_err"],
                out[f"{right}_minato_rv_err"] / out[f"{left}_minato_rv_err"],
            )
        prefix = f"{left}_{right}"
        out[f"{prefix}_fit_delta_rv"] = delta
        out[f"{prefix}_fit_abs_delta_rv"] = delta.abs()
        out[f"{prefix}_fit_sigma"] = sigma
        out[f"{prefix}_fit_x"] = xval
        out[f"{prefix}_fit_error_ratio"] = ratio
    x_columns = [f"{left}_{right}_fit_x" for left, right in INTERNAL_FIT_PAIRS]
    delta_columns = [f"{left}_{right}_fit_abs_delta_rv" for left, right in INTERNAL_FIT_PAIRS]
    out["internal_fit_max_x"] = out[x_columns].max(axis=1)
    out["internal_fit_max_abs_delta_rv"] = out[delta_columns].max(axis=1)
    out["max_stellar_fit_x"] = out["internal_fit_max_x"]
    out["max_stellar_fit_abs_delta_rv"] = out["internal_fit_max_abs_delta_rv"]

    out["blue_red_abs_delta_rv"] = out["blue_red_fit_abs_delta_rv"]
    out["blue_red_delta_rv"] = out["blue_red_fit_delta_rv"]
    out["blue_red_x"] = out["blue_red_fit_x"]
    out["blue_red_sigma_ratio"] = out["blue_red_fit_error_ratio"]
    out["blue_red_sigma_ratio_watch"] = out["blue_red_sigma_ratio"].ge(
        DEFAULT_THRESHOLDS["blue_red_sigma_ratio_watch"]
    )
    out["internal_error_imbalance"] = out["blue_red_sigma_ratio"].ge(
        DEFAULT_THRESHOLDS["blue_red_sigma_ratio_imbalance"]
    )

    blue_err = pd.to_numeric(out["blue_minato_rv_err"], errors="coerce")
    red_err = pd.to_numeric(out["red_minato_rv_err"], errors="coerce")
    smaller_fit = pd.Series("tie", index=out.index, dtype="object")
    smaller_fit.loc[blue_err.lt(red_err)] = "blue"
    smaller_fit.loc[red_err.lt(blue_err)] = "red"
    smaller_fit.loc[blue_err.isna() | red_err.isna() | blue_err.le(0) | red_err.le(0)] = pd.NA
    out["blue_red_smaller_error_fit"] = smaller_fit
    out["blue_red_smaller_error_rv"] = np.select(
        [smaller_fit.eq("blue"), smaller_fit.eq("red")],
        [out["blue_minato_rv"], out["red_minato_rv"]],
        default=np.nan,
    )
    out["blue_red_smaller_error_sigma"] = np.select(
        [smaller_fit.eq("blue"), smaller_fit.eq("red")],
        [blue_err, red_err],
        default=np.nan,
    )
    out["internal_fallback_fit"] = np.where(out["internal_error_imbalance"], smaller_fit, pd.NA)
    out["internal_fallback_rv"] = np.where(
        out["internal_error_imbalance"], out["blue_red_smaller_error_rv"], np.nan
    )
    out["internal_fallback_rv_err"] = np.where(
        out["internal_error_imbalance"], out["blue_red_smaller_error_sigma"], np.nan
    )

    out["large_raw_internal_offset"] = out["internal_fit_max_abs_delta_rv"].ge(
        DEFAULT_THRESHOLDS["internal_large_raw_delta_rv"]
    )
    out["significant_internal_offset"] = (
        out["internal_fit_max_x"].ge(DEFAULT_THRESHOLDS["internal_significant_x"])
        & out["internal_fit_max_abs_delta_rv"].ge(
            DEFAULT_THRESHOLDS["internal_significant_abs_delta_rv"]
        )
    )
    out["severe_internal_offset"] = out["internal_fit_max_x"].ge(
        DEFAULT_THRESHOLDS["internal_severe_x"]
    )
    out["internal_fit_disagreement_flag"] = (
        out["significant_internal_offset"] | out["severe_internal_offset"]
    )
    return out

def add_na_evidence(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    valid_na = out.dropna(subset=["na_minato_rv", "na_minato_rv_err"]).loc[
        lambda d: d["na_minato_rv_err"].gt(0)
    ]
    star_na = (
        valid_na.groupby("SDSS_ID")
        .agg(
            na_star_median_rv=("na_minato_rv", "median"),
            na_star_median_err=("na_minato_rv_err", "median"),
            na_valid_epochs=("na_minato_rv", "size"),
        )
        .reset_index()
    )
    out = out.merge(star_na, on="SDSS_ID", how="left")
    denom = np.sqrt(out["na_minato_rv_err"] ** 2 + out["na_star_median_err"] ** 2)
    out["na_relative_residual"] = out["na_minato_rv"] - out["na_star_median_rv"]
    out["na_relative_x"] = np.where(denom > 0, out["na_relative_residual"].abs() / denom, np.nan)
    na_warning = out["na_na_posterior_warning"].fillna(False).astype(bool)
    na_quality_text = out["na_na_quality_flag"].fillna("").astype(str)
    na_chain_filtered = na_quality_text.str.contains("CHAIN", case=False, regex=False)
    na_nonroutine_quality = ~na_quality_text.isin(["", "CLEAN", "POSTERIOR_WARNING"])
    na_rejected = pd.to_numeric(out["na_na_chains_rejected"], errors="coerce").fillna(0).gt(0)
    cloud_like = out["population_label"].isin(["lmc", "smc", "cloud_ambiguous"])
    galactic_like = out["population_label"].eq("galactic")
    unclassified_like = ~(galactic_like | cloud_like)
    out["na_abs_rv"] = out["na_minato_rv"].abs()
    out["na_absolute_rv_watch"] = out["na_abs_rv"].ge(
        DEFAULT_THRESHOLDS["na_abs_rv_watch_galactic"]
    )
    out["na_absolute_rv_extreme"] = out["na_abs_rv"].ge(
        DEFAULT_THRESHOLDS["na_abs_rv_extreme_galactic"]
    )
    out["na_fit_problem_flag"] = na_warning | na_rejected | na_chain_filtered | na_nonroutine_quality
    out["na_relative_outlier_flag"] = (
        out["na_valid_epochs"].fillna(0).ge(2)
        & out["na_relative_x"].ge(DEFAULT_THRESHOLDS["na_relative_x_galactic"])
    )
    out["na_profile_complexity_flag"] = (
        out["na_valid_epochs"].fillna(0).ge(2)
        & (
            out["na_relative_x"].ge(5.0)
            | na_rejected
            | na_chain_filtered
            | na_nonroutine_quality
            | (na_warning & out["na_relative_x"].ge(3.0))
        )
    )
    out["na_bad_rv_support"] = (
        ~cloud_like
        & out["na_relative_outlier_flag"]
        & ~out["na_fit_problem_flag"]
    )
    out["na_fit_pathology_support"] = (
        ~cloud_like
        & out["na_relative_outlier_flag"]
        & out["na_fit_problem_flag"]
    )
    out["na_absolute_galactic_caution"] = galactic_like & out["na_absolute_rv_extreme"]
    out["na_absolute_cloud_context"] = cloud_like & out["na_absolute_rv_extreme"]
    out["na_absolute_unclassified_caution"] = unclassified_like & out["na_absolute_rv_extreme"]
    out["na_absolute_clean_caution"] = (
        (out["na_absolute_galactic_caution"] | out["na_absolute_unclassified_caution"])
        & ~out["na_fit_problem_flag"]
    )
    out["na_absolute_fit_pathology_caution"] = (
        (out["na_absolute_galactic_caution"] | out["na_absolute_unclassified_caution"])
        & out["na_fit_problem_flag"]
    )
    out["cloud_na_protected"] = cloud_like & out["na_profile_complexity_flag"]
    return out

def add_quality_evidence(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    flags = out["full_flags"].fillna("").astype(str)
    coverage = out["full_coverage_flag"].fillna("").astype(str)
    posterior = out["full_posterior_method"].fillna("").astype(str)
    griz_columns = ["snr_g", "snr_r", "snr_i", "snr_z"]
    out["snr_min_griz"] = out[griz_columns].min(axis=1)
    out["snr_min_gi"] = out[["snr_g", "snr_i"]].min(axis=1)
    out["weak_snr_epoch"] = out["snr_min_griz"].lt(DEFAULT_THRESHOLDS["low_snr"])
    out["moderate_snr_epoch"] = (
        out["snr_min_griz"].ge(DEFAULT_THRESHOLDS["low_snr"])
        & out["snr_min_griz"].lt(DEFAULT_THRESHOLDS["good_snr"])
    )
    out["good_snr_epoch"] = out["snr_min_griz"].ge(DEFAULT_THRESHOLDS["good_snr"])
    out["low_snr_epoch"] = out["weak_snr_epoch"]
    out["very_low_snr_epoch"] = out["snr_min_griz"].lt(DEFAULT_THRESHOLDS["very_low_snr"])
    out["full_fit_large_error"] = out["full_minato_rv_err"].ge(DEFAULT_THRESHOLDS["large_full_rv_error"])
    out["full_fit_boundary_rv"] = out["full_minato_rv"].abs().ge(
        DEFAULT_THRESHOLDS["fit_boundary_abs_rv"]
    )
    out["full_fit_severe_error_flag"] = (
        flags.str.contains("RV_ERR_LARGE_SIDE_SEVERE", regex=False)
        | flags.str.contains("RV_ERR_ASYM_PATHOLOGICAL", regex=False)
        | out["full_minato_rv_err_asymmetry_ratio"].fillna(1).gt(10)
    )
    out["partial_line_coverage"] = (
        coverage.str.contains("PARTIAL_LINE_COVERAGE", regex=False)
        | flags.str.contains("PARTIAL_LINE_COVERAGE", regex=False)
    )
    out["posterior_not_hdi"] = ~posterior.eq("HDI")
    out["posterior_ambiguous"] = posterior.str.contains("AMBIGUOUS", regex=False)
    family_large_error_flags = []
    family_severe_flags = []
    family_boundary_flags = []
    for fit in STELLAR_FITS:
        fit_flags = out[f"{fit}_flags"].fillna("").astype(str)
        fit_rv = pd.to_numeric(out[f"{fit}_minato_rv"], errors="coerce")
        fit_err = pd.to_numeric(out[f"{fit}_minato_rv_err"], errors="coerce")
        fit_large_side = pd.to_numeric(out[f"{fit}_minato_rv_err_large_side"], errors="coerce")
        fit_asymmetry = pd.to_numeric(out[f"{fit}_minato_rv_err_asymmetry_ratio"], errors="coerce")
        family_boundary_flags.append(fit_rv.abs().ge(DEFAULT_THRESHOLDS["fit_boundary_abs_rv"]))
        family_large_error_flags.append(fit_err.ge(DEFAULT_THRESHOLDS["large_full_rv_error"]))
        family_large_error_flags.append(fit_large_side.ge(DEFAULT_THRESHOLDS["large_full_rv_error"]))
        family_severe_flags.append(
            fit_flags.str.contains("RV_ERR_LARGE_SIDE_SEVERE", regex=False)
            | fit_flags.str.contains("RV_ERR_ASYM_PATHOLOGICAL", regex=False)
            | fit_asymmetry.fillna(1).gt(10)
        )
    out["any_stellar_fit_large_error"] = np.logical_or.reduce(family_large_error_flags)
    out["family_rv_error_severe"] = np.logical_or.reduce(family_severe_flags)
    out["any_stellar_fit_boundary_rv"] = np.logical_or.reduce(family_boundary_flags)
    out["internal_weak_fit_explanation"] = (
        out["weak_snr_epoch"]
        | out["internal_error_imbalance"].fillna(False)
        | out["partial_line_coverage"]
        | out["any_stellar_fit_large_error"]
        | out["any_stellar_fit_boundary_rv"]
    )
    out["secure_quality_problem_flag"] = (
        out["very_low_snr_epoch"]
        | out["full_fit_large_error"]
        | out["full_fit_severe_error_flag"]
        | out["posterior_ambiguous"]
    )
    out["family_fit_quality_warning"] = (
        out["family_rv_error_severe"] | out["any_stellar_fit_boundary_rv"]
    ) & ~out["secure_quality_problem_flag"]
    out["quality_problem_flag"] = out["secure_quality_problem_flag"] | out[
        "family_fit_quality_warning"
    ]
    return out

def add_one_arm_pathology_guard(data: pd.DataFrame) -> pd.DataFrame:
    """Flag cases where the full RV is probably usable despite one bad arm."""

    out = data.copy()
    full_rv = pd.to_numeric(out["full_minato_rv"], errors="coerce")
    full_err = pd.to_numeric(out["full_minato_rv_err"], errors="coerce")
    snr = pd.to_numeric(out["snr_min_griz"], errors="coerce")
    boundary = DEFAULT_THRESHOLDS["fit_boundary_abs_rv"]

    for fit in ["blue", "red"]:
        fit_flags = out[f"{fit}_flags"].fillna("").astype(str)
        fit_rv = pd.to_numeric(out[f"{fit}_minato_rv"], errors="coerce")
        fit_large_side = pd.to_numeric(out[f"{fit}_minato_rv_err_large_side"], errors="coerce")
        out[f"{fit}_one_arm_pathology"] = (
            fit_rv.abs().ge(boundary)
            | fit_flags.str.contains("RV_ERR_ASYM_PATHOLOGICAL", regex=False)
            | fit_flags.str.contains("RV_ERR_LARGE_SIDE_SEVERE", regex=False)
            | fit_large_side.ge(DEFAULT_THRESHOLDS["large_full_rv_error"])
        )

    blue_rv = pd.to_numeric(out["blue_minato_rv"], errors="coerce")
    red_rv = pd.to_numeric(out["red_minato_rv"], errors="coerce")
    blue_pathological = out["blue_one_arm_pathology"].fillna(False)
    red_pathological = out["red_one_arm_pathology"].fillna(False)
    pathological_blue_only = blue_pathological & ~red_pathological
    pathological_red_only = red_pathological & ~blue_pathological
    out["one_arm_pathology_with_clean_counterpart"] = (
        out["n_epochs"].fillna(0).ge(3) & (pathological_blue_only | pathological_red_only)
    )

    clean_fit = pd.Series(pd.NA, index=out.index, dtype="object")
    clean_fit.loc[pathological_blue_only] = "red"
    clean_fit.loc[pathological_red_only] = "blue"
    out["one_arm_clean_fit"] = clean_fit

    pathological_fit = pd.Series(pd.NA, index=out.index, dtype="object")
    pathological_fit.loc[pathological_blue_only] = "blue"
    pathological_fit.loc[pathological_red_only] = "red"
    out["one_arm_pathological_fit"] = pathological_fit

    clean_rv = pd.Series(np.nan, index=out.index, dtype=float)
    clean_rv.loc[pathological_blue_only] = red_rv.loc[pathological_blue_only]
    clean_rv.loc[pathological_red_only] = blue_rv.loc[pathological_red_only]
    out["one_arm_clean_fit_rv"] = clean_rv

    out["full_rv_central_value_usable_for_one_arm_guard"] = (
        full_rv.abs().lt(boundary)
        & full_err.gt(0.0)
        & full_err.lt(20.0)
        & snr.ge(DEFAULT_THRESHOLDS["low_snr"])
    )
    out["full_agrees_with_blue_for_one_arm_guard"] = (
        pd.to_numeric(out["blue_full_fit_abs_delta_rv"], errors="coerce").lt(
            DEFAULT_THRESHOLDS["one_arm_full_clean_agreement_abs_delta_rv"]
        )
        | pd.to_numeric(out["blue_full_fit_x"], errors="coerce").lt(
            DEFAULT_THRESHOLDS["one_arm_full_clean_agreement_x"]
        )
    )
    out["full_agrees_with_red_for_one_arm_guard"] = (
        pd.to_numeric(out["red_full_fit_abs_delta_rv"], errors="coerce").lt(
            DEFAULT_THRESHOLDS["one_arm_full_clean_agreement_abs_delta_rv"]
        )
        | pd.to_numeric(out["red_full_fit_x"], errors="coerce").lt(
            DEFAULT_THRESHOLDS["one_arm_full_clean_agreement_x"]
        )
    )
    out["one_arm_pathology_full_rv_candidate"] = (
        out["full_rv_central_value_usable_for_one_arm_guard"]
        & out["n_epochs"].fillna(0).ge(3)
        & (
            (
                pathological_blue_only
                & out["full_agrees_with_red_for_one_arm_guard"].fillna(False)
            )
            | (
                pathological_red_only
                & out["full_agrees_with_blue_for_one_arm_guard"].fillna(False)
            )
        )
    )

    out["full_rv_other_epoch_median"] = np.nan
    out["full_rv_other_epoch_count"] = 0
    out["full_rv_other_epoch_span"] = np.nan
    temporal_context = out.get("temporal_context_flag", pd.Series(False, index=out.index))
    needs_other_epoch_context = (
        out["one_arm_pathology_with_clean_counterpart"].fillna(False)
        | temporal_context.fillna(False).astype(bool)
    )
    candidate_index = set(out.index[needs_other_epoch_context])
    if candidate_index:
        candidate_stars = out.loc[list(candidate_index), "SDSS_ID"].dropna().unique()
        candidate_data = out.loc[out["SDSS_ID"].isin(candidate_stars)]
        for _, group in candidate_data.groupby("SDSS_ID", sort=False):
            candidate_group_index = [idx for idx in group.index if idx in candidate_index]
            if not candidate_group_index or len(group) < 2:
                continue
            values = pd.to_numeric(group["full_minato_rv"], errors="coerce")
            for idx in candidate_group_index:
                other = values.drop(index=idx).dropna()
                if len(other):
                    out.loc[idx, "full_rv_other_epoch_median"] = float(other.median())
                    out.loc[idx, "full_rv_other_epoch_count"] = int(len(other))
                    out.loc[idx, "full_rv_other_epoch_span"] = float(other.max() - other.min())

    out["full_rv_abs_delta_from_other_epoch_median"] = (
        full_rv - pd.to_numeric(out["full_rv_other_epoch_median"], errors="coerce")
    ).abs()
    out["full_rv_temporally_stable_for_one_arm_guard"] = (
        out["n_epochs"].fillna(0).ge(3)
        & out["full_rv_abs_delta_from_other_epoch_median"].lt(30.0)
    )
    out["strong_stable_other_epoch_full_rv_baseline"] = (
        out["full_rv_other_epoch_count"].fillna(0).ge(
            DEFAULT_THRESHOLDS["temporal_internal_stable_other_epoch_min_count"]
        )
        & out["full_rv_other_epoch_span"]
        .fillna(np.inf)
        .le(DEFAULT_THRESHOLDS["temporal_internal_stable_other_epoch_max_span"])
    )
    out["full_rv_large_outlier_from_stable_baseline"] = (
        out["strong_stable_other_epoch_full_rv_baseline"]
        & out["full_rv_abs_delta_from_other_epoch_median"]
        .fillna(0)
        .ge(DEFAULT_THRESHOLDS["temporal_internal_stable_baseline_large_full_delta_rv"])
    )
    out["one_arm_pathology_full_rv_stable"] = (
        out["one_arm_pathology_full_rv_candidate"]
        & out["full_rv_temporally_stable_for_one_arm_guard"]
    )
    out["one_arm_strong_stable_other_epoch_baseline"] = (
        out["one_arm_pathology_full_rv_candidate"]
        & out["full_rv_other_epoch_count"].fillna(0).ge(
            DEFAULT_THRESHOLDS["one_arm_stable_other_epoch_min_count"]
        )
        & out["full_rv_other_epoch_span"]
        .fillna(np.inf)
        .le(DEFAULT_THRESHOLDS["one_arm_stable_other_epoch_max_span"])
    )
    out["one_arm_full_rv_large_outlier_from_stable_baseline"] = (
        out["one_arm_strong_stable_other_epoch_baseline"]
        & out["full_rv_abs_delta_from_other_epoch_median"]
        .fillna(0)
        .ge(DEFAULT_THRESHOLDS["one_arm_stable_baseline_large_full_delta_rv"])
    )
    out["one_arm_pathology_full_rv_guarded"] = (
        out["one_arm_pathology_full_rv_candidate"]
        & ~out["one_arm_full_rv_large_outlier_from_stable_baseline"]
    )
    out["one_arm_clean_rv_abs_delta_from_other_full_median"] = (
        out["one_arm_clean_fit_rv"] - pd.to_numeric(out["full_rv_other_epoch_median"], errors="coerce")
    ).abs()
    out["one_arm_clean_fit_temporal_fallback_candidate"] = (
        out["one_arm_pathology_with_clean_counterpart"]
        & out["one_arm_clean_rv_abs_delta_from_other_full_median"]
        .fillna(np.inf)
        .le(DEFAULT_THRESHOLDS["one_arm_clean_fallback_max_delta_from_other_full"])
        & out["full_rv_abs_delta_from_other_epoch_median"]
        .fillna(-np.inf)
        .ge(
            out["one_arm_clean_rv_abs_delta_from_other_full_median"].fillna(np.inf)
            + DEFAULT_THRESHOLDS["one_arm_clean_fallback_min_full_excess_delta"]
        )
    )
    return out

def choose_smoke_star_ids(population: pd.DataFrame, max_stars: int | None) -> set[str] | None:
    if max_stars is None:
        return None
    labels = ["galactic", "lmc", "smc", "cloud_ambiguous", "unclassified"]
    per_label = max(1, max_stars // len(labels))
    selected: list[str] = []
    for label in labels:
        values = sorted(population.loc[population["population_label"].eq(label), "SDSS_ID"].astype(str).tolist())
        selected.extend(values[:per_label])
    if len(selected) < max_stars:
        seen = set(selected)
        for value in sorted(population["SDSS_ID"].astype(str).tolist()):
            if value not in seen:
                selected.append(value)
                seen.add(value)
            if len(selected) >= max_stars:
                break
    return set(selected[:max_stars])
