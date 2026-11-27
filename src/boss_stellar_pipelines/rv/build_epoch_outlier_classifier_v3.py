from __future__ import annotations

import hashlib

from pathlib import Path

from typing import Any

import numpy as np

import pandas as pd

from boss_stellar_pipelines.rv import build_epoch_outlier_classifier_v2 as v2_evidence

def fingerprint(path: Path, include_sha256: bool = False) -> dict[str, Any]:
    stat = path.stat()
    result: dict[str, Any] = {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if include_sha256:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        result["sha256"] = digest.hexdigest()
    return result

def normalise_ids(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    out["SDSS_ID"] = out["SDSS_ID"].astype(str)
    out["epoch"] = out["epoch"].astype(str).map(v2_evidence.normalise_epoch_name)
    return out

def build_epoch_evidence_base(
    fit_path: Path,
    manifest_path: Path,
    population_path: Path,
    max_stars: int | None,
    *,
    star_ids: set[str] | None = None,
    retain_partial_fits: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build valid-fit evidence plus the complete expected manifest visit table."""

    population_all = v2_evidence.load_population_table(population_path)
    if star_ids is not None:
        absent = star_ids.difference(population_all["SDSS_ID"])
        if absent:
            raise ValueError(f"Missing population labels for {len(absent)} requested or field stars, including {sorted(absent)[:5]}")
    if population_all["SDSS_ID"].duplicated().any():
        raise AssertionError("RAVEL population table has duplicate SDSS_ID rows.")

    if star_ids is not None and max_stars is not None:
        raise ValueError("Choose explicit star IDs or a smoke sample, not both.")
    selected_ids = star_ids if star_ids is not None else v2_evidence.choose_smoke_star_ids(population_all, max_stars)
    population = population_all
    if selected_ids is not None:
        population = population_all.loc[population_all["SDSS_ID"].isin(selected_ids)].copy()

    epoch_wide = v2_evidence.load_epoch_wide(fit_path, selected_ids, require_full=not retain_partial_fits)
    valid_wide = epoch_wide
    if retain_partial_fits:
        usable_full = valid_wide["full_minato_rv"].notna() & valid_wide["full_minato_rv_err"].gt(0)
        valid_wide = valid_wide.loc[usable_full]
    manifest_epoch, manifest_diagnostics = v2_evidence.load_manifest_epoch_table(
        manifest_path,
        selected_ids,
    )
    manifest_epoch = normalise_ids(manifest_epoch)
    valid_wide = normalise_ids(valid_wide)

    # Manifest field/night values are authoritative for the classifier join.
    valid = valid_wide.drop(columns=["mjd_id"], errors="ignore").merge(
        manifest_epoch,
        on=["SDSS_ID", "epoch"],
        how="left",
        validate="one_to_one",
    )
    missing_manifest = int(valid["field_id"].isna().sum())
    if missing_manifest:
        raise AssertionError(f"{missing_manifest} valid full-fit rows are absent from the manifest.")
    valid = valid.merge(population, on="SDSS_ID", how="left", validate="many_to_one")
    missing_population = int(valid["population_label"].isna().sum())
    if missing_population:
        raise AssertionError(f"{missing_population} valid rows are missing population labels.")

    valid = v2_evidence.add_internal_fit_evidence(valid)
    # V2's Na helper is retained as an evidence-column builder. V3 reparses the
    # raw Boolean-like fields explicitly inside its own validity core.
    valid = v2_evidence.add_na_evidence(valid)
    valid = v2_evidence.add_quality_evidence(valid)
    # Reuse only the same-epoch one-arm evidence from the v2 helper. The helper
    # also writes temporal-baseline diagnostics, but the v3 core deliberately
    # ignores every such field when deciding measurement validity.
    valid = v2_evidence.add_one_arm_pathology_guard(valid)
    valid["successful_full_fit_epoch"] = True

    # A finite RV/error pair is not sufficient to claim that an epoch has been
    # fully assessed.  Require the direct full-fit metadata, both arm fits and
    # S/N needed by the deterministic evidence path.  Missing components are
    # retained as traceable review evidence rather than silently defaulting to
    # a valid measurement.
    completeness_checks = {
        "full_posterior_method": valid["full_posterior_method"].notna()
        & valid["full_posterior_method"].astype(str).str.strip().ne(""),
        "full_coverage_flag": valid["full_coverage_flag"].notna(),
        "full_flags": valid["full_flags"].notna(),
        "blue_rv": np.isfinite(pd.to_numeric(valid["blue_minato_rv"], errors="coerce")),
        "red_rv": np.isfinite(pd.to_numeric(valid["red_minato_rv"], errors="coerce")),
        "blue_flags": valid["blue_flags"].notna(),
        "red_flags": valid["red_flags"].notna(),
        "snr": np.isfinite(pd.to_numeric(valid["snr_min_griz"], errors="coerce")),
    }
    valid["measurement_evidence_complete"] = True
    valid["measurement_evidence_missing_components"] = ""
    for component, component_ok in completeness_checks.items():
        missing_component = ~pd.Series(component_ok, index=valid.index).fillna(False)
        valid.loc[missing_component, "measurement_evidence_complete"] = False
        existing_reason = valid.loc[
            missing_component, "measurement_evidence_missing_components"
        ]
        valid.loc[missing_component, "measurement_evidence_missing_components"] = np.where(
            existing_reason.eq(""), component, existing_reason + ";" + component
        )

    parent_star = pd.read_parquet(
        manifest_path,
        columns=["SDSS_ID", "n_epochs", "xp_teff", "Teff_source", "SN_max"],
    )
    parent_star["SDSS_ID"] = parent_star["SDSS_ID"].astype(str)
    if selected_ids is not None:
        parent_star = parent_star.loc[parent_star["SDSS_ID"].isin(selected_ids)].copy()

    expected = manifest_epoch.merge(parent_star, on="SDSS_ID", how="left", validate="many_to_one")
    expected = expected.merge(population, on="SDSS_ID", how="left", validate="many_to_one")
    expected["MJD"] = pd.to_numeric(expected["mjd_id"], errors="coerce").astype(float)
    expected["successful_full_fit_epoch"] = False

    valid_keys = valid[["SDSS_ID", "epoch"]].drop_duplicates()
    missing = expected.merge(
        valid_keys.assign(_has_valid_full=True),
        on=["SDSS_ID", "epoch"],
        how="left",
        validate="one_to_one",
    )
    missing = missing.loc[missing["_has_valid_full"].isna()].drop(columns="_has_valid_full")
    if retain_partial_fits:
        fit_columns = [column for column in epoch_wide if column.startswith(("full_", "blue_", "red_", "na_"))]
        missing = missing.merge(epoch_wide[["SDSS_ID", "epoch", *fit_columns]],
                                on=["SDSS_ID", "epoch"], how="left", validate="one_to_one")

    diagnostics = {
        **manifest_diagnostics,
        "max_stars": max_stars,
        "selected_population_stars": int(len(population)),
        "expected_manifest_epochs": int(len(expected)),
        "valid_full_fit_epochs": int(len(valid)),
        "valid_full_fit_epochs_with_complete_measurement_evidence": int(
            valid["measurement_evidence_complete"].sum()
        ),
        "valid_full_fit_epochs_with_incomplete_measurement_evidence": int(
            (~valid["measurement_evidence_complete"]).sum()
        ),
        "missing_or_invalid_full_fit_epochs": int(len(missing)),
        "missing_manifest_for_valid_full": missing_manifest,
        "missing_population_for_valid_full": missing_population,
        "duplicate_expected_sdss_epoch": int(expected.duplicated(["SDSS_ID", "epoch"]).sum()),
        "duplicate_valid_sdss_epoch": int(valid.duplicated(["SDSS_ID", "epoch"]).sum()),
    }
    if diagnostics["duplicate_expected_sdss_epoch"]:
        raise AssertionError("Expected manifest visit table is not unique by SDSS_ID, epoch.")
    if diagnostics["duplicate_valid_sdss_epoch"]:
        raise AssertionError("Valid full-fit table is not unique by SDSS_ID, epoch.")
    if len(valid) + len(missing) != len(expected):
        raise AssertionError("Valid and missing full-fit rows do not partition expected manifest visits.")
    return valid, missing, population, diagnostics
