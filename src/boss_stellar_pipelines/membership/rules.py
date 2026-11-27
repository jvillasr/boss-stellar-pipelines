from __future__ import annotations

from typing import Any

import numpy as np

import pandas as pd

import astropy.units as u

from astropy.coordinates import SkyCoord

LMC_CENTRE = (80.8939, -69.7561)

SMC_CENTRE = (13.1867, -72.8286)

LMC_DISTANCE_MODULUS = 18.49

SMC_DISTANCE_MODULUS = 18.99

PM_SUPPORT_CHI2_2D_99 = 9.21

PM_AMBIGUOUS_CHI2_2D_BUFFER = 16.0

PM_ERROR_SEMIMAJOR_GOOD_MASYR = 0.5

STRONG_FOREGROUND_PARALLAX_MAS = 0.25

PROBABLE_FOREGROUND_PARALLAX_MAS = 0.10

FOREGROUND_PARALLAX_SNR_MIN = 5.0

LMC_SKY_RADIUS_DEG = 12.0

SMC_SKY_RADIUS_DEG = 8.0

LMC_SKY_BUFFER_DEG = 18.0

SMC_SKY_BUFFER_DEG = 12.0

CATALOGUE_REGISTRY = {
    "bloem_smc": {
        "cloud": "smc",
        "catalogue": "J/A+A/690/A289/tablea2",
        "cached_table": "vizier_bloem_tablea2.parquet",
        "description": "BLOeM SMC OB-star survey",
    },
    "vfts_lmc": {
        "cloud": "lmc",
        "catalogue": "J/A+A/530/A108",
        "cached_table": "vizier_vfts_catalogue.parquet",
        "description": "VLT-FLAMES Tarantula Survey catalogue",
    },
    "bonanos_lmc": {
        "cloud": "lmc",
        "catalogue": "J/AJ/138/1003/table1",
        "cached_table": "vizier_bonanos_lmc_table1.parquet",
        "description": "Bonanos et al. LMC massive-star spectral-type catalogue",
    },
    "bonanos_smc": {
        "cloud": "smc",
        "catalogue": "J/AJ/140/416/table1",
        "cached_table": "vizier_bonanos_smc_table1.parquet",
        "description": "Bonanos et al. SMC massive-star spectral-type catalogue",
    },
    "ullyses_smc_params": {
        "cloud": "smc",
        "catalogue": "J/A+A/695/A198/tablea1",
        "cached_table": "vizier_ullyses_smc_tablea1.parquet",
        "description": "X-Shooting ULLYSES XI SMC OB-star parameter table",
    },
    "ullyses_lmc_params": {
        "cloud": "lmc",
        "catalogue": "J/A+A/695/A198/tablea2",
        "cached_table": "vizier_ullyses_lmc_tablea2.parquet",
        "description": "X-Shooting ULLYSES XI LMC OB-star parameter table",
    },
    "ullyses_smc_notes": {
        "cloud": "smc",
        "catalogue": "J/A+A/695/A198/tablea3",
        "cached_table": "vizier_ullyses_smc_tablea3.parquet",
        "description": "X-Shooting ULLYSES XI SMC OB-star supplementary table",
    },
    "ullyses_lmc_notes": {
        "cloud": "lmc",
        "catalogue": "J/A+A/695/A198/tablea4",
        "cached_table": "vizier_ullyses_lmc_tablea4.parquet",
        "description": "X-Shooting ULLYSES XI LMC OB-star supplementary table",
    },
    "flames_lmc_n11": {
        "cloud": "lmc",
        "catalogue": "J/A+A/466/277/stars",
        "cached_table": "vizier_flames_lmc_n11_stars.parquet",
        "description": "VLT-FLAMES survey stars in the LMC N11 field",
    },
    "ogle_smc_massive_var_1": {
        "cloud": "smc",
        "catalogue": "J/A+A/562/A125/table1",
        "cached_table": "vizier_ogle_smc_massive_table1.parquet",
        "description": "OGLE-III SMC massive-star variability catalogue table 1",
    },
    "ogle_smc_massive_ellipsoidal": {
        "cloud": "smc",
        "catalogue": "J/A+A/562/A125/table2",
        "cached_table": "vizier_ogle_smc_massive_table2.parquet",
        "description": "OGLE-III SMC massive-star variability catalogue table 2",
    },
    "ogle_smc_massive_eclipsing": {
        "cloud": "smc",
        "catalogue": "J/A+A/562/A125/table3",
        "cached_table": "vizier_ogle_smc_massive_table3.parquet",
        "description": "OGLE-III SMC massive-star variability catalogue table 3",
    },
    "massey_ob_associations": {
        "cloud": "both",
        "catalogue": "J/AJ/119/2214/table2",
        "cached_table": "vizier_massey_ob_associations_table2.parquet",
        "description": "Massey et al. Magellanic OB-association photometry and spectroscopy",
    },
    "parker_lmc_ob": {
        "cloud": "lmc",
        "catalogue": "J/AJ/121/891/table1",
        "cached_table": "vizier_parker_lmc_ob_table1.parquet",
        "description": "Parker et al. LMC OB-association photometry",
    },
}

def angular_separation_deg(ra: pd.Series, dec: pd.Series, ra0: float, dec0: float) -> pd.Series:
    ra_rad = np.deg2rad(pd.to_numeric(ra, errors="coerce"))
    dec_rad = np.deg2rad(pd.to_numeric(dec, errors="coerce"))
    ra0_rad = np.deg2rad(ra0)
    dec0_rad = np.deg2rad(dec0)
    cos_sep = (
        np.sin(dec_rad) * np.sin(dec0_rad)
        + np.cos(dec_rad) * np.cos(dec0_rad) * np.cos(ra_rad - ra0_rad)
    )
    return pd.Series(np.rad2deg(np.arccos(np.clip(cos_sep, -1.0, 1.0))), index=ra.index)

def projected_cloud_coordinates(
    ra: pd.Series, dec: pd.Series, centre_ra: float, centre_dec: float
) -> tuple[pd.Series, pd.Series]:
    dra = np.deg2rad(pd.to_numeric(ra, errors="coerce") - centre_ra)
    dec_rad = np.deg2rad(pd.to_numeric(dec, errors="coerce"))
    centre_dec_rad = np.deg2rad(centre_dec)
    x = np.cos(dec_rad) * np.sin(dra)
    y = np.sin(dec_rad) * np.cos(centre_dec_rad) - np.cos(dec_rad) * np.sin(centre_dec_rad) * np.cos(dra)
    return (
        pd.Series(np.rad2deg(np.arcsin(np.clip(x, -1.0, 1.0))), index=ra.index),
        pd.Series(np.rad2deg(np.arcsin(np.clip(y, -1.0, 1.0))), index=ra.index),
    )

def first_existing(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None

def find_coordinate_columns(frame: pd.DataFrame) -> tuple[str, str]:
    columns = list(frame.columns)
    ra_col = first_existing(columns, ["RAJ2000", "RA_ICRS", "_RAJ2000", "RA", "RACAT", "RAdeg"])
    dec_col = first_existing(columns, ["DEJ2000", "DE_ICRS", "_DEJ2000", "DEC", "DE", "DECAT", "DEdeg"])
    if ra_col is None or dec_col is None:
        raise ValueError(f"Could not identify coordinate columns in {columns}")
    return ra_col, dec_col

def table_coordinates(frame: pd.DataFrame, ra_col: str, dec_col: str) -> SkyCoord:
    ra = frame[ra_col]
    dec = frame[dec_col]
    try:
        return SkyCoord(ra=np.asarray(ra, dtype=float) * u.deg, dec=np.asarray(dec, dtype=float) * u.deg)
    except (TypeError, ValueError):
        return SkyCoord(ra=ra.astype(str).to_numpy(), dec=dec.astype(str).to_numpy(), unit=(u.hourangle, u.deg))

def crossmatch_catalogue(
    stars: pd.DataFrame, catalogue: pd.DataFrame, catalogue_name: str, cloud: str, radius_arcsec: float
) -> pd.DataFrame:
    ra_col, dec_col = find_coordinate_columns(catalogue)
    catalogue = catalogue.copy()
    valid_coordinates = catalogue[ra_col].notna() & catalogue[dec_col].notna()
    valid_coordinates &= catalogue[ra_col].astype(str).str.strip().ne("")
    valid_coordinates &= catalogue[dec_col].astype(str).str.strip().ne("")
    catalogue = catalogue.loc[valid_coordinates].reset_index(drop=True)
    if catalogue.empty:
        return pd.DataFrame()
    sample = stars.dropna(subset=["ra", "dec"]).copy()
    sample_coords = SkyCoord(ra=sample["ra"].to_numpy(dtype=float) * u.deg, dec=sample["dec"].to_numpy(dtype=float) * u.deg)
    cat_coords = table_coordinates(catalogue, ra_col, dec_col)
    nearest_index, separation, _ = sample_coords.match_to_catalog_sky(cat_coords)
    matched = separation <= radius_arcsec * u.arcsec
    left = sample.loc[matched, ["SDSS_ID", "ra", "dec", "GAIA_ID"]].reset_index(drop=True)
    right = catalogue.iloc[nearest_index[matched]].reset_index(drop=True)
    right = right.rename(columns={column: f"external_{column}" for column in right.columns})
    for column in right.select_dtypes(include=["object"]).columns:
        right[column] = right[column].astype(str)
    result = pd.concat([left, right.reset_index(drop=True)], axis=1)
    result["catalogue_name"] = catalogue_name
    result["catalogue_id"] = CATALOGUE_REGISTRY[catalogue_name]["catalogue"]
    result["catalogue_description"] = CATALOGUE_REGISTRY[catalogue_name]["description"]
    if cloud == "both":
        lmc_sep = angular_separation_deg(result["ra"], result["dec"], *LMC_CENTRE)
        smc_sep = angular_separation_deg(result["ra"], result["dec"], *SMC_CENTRE)
        result["catalogue_cloud"] = np.where(lmc_sep.lt(smc_sep), "lmc", "smc")
    else:
        result["catalogue_cloud"] = cloud
    result["match_sep_arcsec"] = separation[matched].arcsec
    result["match_radius_arcsec"] = radius_arcsec
    result["catalogue_ra_column"] = ra_col
    result["catalogue_dec_column"] = dec_col
    return result

def build_external_matches(
    stars: pd.DataFrame, catalogues: dict[str, pd.DataFrame], radius_arcsec: float
) -> pd.DataFrame:
    rows = []
    for name, catalogue in catalogues.items():
        rows.append(crossmatch_catalogue(stars, catalogue, name, CATALOGUE_REGISTRY[name]["cloud"], radius_arcsec))
    if not rows:
        return pd.DataFrame()
    matches = pd.concat(rows, ignore_index=True)
    for column in matches.select_dtypes(include=["object"]).columns:
        matches[column] = matches[column].astype(str)
    return matches

def robust_pm_locus(data: pd.DataFrame, cloud: str) -> dict[str, object]:
    if cloud == "lmc":
        core = (
            data["lmc_sep_deg"].le(5.0)
            & data["parallax_snr"].lt(5.0)
            & data["systemic_rv"].between(150.0, 400.0)
        )
        fallback_mean = np.array([1.80, 0.35])
        fallback_cov = np.array([[0.18**2, 0.0], [0.0, 0.35**2]])
    else:
        core = (
            data["smc_sep_deg"].le(1.5)
            & data["parallax_snr"].lt(5.0)
            & data["systemic_rv"].between(80.0, 250.0)
        )
        fallback_mean = np.array([0.75, -1.25])
        fallback_cov = np.array([[0.20**2, 0.0], [0.0, 0.18**2]])
    pm = data.loc[core, ["pmra_for_population", "pmdec_for_population"]].dropna()
    if len(pm) < 20:
        return {"mean": fallback_mean, "cov": fallback_cov, "n_reference": int(len(pm)), "used_fallback": True}
    values = pm.to_numpy(dtype=float)
    med = np.nanmedian(values, axis=0)
    delta = values - med
    dist = np.sqrt(np.sum(delta**2, axis=1))
    keep = dist <= np.nanpercentile(dist, 95)
    trimmed = values[keep]
    cov = np.cov(trimmed, rowvar=False)
    return {"mean": med, "cov": cov, "n_reference": int(len(trimmed)), "used_fallback": False}

def pm_error_semimajor(
    pmra_error: pd.Series, pmdec_error: pd.Series, pmra_pmdec_corr: pd.Series
) -> pd.Series:
    sx = pd.to_numeric(pmra_error, errors="coerce").to_numpy(dtype=float)
    sy = pd.to_numeric(pmdec_error, errors="coerce").to_numpy(dtype=float)
    corr = pd.to_numeric(pmra_pmdec_corr, errors="coerce").to_numpy(dtype=float)
    b = np.clip(corr, -1.0, 1.0) * sx * sy
    trace = sx**2 + sy**2
    determinant_term = np.sqrt(np.maximum((sx**2 - sy**2) ** 2 + 4.0 * b**2, 0.0))
    largest_eigenvalue = 0.5 * (trace + determinant_term)
    semimajor = np.sqrt(largest_eigenvalue)
    semimajor[~np.isfinite(sx) | ~np.isfinite(sy) | ~np.isfinite(corr) | (sx <= 0.0) | (sy <= 0.0)] = np.nan
    return pd.Series(semimajor, index=pmra_error.index)

def mahalanobis_distance2(
    pmra: pd.Series,
    pmdec: pd.Series,
    mean: np.ndarray,
    cov: np.ndarray,
    pmra_error: pd.Series | None = None,
    pmdec_error: pd.Series | None = None,
    pmra_pmdec_corr: pd.Series | None = None,
) -> pd.Series:
    values = np.column_stack([pmra.to_numpy(dtype=float), pmdec.to_numpy(dtype=float)])
    delta = values - mean
    if pmra_error is None or pmdec_error is None or pmra_pmdec_corr is None:
        inv_cov = np.linalg.pinv(cov)
        d2 = np.einsum("ij,jk,ik->i", delta, inv_cov, delta)
    else:
        sx = pd.to_numeric(pmra_error, errors="coerce").to_numpy(dtype=float)
        sy = pd.to_numeric(pmdec_error, errors="coerce").to_numpy(dtype=float)
        corr = pd.to_numeric(pmra_pmdec_corr, errors="coerce").to_numpy(dtype=float)
        measurement_b = np.clip(corr, -1.0, 1.0) * sx * sy
        use_measurement_cov = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(measurement_b) & (sx > 0.0) & (sy > 0.0)
        a = cov[0, 0] + np.where(use_measurement_cov, sx**2, 0.0)
        b = cov[0, 1] + np.where(use_measurement_cov, measurement_b, 0.0)
        c = cov[1, 1] + np.where(use_measurement_cov, sy**2, 0.0)
        det = a * c - b**2
        d2 = (c * delta[:, 0] ** 2 - 2.0 * b * delta[:, 0] * delta[:, 1] + a * delta[:, 1] ** 2) / det
        d2[det <= 0.0] = np.nan
    d2[~np.isfinite(values).all(axis=1)] = np.nan
    return pd.Series(d2, index=pmra.index)

def add_features(
    data: pd.DataFrame,
    external_matches: pd.DataFrame,
    reference_loci: dict[str, dict[str, object]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    result = data.copy()
    result["parallax_for_population"] = result["parallax_corrected"].where(
        result["parallax_corrected"].notna(), result["parallax"]
    )
    result["parallax_snr"] = result["parallax_for_population"] / result["parallax_error"]
    result["bp_rp"] = result["GAIA_BP_MAG"] - result["GAIA_RP_MAG"]
    result["a_g_estimate"] = (0.86 * result["A_V_fit"]).clip(lower=0.0, upper=5.0)
    result["lmc_mg"] = result["GAIA_G_MAG"] - LMC_DISTANCE_MODULUS - result["a_g_estimate"].fillna(0.0)
    result["smc_mg"] = result["GAIA_G_MAG"] - SMC_DISTANCE_MODULUS - result["a_g_estimate"].fillna(0.0)
    result["lmc_sep_deg"] = angular_separation_deg(result["ra"], result["dec"], *LMC_CENTRE)
    result["smc_sep_deg"] = angular_separation_deg(result["ra"], result["dec"], *SMC_CENTRE)
    result["lmc_x_deg"], result["lmc_y_deg"] = projected_cloud_coordinates(result["ra"], result["dec"], *LMC_CENTRE)
    result["smc_x_deg"], result["smc_y_deg"] = projected_cloud_coordinates(result["ra"], result["dec"], *SMC_CENTRE)
    result["pmra_for_population"] = result["gaia_dr3_pmra"].where(result["gaia_dr3_pmra"].notna(), result["pmra_median"])
    result["pmdec_for_population"] = result["gaia_dr3_pmdec"].where(result["gaia_dr3_pmdec"].notna(), result["pmdec_median"])
    result["pm_source_for_population"] = np.select(
        [result["gaia_dr3_pmra"].notna() & result["gaia_dr3_pmdec"].notna(), result["pmra_median"].notna() & result["pmdec_median"].notna()],
        ["gaia_dr3", "spall_median"],
        default="none",
    )
    result["gaia_pm_error_semimajor_masyr"] = pm_error_semimajor(
        result["gaia_dr3_pmra_error"], result["gaia_dr3_pmdec_error"], result["gaia_dr3_pmra_pmdec_corr"]
    )
    result["gaia_pm_uncertainty_available"] = result["gaia_pm_error_semimajor_masyr"].notna()
    result["gaia_pm_precision_good"] = (
        result["gaia_pm_uncertainty_available"]
        & result["gaia_pm_error_semimajor_masyr"].le(PM_ERROR_SEMIMAJOR_GOOD_MASYR)
        & result["gaia_dr3_astrometric_params_solved"].isin([31, 95])
    )
    result["gaia_astrometric_quality_clean"] = (
        result["gaia_dr3_astrometric_params_solved"].isin([31, 95])
        & result["gaia_dr3_visibility_periods_used"].ge(8)
        & result["gaia_dr3_ruwe"].lt(1.4)
        & ~result["gaia_dr3_duplicated_source"].fillna(False).astype(bool)
    )

    # New stars can be classified on the empirical scale of an existing release.
    loci = reference_loci if reference_loci is not None else {
        cloud: robust_pm_locus(result, cloud) for cloud in ("lmc", "smc")
    }
    for cloud in ["lmc", "smc"]:
        result[f"{cloud}_pm_locus_mahalanobis2"] = mahalanobis_distance2(
            result["pmra_for_population"],
            result["pmdec_for_population"],
            loci[cloud]["mean"],
            loci[cloud]["cov"],
        )
        result[f"{cloud}_pm_mahalanobis2"] = mahalanobis_distance2(
            result["pmra_for_population"],
            result["pmdec_for_population"],
            loci[cloud]["mean"],
            loci[cloud]["cov"],
            result["gaia_dr3_pmra_error"],
            result["gaia_dr3_pmdec_error"],
            result["gaia_dr3_pmra_pmdec_corr"],
        )

    result["near_lmc_sky"] = result["lmc_sep_deg"].le(LMC_SKY_RADIUS_DEG)
    result["near_smc_sky"] = result["smc_sep_deg"].le(SMC_SKY_RADIUS_DEG)
    result["in_cloud_sky"] = result["near_lmc_sky"] | result["near_smc_sky"]
    result["lmc_sky_buffer"] = result["lmc_sep_deg"].gt(LMC_SKY_RADIUS_DEG) & result["lmc_sep_deg"].le(
        LMC_SKY_BUFFER_DEG
    )
    result["smc_sky_buffer"] = result["smc_sep_deg"].gt(SMC_SKY_RADIUS_DEG) & result["smc_sep_deg"].le(
        SMC_SKY_BUFFER_DEG
    )
    result["in_cloud_sky_buffer"] = result["lmc_sky_buffer"] | result["smc_sky_buffer"]
    significant_positive_parallax = result["parallax_snr"].gt(FOREGROUND_PARALLAX_SNR_MIN)
    result["strong_foreground_parallax"] = result["parallax_for_population"].gt(
        STRONG_FOREGROUND_PARALLAX_MAS
    ) & significant_positive_parallax
    result["probable_foreground_parallax"] = (
        result["parallax_for_population"].gt(PROBABLE_FOREGROUND_PARALLAX_MAS)
        & result["parallax_for_population"].le(STRONG_FOREGROUND_PARALLAX_MAS)
        & significant_positive_parallax
    )
    result["cloud_compatible_parallax"] = (
        result["parallax_snr"].le(FOREGROUND_PARALLAX_SNR_MIN)
        | result["parallax_for_population"].le(PROBABLE_FOREGROUND_PARALLAX_MAS)
    )

    result["lmc_pm_consistent_raw"] = result["lmc_pm_locus_mahalanobis2"].lt(PM_SUPPORT_CHI2_2D_99)
    result["smc_pm_consistent_raw"] = result["smc_pm_locus_mahalanobis2"].lt(PM_SUPPORT_CHI2_2D_99)
    result["lmc_pm_support"] = (
        result["lmc_pm_locus_mahalanobis2"].le(PM_AMBIGUOUS_CHI2_2D_BUFFER)
        & result["gaia_pm_precision_good"]
    )
    result["smc_pm_support"] = (
        result["smc_pm_locus_mahalanobis2"].le(PM_AMBIGUOUS_CHI2_2D_BUFFER)
        & result["gaia_pm_precision_good"]
    )
    result["lmc_pm_ambiguous"] = result["lmc_pm_locus_mahalanobis2"].between(
        PM_SUPPORT_CHI2_2D_99, PM_AMBIGUOUS_CHI2_2D_BUFFER, inclusive="left"
    ) | (result["lmc_pm_consistent_raw"] & ~result["gaia_pm_precision_good"] & result["pmra_for_population"].notna())
    result["smc_pm_ambiguous"] = result["smc_pm_locus_mahalanobis2"].between(
        PM_SUPPORT_CHI2_2D_99, PM_AMBIGUOUS_CHI2_2D_BUFFER, inclusive="left"
    ) | (result["smc_pm_consistent_raw"] & ~result["gaia_pm_precision_good"] & result["pmdec_for_population"].notna())
    result["galactic_pm_evidence"] = (
        result["in_cloud_sky"]
        & result["gaia_pm_precision_good"]
        & result["pmra_for_population"].notna()
        & result["pmdec_for_population"].notna()
        & ~result["lmc_pm_support"]
        & ~result["smc_pm_support"]
        & ~result["lmc_pm_ambiguous"]
        & ~result["smc_pm_ambiguous"]
    )

    result["lmc_rv_support"] = result["systemic_rv"].between(150.0, 400.0)
    result["smc_rv_support"] = result["systemic_rv"].between(80.0, 250.0)
    result["lmc_cmd_support"] = (
        result["lmc_mg"].between(-8.5, 0.5)
        & result["bp_rp"].between(-0.8, 1.8)
        & (result["Teff_fit"].gt(9000.0) | result["xp_teff"].gt(9000.0) | result["logL_fit"].gt(2.0))
    )
    result["smc_cmd_support"] = (
        result["smc_mg"].between(-8.8, 0.8)
        & result["bp_rp"].between(-0.8, 1.8)
        & (result["Teff_fit"].gt(9000.0) | result["xp_teff"].gt(9000.0) | result["logL_fit"].gt(2.0))
    )

    if external_matches.empty:
        result["has_external_cloud_match"] = False
        result["has_lmc_catalogue_match"] = False
        result["has_smc_catalogue_match"] = False
        result["external_catalogues"] = ""
    else:
        grouped = external_matches.groupby("SDSS_ID")
        cats = grouped["catalogue_name"].apply(lambda x: ",".join(sorted(set(x)))).rename("external_catalogues")
        clouds = grouped["catalogue_cloud"].apply(lambda x: sorted(set(x))).rename("external_clouds")
        result = result.merge(cats.reset_index(), on="SDSS_ID", how="left").merge(
            clouds.reset_index(), on="SDSS_ID", how="left"
        )
        result["external_catalogues"] = result["external_catalogues"].fillna("")
        result["external_clouds"] = result["external_clouds"].map(lambda x: x if isinstance(x, list) else [])
        result["has_lmc_catalogue_match"] = result["external_clouds"].map(lambda x: "lmc" in x)
        result["has_smc_catalogue_match"] = result["external_clouds"].map(lambda x: "smc" in x)
        result["has_external_cloud_match"] = result["has_lmc_catalogue_match"] | result["has_smc_catalogue_match"]

    result["lmc_membership_support_count"] = (
        result["lmc_pm_support"].astype(int)
        + result["lmc_rv_support"].astype(int)
        + result["has_lmc_catalogue_match"].astype(int)
    )
    result["smc_membership_support_count"] = (
        result["smc_pm_support"].astype(int)
        + result["smc_rv_support"].astype(int)
        + result["has_smc_catalogue_match"].astype(int)
    )
    result["lmc_support_count"] = result["lmc_membership_support_count"]
    result["smc_support_count"] = result["smc_membership_support_count"]
    return result, loci

def compact_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    if row["near_lmc_sky"]:
        reasons.append("near_lmc")
    if row["near_smc_sky"]:
        reasons.append("near_smc")
    if row.get("lmc_sky_buffer", False):
        reasons.append("lmc_sky_buffer")
    if row.get("smc_sky_buffer", False):
        reasons.append("smc_sky_buffer")
    if row["strong_foreground_parallax"]:
        reasons.append("strong_foreground_parallax")
    elif row["probable_foreground_parallax"]:
        reasons.append("probable_foreground_parallax")
    elif row["cloud_compatible_parallax"]:
        reasons.append("cloud_compatible_parallax")
    if row["lmc_pm_support"]:
        reasons.append("lmc_pm")
    if row["smc_pm_support"]:
        reasons.append("smc_pm")
    if row["galactic_pm_evidence"]:
        reasons.append("galactic_pm")
    if row["lmc_rv_support"]:
        reasons.append("lmc_rv")
    if row["smc_rv_support"]:
        reasons.append("smc_rv")
    if row["lmc_cmd_support"]:
        reasons.append("lmc_cmd_diagnostic")
    if row["smc_cmd_support"]:
        reasons.append("smc_cmd_diagnostic")
    if row["has_lmc_catalogue_match"]:
        reasons.append("lmc_catalogue")
    if row["has_smc_catalogue_match"]:
        reasons.append("smc_catalogue")
    return ";".join(reasons)

def classify_population(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["population_label"] = "unclassified"
    result["membership_tier"] = "insufficient"

    not_strong_foreground = ~result["strong_foreground_parallax"]
    lmc_base = result["near_lmc_sky"] & result["cloud_compatible_parallax"]
    smc_base = result["near_smc_sky"] & result["cloud_compatible_parallax"]
    lmc_secure = lmc_base & result["lmc_pm_support"] & (
        result["lmc_rv_support"] | result["has_lmc_catalogue_match"]
    )
    smc_secure = smc_base & result["smc_pm_support"] & (
        result["smc_rv_support"] | result["has_smc_catalogue_match"]
    )
    lmc_probable = pd.Series(False, index=result.index)
    smc_probable = pd.Series(False, index=result.index)

    lmc_strong_cloud_evidence = result["near_lmc_sky"] & result["lmc_pm_support"] & (
        result["lmc_rv_support"] | result["has_lmc_catalogue_match"]
    )
    smc_strong_cloud_evidence = result["near_smc_sky"] & result["smc_pm_support"] & (
        result["smc_rv_support"] | result["has_smc_catalogue_match"]
    )
    cloud_conflict = result["strong_foreground_parallax"] & (
        lmc_strong_cloud_evidence | smc_strong_cloud_evidence
    )
    cloud_context_for_mixing = result["in_cloud_sky"] | result["has_external_cloud_match"]
    mixed_cloud = cloud_context_for_mixing & (
        lmc_secure | lmc_probable | result["lmc_pm_support"] | result["has_lmc_catalogue_match"]
    ) & (smc_secure | smc_probable | result["smc_pm_support"] | result["has_smc_catalogue_match"])
    assigned_lmc = (lmc_secure | lmc_probable) & ~mixed_cloud & ~cloud_conflict
    assigned_smc = (smc_secure | smc_probable) & ~mixed_cloud & ~cloud_conflict
    both_clouds = assigned_lmc & assigned_smc
    lmc_closer = result["lmc_sep_deg"] < result["smc_sep_deg"]
    assigned_lmc = (assigned_lmc & ~both_clouds) | (both_clouds & lmc_closer)
    assigned_smc = (assigned_smc & ~both_clouds) | (both_clouds & ~lmc_closer)

    ambiguous_cloud = cloud_conflict | mixed_cloud | (
        result["in_cloud_sky"]
        & not_strong_foreground
        & ~assigned_lmc
        & ~assigned_smc
        & (
            result["lmc_pm_ambiguous"]
            | result["smc_pm_ambiguous"]
            | result["lmc_membership_support_count"].ge(1)
            | result["smc_membership_support_count"].ge(1)
        )
    )
    buffer_cloud_like = (
        ~result["in_cloud_sky"]
        & result["in_cloud_sky_buffer"]
        & not_strong_foreground
        & (
            (result["lmc_sky_buffer"] & result["lmc_pm_support"] & result["lmc_rv_support"])
            | (result["smc_sky_buffer"] & result["smc_pm_support"] & result["smc_rv_support"])
            | result["has_external_cloud_match"]
        )
    )
    ambiguous_cloud = ambiguous_cloud | buffer_cloud_like

    galactic_secure = result["strong_foreground_parallax"]
    galactic_probable = (
        ~galactic_secure
        & (
            (~result["in_cloud_sky"] & ~result["has_external_cloud_match"])
            | (result["in_cloud_sky"] & result["galactic_pm_evidence"] & result["probable_foreground_parallax"])
        )
    )

    result.loc[galactic_probable, ["population_label", "membership_tier"]] = ["galactic", "probable"]
    result.loc[galactic_secure, ["population_label", "membership_tier"]] = ["galactic", "secure"]
    result.loc[assigned_lmc & lmc_secure, ["population_label", "membership_tier"]] = ["lmc", "secure"]
    result.loc[assigned_smc & smc_secure, ["population_label", "membership_tier"]] = ["smc", "secure"]
    off_locus_cloud_pm = result["population_label"].isin(["lmc", "smc"]) & result["galactic_pm_evidence"]
    result.loc[ambiguous_cloud, ["population_label", "membership_tier"]] = ["cloud_ambiguous", "ambiguous"]
    result.loc[off_locus_cloud_pm, ["population_label", "membership_tier"]] = ["cloud_ambiguous", "ambiguous"]
    result.loc[cloud_conflict, ["population_label", "membership_tier"]] = ["cloud_ambiguous", "conflict"]

    result["population_evidence"] = result.apply(compact_reason, axis=1)
    result["classification_note"] = np.select(
        [
            result["population_label"].eq("cloud_ambiguous") & result["membership_tier"].eq("conflict"),
            result["population_label"].eq("cloud_ambiguous"),
            result["population_label"].isin(["lmc", "smc"]),
            result["population_label"].eq("galactic"),
        ],
        [
            "Cloud-like evidence conflicts with foreground astrometry or Galactic-like proper motion.",
            "Cloud evidence is incomplete or mixed between LMC and SMC.",
            "Conservative Cloud membership from sky, parallax, proper motion, and RV or catalogue support.",
            "Foreground astrometry or non-Cloud sky context favours Galactic classification.",
        ],
        default="Insufficient evidence for a conservative population assignment.",
    )
    return result

def add_ambiguous_diagnostic_buckets(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["ambiguous_diagnostic_bucket"] = ""
    ambiguous = result["population_label"].eq("cloud_ambiguous")
    result.loc[
        ambiguous
        & ~result["in_cloud_sky"]
        & result["in_cloud_sky_buffer"]
        & (result["lmc_pm_support"] | result["smc_pm_support"])
        & (result["lmc_rv_support"] | result["smc_rv_support"] | result["has_external_cloud_match"]),
        "ambiguous_diagnostic_bucket",
    ] = "cloud_like_pm_rv_in_sky_buffer"
    result.loc[
        ambiguous
        & result["ambiguous_diagnostic_bucket"].eq("")
        & result["galactic_pm_evidence"]
        & (result["lmc_rv_support"] | result["smc_rv_support"] | result["has_external_cloud_match"]),
        "ambiguous_diagnostic_bucket",
    ] = "cloud_sky_rv_or_catalogue_but_pm_off_locus"
    result.loc[
        ambiguous
        & result["ambiguous_diagnostic_bucket"].eq("")
        & (result["lmc_pm_ambiguous"] | result["smc_pm_ambiguous"])
        & (result["lmc_rv_support"] | result["smc_rv_support"] | result["has_external_cloud_match"]),
        "ambiguous_diagnostic_bucket",
    ] = "ambiguous_pm_plus_rv_or_catalogue"
    result.loc[
        ambiguous
        & result["ambiguous_diagnostic_bucket"].eq("")
        & (result["lmc_rv_support"] | result["smc_rv_support"])
        & ~result["lmc_pm_support"]
        & ~result["smc_pm_support"]
        & ~result["lmc_pm_ambiguous"]
        & ~result["smc_pm_ambiguous"],
        "ambiguous_diagnostic_bucket",
    ] = "rv_only_cloud_sky_no_pm_support"
    result.loc[
        ambiguous
        & result["ambiguous_diagnostic_bucket"].eq("")
        & ~result["gaia_pm_precision_good"]
        & (result["lmc_pm_ambiguous"] | result["smc_pm_ambiguous"]),
        "ambiguous_diagnostic_bucket",
    ] = "pm_consistent_but_imprecise"
    result.loc[
        ambiguous & result["ambiguous_diagnostic_bucket"].eq(""),
        "ambiguous_diagnostic_bucket",
    ] = "other_incomplete_cloud_evidence"
    return result

def validate_outputs(data: pd.DataFrame, parent_n: int, external_matches: pd.DataFrame) -> dict[str, Any]:
    duplicates = int(data.duplicated("SDSS_ID").sum())
    if duplicates:
        raise AssertionError(f"Population classifier has {duplicates} duplicate SDSS_ID rows.")
    if len(data) != parent_n:
        raise AssertionError(f"Expected {parent_n} rows, found {len(data)}.")
    required_match_columns = {
        "catalogue_name",
        "catalogue_id",
        "catalogue_cloud",
        "match_sep_arcsec",
        "match_radius_arcsec",
        "catalogue_ra_column",
        "catalogue_dec_column",
    }
    missing_match_columns = sorted(required_match_columns - set(external_matches.columns))
    if missing_match_columns and not external_matches.empty:
        raise AssertionError(f"External match table missing columns: {missing_match_columns}")
    na_columns = [column for column in data.columns if column.lower().startswith("na_")]
    if na_columns:
        raise AssertionError(f"Na diagnostics leaked into population table: {na_columns}")
    high_rv_cloud = data.loc[data["population_label"].isin(["lmc", "smc"]) & data["systemic_rv"].abs().gt(250.0)]
    off_locus_pm_cloud = data.loc[
        data["population_label"].isin(["lmc", "smc"]) & data["galactic_pm_evidence"]
    ]
    return {
        "duplicate_sdss_id_rows": duplicates,
        "n_population_rows": int(len(data)),
        "expected_parent_rows": int(parent_n),
        "n_external_match_rows": int(len(external_matches)),
        "external_match_columns_present": sorted(required_match_columns),
        "na_diagnostic_columns_in_output": na_columns,
        "high_abs_rv_cloud_members_retained": int(len(high_rv_cloud)),
        "off_locus_pm_cloud_members_retained_as_probable": int(len(off_locus_pm_cloud)),
    }
