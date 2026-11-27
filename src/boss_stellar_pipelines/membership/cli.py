"""Classify one row per star on the frozen parent-population calibration."""
import argparse
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import pandas as pd

from .columns import SLIM_COLUMNS
from .rules import (CATALOGUE_REGISTRY, add_ambiguous_diagnostic_buckets, add_features,
                    build_external_matches, classify_population, find_coordinate_columns, validate_outputs)
from .velocities import recovered_hydrogen_rv_by_star


GAIA_COLUMNS = ("pmra", "pmdec", "pmra_error", "pmdec_error", "pmra_pmdec_corr",
                "astrometric_params_solved", "visibility_periods_used", "ruwe", "duplicated_source")
ALIASES = {key: "gaia_dr3_" + key for key in GAIA_COLUMNS}
ALIASES.update(source_id="GAIA_ID", phot_g_mean_mag="GAIA_G_MAG", phot_bp_mean_mag="GAIA_BP_MAG",
               phot_rp_mean_mag="GAIA_RP_MAG")
NUMERIC = ("ra", "dec", "parallax_corrected", "parallax", "parallax_error", "pmra_median",
           "pmdec_median", "GAIA_G_MAG", "GAIA_BP_MAG", "GAIA_RP_MAG", "A_V_fit", "Teff_fit",
           "xp_teff", "logL_fit", *("gaia_dr3_" + col for col in GAIA_COLUMNS[:-1]))
MATCH_COLUMNS = ["SDSS_ID", "catalogue_name", "catalogue_id", "catalogue_cloud", "match_sep_arcsec",
                 "match_radius_arcsec", "catalogue_ra_column", "catalogue_dec_column"]


def read_table(path):
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={col: "string" for col in ("SDSS_ID", "source_id", "GAIA_ID")})
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Expected a CSV or parquet file, got {path}")


def normalise_ids(table):
    if "SDSS_ID" not in table:
        raise ValueError("Missing SDSS_ID")
    table = table.copy()
    ids = table.SDSS_ID.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError("Empty SDSS_ID")
    table["SDSS_ID"] = ids
    return table


def prepare_stars(table, visits=None):
    table = normalise_ids(table)
    if table.empty or table.SDSS_ID.duplicated().any():
        raise ValueError("Supply one row per distinct star")
    for old, new in ALIASES.items():
        if new not in table and old in table:
            table = table.rename(columns={old: new})
    for col in ("ra", "dec"):
        if col not in table:
            raise ValueError(f"Missing coordinate column {col}")
    stars = table[["SDSS_ID"]].copy()
    stars["GAIA_ID"] = table.get("GAIA_ID", pd.Series(pd.NA, index=table.index, dtype="string"))
    for col in NUMERIC:
        stars[col] = pd.to_numeric(table.get(col, np.nan), errors="raise")
    stars = stars.replace([np.inf, -np.inf], np.nan)
    if not (stars.ra.between(0, 360, inclusive="left") & stars.dec.between(-90, 90)).all():
        raise ValueError("Supply finite ICRS coordinates in degrees for each star")
    pm_errors = stars.gaia_dr3_pmra_error.notna() & stars.gaia_dr3_pmdec_error.notna()
    stars.loc[pm_errors, "gaia_dr3_pmra_pmdec_corr"] = stars.loc[pm_errors, "gaia_dr3_pmra_pmdec_corr"].fillna(0)
    dup = table.get("gaia_dr3_duplicated_source", pd.Series(pd.NA, index=table.index)).astype("string").str.lower()
    if (~dup.dropna().isin(["1", "0", "true", "false", "1.0", "0.0"])).any():
        raise ValueError("Unrecognised Gaia duplicated_source value")
    stars["gaia_dr3_duplicated_source"] = dup.isin(["true", "1", "1.0"])
    stars["systemic_rv"] = np.nan
    stars["systemic_rv_source"] = "missing"
    for key in ("systemic_rv", "RV_mean"):
        if key in table:
            primary = pd.to_numeric(table[key], errors="raise")
            use = stars.systemic_rv.isna() & np.isfinite(primary)
            stars.loc[use, "systemic_rv"] = primary[use]
            stars.loc[use, "systemic_rv_source"] = key
    if visits is not None:
        visits = normalise_ids(visits).replace([np.inf, -np.inf], np.nan)
        if "SPEC_FILE" in visits and visits.duplicated(["SDSS_ID", "SPEC_FILE"]).any():
            raise ValueError("Duplicate visit for the same star and spectrum")
        recovered = recovered_hydrogen_rv_by_star(visits)
        stars = stars.merge(recovered, on="SDSS_ID", how="left", validate="one_to_one")
        use = stars.systemic_rv.isna() & stars.recovered_hydrogen_rv.notna()
        stars.loc[use, "systemic_rv_source"] = "recovered_hydrogen_epoch_mean"
        stars.loc[use, "systemic_rv"] = stars.loc[use, "recovered_hydrogen_rv"]
        stars["recovered_hydrogen_rv_n_spectra"] = stars.recovered_hydrogen_rv_n_spectra.fillna(0).astype(int)
    return stars


def download_catalogue(identifier):
    from astroquery.vizier import Vizier
    from requests.exceptions import RequestException

    servers = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")
    for server in servers:
        client = Vizier(columns=["**"], row_limit=-1, vizier_server=server)
        client.TIMEOUT = 20
        try:
            tables = client.get_catalogs(identifier)
        except RequestException:
            if server == servers[-1]:
                raise
            continue
        if len(tables) != 1:
            raise ValueError(f"Expected one VizieR table for {identifier}, received {len(tables)}")
        return tables[0].to_pandas()


def catalogues(directory, fetch):
    result = {}
    for name, meta in CATALOGUE_REGISTRY.items():
        path = directory / meta["cached_table"]
        if not path.is_file():
            if not fetch:
                raise FileNotFoundError(f"Missing {path}. Supply the caches or use --fetch-catalogues.")
            table = download_catalogue(meta["catalogue"])
            directory.mkdir(exist_ok=True, parents=True)
            # Publish a complete cache file even if a download or conversion fails.
            with NamedTemporaryFile(dir=directory, suffix=".parquet") as tmp:
                table.to_parquet(tmp.name, index=False)
                try:
                    os.link(tmp.name, path)
                except FileExistsError:
                    pass  # Another process has already published the completed cache.
        table = pd.read_parquet(path)
        ra, dec = find_coordinate_columns(table)
        # Other VizieR columns can be vectors. Membership only uses sky positions.
        result[name] = table[[ra, dec]].replace([np.inf, -np.inf], np.nan)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stars", type=Path, required=True, help="Star metadata (CSV or parquet)")
    parser.add_argument("--visits", type=Path, help="Optional visit-level hydrogen RV measurements")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--catalogues", type=Path, help="Directory of reference catalogue parquet files")
    group.add_argument("--matches", type=Path, help="Completed external crossmatch with separation metadata")
    parser.add_argument("--fetch-catalogues", action="store_true", help="Download missing tables from VizieR")
    parser.add_argument("--output", type=Path, required=True, help="New output parquet file")
    parser.add_argument("--slim", action="store_true", help="Write the 16-column parent catalogue format")
    args = parser.parse_args()
    if args.fetch_catalogues and not args.catalogues:
        parser.error("--fetch-catalogues requires --catalogues")
    if args.output.suffix != ".parquet" or args.output.exists():
        parser.error("Choose a new output file with the .parquet extension")
    stars = prepare_stars(read_table(args.stars), read_table(args.visits) if args.visits else None)
    calibration = json.loads(Path(__file__).with_name("calibration.json").read_text())
    radius = calibration["match_radius_arcsec"]
    if args.matches:
        matches = normalise_ids(read_table(args.matches))
        if missing := set(MATCH_COLUMNS).difference(matches):
            raise ValueError(f"Missing external match columns {sorted(missing)}")
        if not (matches["catalogue_cloud"].isin(["lmc", "smc"]) & matches["match_radius_arcsec"].eq(radius)
                & matches["match_sep_arcsec"].between(0, radius)).all():
            raise ValueError("Invalid external match cloud or angular separation")
        matches = matches.loc[matches.SDSS_ID.isin(stars.SDSS_ID)]
    else:
        matches = build_external_matches(stars, catalogues(args.catalogues, args.fetch_catalogues), radius)
    loci = {key: {"mean": np.array(val["mean_pmra_pmdec"]), "cov": np.array(val["cov_pmra_pmdec"])}
            for key, val in calibration["proper_motion_loci"].items()}
    features, _ = add_features(stars, matches, reference_loci=loci)
    result = add_ambiguous_diagnostic_buckets(classify_population(features))
    validate_outputs(result, len(stars), matches)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".parquet") as tmp:
        (result[SLIM_COLUMNS] if args.slim else result).to_parquet(tmp.name, index=False)
        os.link(tmp.name, args.output)
    print(result.groupby(["population_label", "membership_tier"]).size().to_string())


if __name__ == "__main__":
    main()
