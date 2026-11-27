#!/usr/bin/env python
"""Per-star Hδ bridge plan from a pass-1 store (WS0, 2026-11-25).

A per-visit Hδ inter-line bridge switches on for some visits of a star and
off for others, and each visit's bridge follows its own noisy inter-line flux,
so repeat visits disagree. This step decides the bridge once per star and
gives every visit of a bridged star one shared shape:

1. Decision. A star with at least two measured visits is bridged when the
   inverse-variance mean of its visits' inter-line excesses exceeds
   max(TRIGGER_FLOOR, TRIGGER_SIGMA x its uncertainty) and its combined even-
   and odd-pixel excesses are both positive: the per-visit trigger applied to
   the combined measurement. A star with one measured visit keeps the
   per-visit rule.
2. Shape. For a bridged star, the median anchor ratio (bridge height / input
   continuum at 3986-4000, 4050-4066 and 4150-4168 Å) over its guarded visits
   (bridge geometry and band S/N >= 5). Every visit of the star gets these
   ratios times its own input continuum. A bridged star without a guarded
   visit keeps the per-visit rule.
3. Flag, for visits of bridged stars: "departs" when the visit's anchor
   ratios depart from the star's shape by more than FLAG_SIGMA at some anchor
   (stars with >= 3 guarded visits), or, for stars with exactly 2 guarded
   visits, when the two disagree by more than FLAG_SIGMA (both flagged; the
   wrong one cannot be told); "ok" otherwise; "untested" for visits that are
   not guarded or stars with one guarded visit.

Stars are identified by SDSS_ID from each visit's SPALL HDU, or from a table
given with --ids (columns spectrum_name, sdss_id).

Usage:
    python boss_hdelta_star.py --store PASS1_DIR --out plan.parquet --workers 32 [--ids ids.parquet]
then pass 2:
    python normalise_boss_spectra.py ... --hdelta-plan plan.parquet
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from boss_stellar_pipelines.normalisation.boss_balmer_continuum import TRIGGER_FLOOR, TRIGGER_SIGMA
from boss_stellar_pipelines.normalisation.boss_continuum_recovery import visit_identity

ANCHORS = ("a3993", "a4058", "a4159")
FLAG_SIGMA = 5.


def _read_field(path):
    rows = []
    with h5py.File(path, "r") as h5f:
        for name, group in h5f.items():
            if "processed_time" not in group.attrs or "hdelta_bridge" not in group.attrs:
                continue
            record = json.loads(group.attrs["hdelta_bridge"])
            row = {"field": Path(path).stem, "spectrum_name": name,
                   "original_file": group.attrs.get("original_file", "")}
            for key in ("support", "excess", "sigma", "even", "odd", "snr_guard", "geometry", "applied"):
                row[key] = record.get(key)
            for values, prefix in ((record.get("ratios"), "r"), (record.get("ratio_sigma"), "s")):
                for anchor, value in zip(ANCHORS, values or [None] * 3):
                    row[f"{prefix}_{anchor}"] = value
            rows.append(row)
    return rows


def read_measurements(store, workers=1):
    """One row per saved visit of a pass-1 store, from the `hdelta_bridge` group attributes."""
    files = sorted(Path(store).glob("*.h5"))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_read_field, files, chunksize=8))
    else:
        parts = [_read_field(path) for path in files]
    table = pd.DataFrame([row for part in parts for row in part])
    if table.empty:
        raise ValueError("No processed visits in this store. Inspect the normalisation failure registry.")
    for key in ("support", "snr_guard", "geometry", "applied"):
        table[key] = table[key].fillna(False).astype(bool)
    for key in ("excess", "sigma", "even", "odd", *(f"{p}_{a}" for p in "rs" for a in ANCHORS)):
        table[key] = pd.to_numeric(table[key], errors="coerce")
    return table.set_index("spectrum_name", verify_integrity=True)


def _identity(path):
    try:
        found = visit_identity(path)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None
    return None if found is None else found[0]


def star_ids(paths, workers=1):
    """SDSS_ID of each visit from its SPALL HDU (None where it cannot be read)."""
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(_identity, paths, chunksize=64))
    return [_identity(path) for path in paths]


def plan(table):
    """Per-visit plan from measurements with an `sdss_id` column (see the module docstring)."""
    t = table.copy()
    t["visits"] = t.groupby("sdss_id").support.transform("size")
    ok = t.support & np.isfinite(t.excess) & np.isfinite(t.sigma) & (t.sigma > 0)
    w = np.where(ok, t.sigma.where(ok) ** -2., 0.)
    sums = pd.DataFrame({"sdss_id": t.sdss_id, "w": w,
                         "wx": np.where(ok, t.excess * w, 0.),
                         "we": np.where(ok & np.isfinite(t.even), t.even * w, 0.),
                         "wo": np.where(ok & np.isfinite(t.odd), t.odd * w, 0.)}).groupby("sdss_id").sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        excess, sigma = sums.wx / sums.w, sums.w ** -.5
        even, odd = sums.we / sums.w, sums.wo / sums.w
    on = (excess > np.maximum(TRIGGER_FLOOR, TRIGGER_SIGMA * sigma)) & (even > 0) & (odd > 0)
    t["star_excess"], t["star_sigma"] = t.sdss_id.map(excess), t.sdss_id.map(sigma)
    t["star_on"] = t.sdss_id.map(on).fillna(False).astype(bool)

    guarded = t.geometry & t.snr_guard
    for anchor in ANCHORS:
        guarded &= np.isfinite(t[f"r_{anchor}"]) & np.isfinite(t[f"s_{anchor}"])
    t["guarded"] = guarded
    shape = t[guarded].groupby("sdss_id")[[f"r_{a}" for a in ANCHORS]].median()
    t["n_guarded"] = t.sdss_id.map(t[guarded].groupby("sdss_id").size()).fillna(0).astype(int)

    single = t.visits.le(1)
    bridged = ~single & t.star_on & t.n_guarded.ge(1)
    t["hdelta_bridge"] = np.where(single, "visit", np.where(bridged, "shape", np.where(t.star_on, "visit", "off")))
    for anchor in ANCHORS:
        t[f"R_{anchor}"] = t.sdss_id.map(shape[f"r_{anchor}"]).where(bridged)

    # Departure from the star's shape (>= 3 guarded visits) or between the two guarded visits.
    z = np.column_stack([(t[f"r_{a}"] - t[f"R_{a}"]) / t[f"s_{a}"] for a in ANCHORS])
    t["zmax"] = np.where(t.n_guarded.ge(3) & guarded, np.nanmax(np.abs(np.where(np.isfinite(z), z, 0.)), axis=1), np.nan)
    pair = t[guarded & t.n_guarded.eq(2) & bridged]
    if len(pair):
        first = pair.groupby("sdss_id").head(1).set_index("sdss_id")
        second = pair.groupby("sdss_id").tail(1).set_index("sdss_id")
        # Keep the star labels aligned before NumPy takes the per-anchor maximum.
        second = second.loc[first.index]
        pz = np.max([abs(first[f"r_{a}"] - second[f"r_{a}"]) / np.hypot(first[f"s_{a}"], second[f"s_{a}"])
                     for a in ANCHORS], axis=0)
        pz = pd.Series(pz, index=first.index)
        t.loc[pair.index, "zmax"] = pair.sdss_id.map(pz).to_numpy()
    tested = bridged & guarded & t.n_guarded.ge(2)
    t["hdelta_flag"] = np.where(~bridged, "", np.where(~tested, "untested",
                                                        np.where(t.zmax > FLAG_SIGMA, "departs", "ok")))
    t = t.rename(columns={f"R_{a}": f"r_star_{a}" for a in ANCHORS})
    out = t[["field", "sdss_id", "hdelta_bridge", "hdelta_flag", "zmax", "star_on", "star_excess", "star_sigma",
             "visits", "n_guarded", *(f"r_star_{a}" for a in ANCHORS)]].copy()
    for anchor in ANCHORS:
        out[f"r_{anchor}"] = out[f"r_star_{anchor}"]
    return out.drop(columns=[f"r_star_{a}" for a in ANCHORS])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", required=True, help="pass-1 output directory (HDF5 files)")
    parser.add_argument("--out", required=True, help="plan file to write (parquet)")
    parser.add_argument("--ids", help="table with spectrum_name and sdss_id (default: read each visit's SPALL HDU)")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    table = read_measurements(args.store, args.workers)
    if args.ids:
        ids = pd.read_parquet(args.ids) if args.ids.endswith(".parquet") else pd.read_csv(args.ids)
        table["sdss_id"] = table.index.map(ids.set_index("spectrum_name").sdss_id)
    else:
        table["sdss_id"] = star_ids(table.original_file.tolist(), args.workers)
    missing = table.sdss_id.isna()
    if missing.any():
        # Without a star identity a visit stays on the per-visit rule.
        table.loc[missing, "sdss_id"] = "visit:" + table.index[missing]
    table["sdss_id"] = table.sdss_id.astype(str)
    result = plan(table)
    result.rename_axis("spectrum_name").reset_index().to_parquet(args.out, index=False)
    print(f"{len(result):,} visits of {result.sdss_id.nunique():,} stars; {int(missing.sum()):,} without a star identity")
    print(result.hdelta_bridge.value_counts().to_string())
    print(result.hdelta_flag.replace("", "(not bridged)").value_counts().to_string())


if __name__ == "__main__":
    main()
