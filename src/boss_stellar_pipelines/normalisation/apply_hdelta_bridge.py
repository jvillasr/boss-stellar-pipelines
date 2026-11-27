"""Apply a star's Hδ plan to a completed bridge-off store, without fitting the spectra again."""
import argparse
import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from boss_stellar_pipelines.normalisation.boss_balmer_continuum import BRIDGE_LEFT, BRIDGE_RIGHT, HDELTA_BRIDGE_PLAN, _bridge_interline
from boss_stellar_pipelines.normalisation.boss_hdelta_star import ANCHORS


def apply_visit(group, plan):
    """Update just the affected native pixels in a private copy of the field."""
    if plan == ("off",):
        return
    wave = 10 ** group["LOGLAM"][:]
    lo = wave.searchsorted(BRIDGE_LEFT[0])
    hi = wave.searchsorted(BRIDGE_RIGHT[1], side="right")
    if lo == hi:
        return
    band = slice(lo, hi)
    flux, weight, original = (group[key][band] for key in ("FLUX", "IVAR", "CONTINUUM"))
    continuum = original.astype(float)
    valid = np.isfinite(continuum) & (continuum > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw_flux = flux * continuum
        raw_weight = np.divide(weight, continuum**2, out=np.zeros_like(continuum), where=valid)
    measured = valid & np.isfinite(raw_flux) & np.isfinite(raw_weight) & (raw_weight > 0)
    token = HDELTA_BRIDGE_PLAN.set(plan)
    try:
        _bridge_interline(wave[band], raw_flux, raw_weight, continuum, measured)
    finally:
        HDELTA_BRIDGE_PLAN.reset(token)
    # Use the continuum precision that will actually be stored. Preserve masked
    # samples, NaN payloads and unchanged pixels without a multiply/divide round trip.
    new = continuum.astype(original.dtype)
    changed = valid & (new != original)
    if not changed.any():
        return
    if not np.all(np.isfinite(new[changed]) & (new[changed] > 0)):
        raise ValueError(f"Invalid Hδ continuum for {group.name}")
    flux[changed] = raw_flux[changed] / new[changed]
    weight[changed] = raw_weight[changed] * new[changed].astype(float)**2
    original[changed] = new[changed]
    for key, values in (("FLUX", flux), ("IVAR", weight), ("CONTINUUM", original)):
        group[key][band] = values


def apply_field(job):
    source, target, rows = job
    shutil.copyfile(source, target)
    with h5py.File(target, "r+") as field:
        if set(rows.index) != set(field):
            raise ValueError(f"HDF5 groups disagree with registry in {source.name}")
        for row in rows.itertuples():
            if row.hdelta_bridge == "off":
                continue
            plan = None if row.hdelta_bridge == "visit" else ("shape", tuple(getattr(row, a) for a in RATIO_COLUMNS))
            apply_visit(field[row.Index], plan)
    return len(rows)


RATIO_COLUMNS = [f"r_{anchor}" for anchor in ANCHORS]


def apply_store(source, plan_file, output, workers=1):
    source, plan_file, output = (Path(p).resolve() for p in (source, plan_file, output))
    if workers < 1:
        raise ValueError("workers must be positive")
    if output.exists() or source in output.parents:
        raise ValueError("Choose a new output directory outside the source store")
    config = json.loads((source / "run_config.json").read_text())
    if config.get("hdelta_stage") != "single_fit":
        raise ValueError("Expected a bridge-off single-fit store")
    registry = pd.read_parquet(source / "processed_registry.parquet").set_index("spectrum_name", verify_integrity=True)
    plan = pd.read_parquet(plan_file)
    if "spectrum_name" in plan.columns:
        plan = plan.set_index("spectrum_name", verify_integrity=True)
    if not plan.index.is_unique or not registry.index.sort_values().equals(plan.index.sort_values()):
        raise ValueError("The plan must cover exactly the saved visits")
    plan = plan.reindex(registry.index)
    if not registry.hdelta_bridge.eq("off").all() or not plan.hdelta_bridge.isin(["off", "visit", "shape"]).all():
        raise ValueError("Unexpected bridge mode in source or plan")
    if "field" in plan and not np.array_equal(plan.field.astype(str), registry.field.astype(str)):
        raise ValueError("Plan fields disagree with the source registry")
    ratios = plan.loc[plan.hdelta_bridge.eq("shape"), RATIO_COLUMNS].to_numpy(dtype=float)
    if not np.all(np.isfinite(ratios) & (ratios > 0)):
        raise ValueError("Invalid shape ratios in the Hδ plan")
    registry[["hdelta_bridge", "hdelta_flag"]] = plan[["hdelta_bridge", "hdelta_flag"]]
    fields = sorted(source.glob("*.h5"))
    by_file = registry.groupby("h5_file", sort=False).indices
    if not set(by_file).issubset({p.name for p in fields}):
        raise ValueError("Missing source field file")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".incomplete-", dir=output.parent))
    print(f"Writing fields to {stage}", flush=True)
    jobs = ((p, stage / p.name, plan.iloc[by_file.get(p.name, [])][["hdelta_bridge", *RATIO_COLUMNS]]) for p in fields)
    if workers == 1:
        count = sum(map(apply_field, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            count = sum(pool.map(apply_field, jobs, chunksize=4))
    if count != len(registry):
        raise ValueError("Incomplete field accounting")
    registry.reset_index().to_parquet(stage / "processed_registry.parquet", index=False)
    failed = source / "failed_registry.parquet"
    if failed.exists():
        shutil.copyfile(failed, stage / failed.name)
    config.update(hdelta_stage="applied", single_fit_store=str(source),
                  hdelta_plan={"path": str(plan_file), "sha256": hashlib.sha256(plan_file.read_bytes()).hexdigest()},
                  apply_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (stage / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    if output.exists():
        raise FileExistsError(output)
    stage.rename(output)
    print(f"Published {count:,} visits in {len(fields):,} fields to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    apply_store(args.store, args.plan, args.output_dir, args.workers)


if __name__ == "__main__":
    main()
