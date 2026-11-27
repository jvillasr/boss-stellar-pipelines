"""Measure the reference sky lines in local reduced BOSS visit FITS."""
import argparse
from pathlib import Path
import re

import pandas as pd

from .fast_sky_rv import measure_manifest_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh sky archive directory")
    args = parser.parse_args()
    rows = []
    for path in sorted(args.input_dir.rglob("spec-*.fits")):
        match = re.fullmatch(r"spec-(\d+)-(\d+)-(\d+)\.fits", path.name)
        if match is None:
            raise ValueError(f"Unrecognised visit filename {path.name}")
        field, mjd, catalogid = match.groups()
        rows.append(dict(source_registry="local", field=field.zfill(6), mjd=int(mjd), catalogid=catalogid,
                         spectrum_name=path.stem, spec_file=path.name, raw_path=str(path.resolve()),
                         manifest_shard_id=len(rows) // 128))
    manifest = pd.DataFrame(rows)
    if manifest.empty or manifest.spectrum_name.duplicated().any():
        raise ValueError("Supply at least one reduced spectrum and only one file per visit name")
    args.output.mkdir()
    parts = args.output / "parts"
    parts.mkdir()
    for shard, block in manifest.groupby("manifest_shard_id"):
        table = measure_manifest_batch(block, line_list_path=Path(__file__).with_name("sky_rv_line_list_v1.json"))
        table.to_parquet(parts / f"sky_rv_shard_{shard:04d}.parquet", index=False)
    manifest.to_parquet(args.output / "manifest.parquet", index=False)
    print(f"Measured sky-line diagnostics for {len(manifest)} visits in {args.output}")


if __name__ == "__main__":
    main()
