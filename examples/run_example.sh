#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then
    echo "Usage: bash examples/run_example.sh NEW_DIRECTORY" >&2
    exit 2
fi
demo=$1
python "$(dirname "$0")/make_inputs.py" "$demo"
boss-normalise --input-dir "$demo/spectra" --output-dir "$demo/single" --workers 1
boss-hdelta-plan --store "$demo/single" --out "$demo/plan.parquet"
boss-hdelta-apply --store "$demo/single" --plan "$demo/plan.parquet" --output-dir "$demo/normalised"
boss-membership --stars "$demo/stars.csv" --visits "$demo/visits.csv" \
    --matches "$demo/matches.csv" --output "$demo/membership.parquet"
boss-rv-sky --input-dir "$demo/spectra" --output "$demo/sky"
boss-rv-check --fits "$demo/fits.parquet" --manifest "$demo/manifest.parquet" \
    --population "$demo/membership.parquet" --spectra-root "$demo/normalised" \
    --sky "$demo/sky/manifest.parquet" "$demo/sky/parts" \
    --visit 12345 1 60000 --visit 12345 1 60001 --sigma 3 --peer-coverage 0.9 --output "$demo/rv"
