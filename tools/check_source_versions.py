"""Verify original source bytes against the import log using read-only access."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hotstarsboss", type=Path, required=True, help="HotStarsBOSS Git checkout")
    parser.add_argument("--multiplicity", type=Path, required=True, help="Multiplicity analysis source directory")
    args = parser.parse_args()
    log = json.loads((Path(__file__).resolve().parents[1] / "SOURCE_VERSIONS.json").read_text())
    changed = 0
    for item in log["files"]:
        source = item["source"]
        try:
            if "commit" in item:
                original = subprocess.check_output(["git", "-C", str(args.hotstarsboss), "show",
                                                    f"{item['commit']}:{source}"])
            else:
                original = (args.multiplicity / source).read_bytes()
        except (OSError, subprocess.CalledProcessError):
            print("Unavailable", source)
            changed += 1
            continue
        if hashlib.sha256(original).hexdigest() != item["sha256"]:
            print("Changed", source)
            changed += 1
    print(f"{len(log['files'])} source entries checked, {changed} changed or unavailable")
    raise SystemExit(1 if changed else 0)


if __name__ == "__main__":
    main()
