# Working on BOSS stellar pipelines

Work on the copies in this repository. Preserve the science rules and upstream attribution when changing paths, file formats or command-line interfaces. A colleague should be able to install the package and run the artificial example on their own machine. Keep local survey tables, spectra, absolute machine paths and authentication details out of the repository.

## Updating a tool

1. Identify the upstream version. For HotStarsBOSS, record the complete Git commit and the branch used. For the other tools, record each source path, UTC modification time and SHA-256 of the original file. Record the UTC import time. Include scientific constants, schemas and upstream tests when they change.
2. Review the upstream differences against the current log. Merge the relevant changes into the copies. Preserve the explicit input paths and check existing behaviour on the artificial example and any affected archived comparison.
3. Update `SOURCE_VERSIONS.json` and the changelog in the same commit as the imported code. Git history keeps the earlier snapshot. For later imports use per-entry import times when only part of the original snapshot is refreshed.
4. Install the wheel in an isolated environment and run `python -m unittest discover -s tests`. Record compatibility and scientific checks in `NOTES.md`. Record changes in methodology in `DECISIONS.md`.

Maintainers with both upstream trees available can verify the version log without changing either source tree.

```bash
python tools/check_source_versions.py --hotstarsboss /path/to/HotStarsBOSS --multiplicity /path/to/multiplicity_paper
```

The script checks the pinned Git objects and the current bytes of the timestamped files. A changed upstream file is a prompt to review its difference. Import decisions stay explicit.

Ask Jaime before naming a new scientific catalogue or changing its output filename. Work in British English. Check the Git state before editing, and obtain approval before committing or publishing work.
