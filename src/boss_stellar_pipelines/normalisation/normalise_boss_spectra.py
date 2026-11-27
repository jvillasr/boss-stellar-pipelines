#!/usr/bin/env python
"""
BOSS Spectra Continuum-Normalisation Pipeline
--------------------------------------------

Processes downloaded SDSS-V/BOSS stellar spectra from the cache directory,
applies continuum normalisation on each native spectrum grid, and writes the
results to per-field HDF5 files.

Processing steps for each visit:
1. Read native BOSS arrays from FITS (`LOGLAM`, `FLUX`, `IVAR`, `AND_MASK`,
   `OR_MASK`, `SKY`) and drop pixels below 3600 Å.
2. Mark raw artefacts (`boss_pixel_masks`): extreme excursions are left out of
   the continuum fit only; corroborated artefacts also get zero output weight.
3. Fit the continuum (`boss_normalisation.normalise_spectrum`) with the blue
   and Balmer repairs, then check the optical start and red end against the
   measured flux. On failure retry without AND_MASK pixels, then without
   flagged raw spikes.
4. If the full fit fails, or succeeds but shows a persistent flux step, look
   for steps confirmed by other visits of the star and fit the spans between
   them separately (`_recover_partial`).
5. Save `LOGLAM`, `FLUX`, `IVAR` and `CONTINUUM` per visit, a JSON attribute
   describing any recovery, and one registry row with the visit status.
   Failures go to `failed_registry.parquet`.

Notes:
- No interpolation/regridding is performed; all outputs stay on the original
    wavelength sampling of each spectrum. Pixels below 3600 Å, and pixels
    without a validated continuum, have zero weight and NaN flux.
- `FLUX` and `IVAR` in output are the normalised arrays returned by the
    normalisation routine.
- Visit status: `full`; `full_edge_masked` (full fit, failed blue- or red-edge
    pixels zero-weighted, attribute `normalisation_notes`); `partial` (spans
    fitted separately, attribute `partial_normalisation`).
- Fields run in separate worker processes (`--workers`). Build the repeat-visit
    index once with `--repeat-list` (for example the download report) rather
    than listing the cache.
- Hδ bridge per star: normal runs measure the bridge with application deferred.
    Run boss_hdelta_star.py on that store, then apply_hdelta_bridge.py on the
    saved spectra. An explicit --hdelta-plan selects the legacy refitting mode.
- Crash safety: each visit's group is flushed when written, with
    `processed_time` as its last attribute. After each field, its registry rows
    and failures go to `registry_parts/`. `--resume` continues an interrupted
    run: registered visits are skipped, complete unregistered groups are
    registered from their attributes, and incomplete ones are refitted.

Authors: Johanna Mueller-Horn et al.
Date: 2026-03-19
"""

import argparse
import hashlib
import multiprocessing
import os
import sys
import threading
import time
import concurrent.futures
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import numpy as np
import h5py
import pandas as pd
from astropy.io import fits
from tqdm import tqdm
from boss_stellar_pipelines.normalisation.boss_balmer_continuum import HDELTA_BRIDGE_PLAN
from boss_stellar_pipelines.normalisation.boss_normalisation import InvalidContinuumError, normalise_spectrum
from boss_stellar_pipelines.normalisation.boss_pixel_masks import flagged_raw_spikes as _flagged_raw_spikes, raw_pixel_masks
from boss_stellar_pipelines.normalisation.boss_continuum_recovery import (MIN_SPAN_PIXELS, RepeatIndex, confirmed_jumps,
                                     signal_span, spans_between_jumps, support)
from boss_stellar_pipelines.normalisation.boss_short_continuum import MIN_SHORT_PIXELS, fit_short_span
from boss_stellar_pipelines.normalisation.boss_spectral_steps import MIN_STEP_WAVE, likely_flux_step, log_flux_ratio, measured_boundary_jumps


MIN_WAVELENGTH = 3600.
# Strong lines that vary between visits and must not be taken for flux steps.
# Be-star emission wings reach about ±1500 km/s and binaries add RV shifts:
# protect Hβ ±40 Å and Hα ±60 Å.
PROTECTED_LINES_A = ((4821., 4901.), (6503., 6623.))
# A split after an accepted full fit must keep this fraction of the full fit's
# weighted pixels outside the confirmed step intervals; otherwise the full fit
# is kept and the steps are recorded.
MIN_SPLIT_RETENTION = .9
_PRINT_LOCK = threading.Lock()


REGISTRY_COLUMNS = ["field", "spectrum_name", "processed_time", "h5_file", "status", "hdelta_bridge", "hdelta_flag"]
# The processor seen by forked worker processes (set by process_all_fields).
_WORKER = {}


def _log(message):
    """Print one complete line; worker threads otherwise interleave output."""
    with _PRINT_LOCK:
        print(message, flush=True)


def _field_task(field_dir, existing):
    """Process one field in a worker process; return its registry rows and failures."""
    processor = _WORKER["processor"]
    start = len(processor.failures)
    updates = processor.process_field(Path(field_dir), existing, False)
    failures = processor.failures[start:]
    del processor.failures[start:]
    return updates, failures


def _write_parquet(frame, path):
    """Write a table so that a reader never sees a half-written file."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _open_field_file(path):
    """Open a field's HDF5 file for appending; move an unreadable one aside."""
    try:
        return h5py.File(path, "a")
    except OSError as e:
        if "lock" in str(e).lower() or not path.exists():
            raise
        aside = path.with_name(f"{path.name}.unreadable-{time.strftime('%Y%m%dT%H%M%S')}")
        path.rename(aside)
        _log(f"Moved unreadable {path.name} to {aside.name} ({e}); refitting the field")
        return h5py.File(path, "a")


def _json_safe(value):
    """Replace non-finite floats with None so a record can be written as strict JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def read_hdelta_plan(path):
    """spectrum_name -> (bridge plan, flag) from a boss_hdelta_star plan file."""
    table = pd.read_parquet(path)
    if "spectrum_name" not in table.columns:
        table = table.reset_index()
    plan = {}
    for row in table.itertuples(index=False):
        if row.hdelta_bridge == "shape":
            entry = ("shape", (float(row.r_a3993), float(row.r_a4058), float(row.r_a4159)))
        elif row.hdelta_bridge == "off":
            entry = ("off",)
        else:
            entry = None
        plan[str(row.spectrum_name)] = (entry, str(row.hdelta_flag))
    return plan


def _registry_row_from_group(h5f, spec_name, field_name, h5_name):
    """Registry row for a saved group, or None if the group is incomplete.

    A group is complete when its four arrays have the same non-zero length and
    it has ``processed_time``, the attribute written last.
    """
    try:
        group = h5f[spec_name]
        shapes = {group[key].shape for key in ("LOGLAM", "FLUX", "IVAR", "CONTINUUM")}
        if len(shapes) != 1 or not shapes.pop()[0] or "processed_time" not in group.attrs:
            return None
        status = "full"
        if "partial_normalisation" in group.attrs:
            status = "partial"
        elif "unfitted_edge_pixels" in json.loads(group.attrs.get("normalisation_notes", "{}")):
            status = "full_edge_masked"
        bridge = json.loads(group.attrs.get("hdelta_bridge", "{}"))
        return {"field": field_name, "spectrum_name": spec_name,
                "processed_time": float(group.attrs["processed_time"]), "h5_file": h5_name, "status": status,
                "hdelta_bridge": bridge.get("plan", "visit"), "hdelta_flag": bridge.get("flag", "")}
    except (KeyError, OSError, ValueError, TypeError, IndexError):
        return None


def _outside_protected_lines(jumps):
    return [j for j in jumps if not any(j.lower <= hi and j.upper >= lo for lo, hi in PROTECTED_LINES_A)]


def _normalised_spikes(result, ivar, support, or_mask):
    """Find extreme single-pixel excursions while protecting resolved profiles."""
    flux_norm, _, continuum, _ = result
    excess = np.where(support, flux_norm - 1, 0.0)
    continuum_snr = continuum * np.sqrt(np.clip(np.asarray(ivar, float), 0, None))
    candidates = support & (np.abs(flux_norm) > 10) & (np.abs(excess) * continuum_snr > 4)

    left = np.pad(excess[:-1], (1, 0))
    right = np.pad(excess[1:], (0, 1))
    direction = np.sign(excess)
    shoulder_min = 0.2 * np.abs(excess)
    core = candidates & (left * direction >= shoulder_min) & (right * direction >= shoulder_min)
    wings = (
        (np.pad(core[:-1], (1, 0)) & (left * direction > 0))
        | (np.pad(core[1:], (0, 1)) & (right * direction > 0))
    )
    supported = np.pad(support[:-1], (1, 0)) & np.pad(support[1:], (0, 1))
    if or_mask is not None:
        supported |= or_mask != 0
    return candidates & ~(core | wings) & supported


def _fit_with_mask(wave, flux, ivar, mask, normalise):
    if np.count_nonzero(mask) < 10:
        raise InvalidContinuumError("Too few valid pixels after continuum masking")
    return normalise(wave, flux, ivar, base_mask=mask, mask_local_refine=True)


def _refit_without_spikes(wave, flux, ivar, result, mask, or_mask, normalise):
    spikes = _normalised_spikes(result, ivar, result[1] > 0, or_mask)
    if spikes.any():
        mask = mask & ~spikes
        result = _fit_with_mask(wave, flux, np.where(spikes, 0., ivar), mask, normalise)
    return result, mask


def _boundary_disagrees(flux, ivar, continuum):
    """Check whether the uncertainty interval excludes plausible boundary flux."""
    residual = flux - continuum
    scatter = 1.4826 * np.median(abs(residual - np.median(residual)))
    noise = np.median(1 / np.sqrt(ivar))
    error = np.sqrt(np.pi / (2 * len(flux))) * max(scatter, noise)
    measured, fitted = np.median(flux), np.median(continuum)
    return measured + 2 * error < fitted / 2 or measured - 2 * error > 2 * fitted


def _guarded_fit(wave, flux, ivar, and_mask, or_mask, mask, fits_path, *,
                 segmented=False, sky=None, pixel_masks=None, recovery=None, bridge=None):
    """Fit one span with artefact masks, spike refit, boundary checks and retries.

    Returns normalised flux, normalised inverse variance and continuum on the
    input grid. Pixels in ``mask`` that end with zero weight get NaN flux and
    continuum. Raises InvalidContinuumError when every retry fails. When given,
    ``recovery`` receives edge-mask intervals and spline fallbacks, and
    ``bridge`` the Hδ bridge record of the accepted fit.
    """
    normalise = partial(normalise_spectrum, adaptive_smooth=not segmented, repair_blue=True)
    if pixel_masks is None:
        pixel_masks = raw_pixel_masks(flux, ivar, mask, or_mask, sky)
    raw_spikes, fit_only, corrupt = pixel_masks
    usable = mask & ~corrupt

    def fit_and_check(keep):
        fit_mask = keep & ~fit_only
        output_ivar = np.where(keep, ivar, 0.)
        result = _fit_with_mask(wave, flux, output_ivar, fit_mask, normalise)
        result, _ = _refit_without_spikes(wave, flux, output_ivar, result, fit_mask, or_mask, normalise)
        optical = np.flatnonzero((result[1] > 0) & (wave >= 4050))
        if len(optical) >= 50:
            for name, edge in (("optical start", optical[:25]), ("red end", optical[-25:])):
                if _boundary_disagrees(flux[edge], ivar[edge], result[2][edge]):
                    raise InvalidContinuumError(f"Measured flux is inconsistent with the {name} continuum")
        return result

    method = "raw artefact mask" if corrupt.any() else "post-fit spike mask"
    try:
        try:
            result = fit_and_check(usable)
        except InvalidContinuumError:
            if and_mask is None:
                raise
            keep = usable & (and_mask == 0)
            if np.array_equal(keep, usable):
                raise
            method = "AND_MASK retry"
            result = fit_and_check(keep)
    except InvalidContinuumError:
        if not (raw_spikes & usable).any():
            raise
        method = "raw-pixel retry"
        result = fit_and_check(usable & ~raw_spikes)
        if _normalised_spikes(result, ivar, result[1] > 0, or_mask).any():
            raise InvalidContinuumError("Flagged raw-pixel retry left residual spikes")
    flux_norm, ivar_norm, continuum, metadata = result
    if bridge is not None:
        bridge.clear()
        bridge.update(metadata.get("hdelta_bridge", {}))
    if recovery is not None and not metadata.get('spline_fit', True):
        recovery.setdefault('spline_fallback_ranges_A', []).append([float(wave[0]), float(wave[-1])])
    rejected = mask & (ivar_norm <= 0)
    if rejected.any():
        flux_norm[rejected] = np.nan
        continuum[rejected] = np.nan
        if "unfitted_edge_pixels" in metadata:
            method += " and edge continuum check"
            if recovery is not None:
                recovery.update(unfitted_edge_pixels=metadata["unfitted_edge_pixels"],
                                unfitted_edge_ranges_A=metadata["unfitted_edge_ranges_A"])
        _log(f"Applied {method} to {fits_path.name}; excluded {np.count_nonzero(rejected)} pixels")
    return flux_norm, ivar_norm, continuum


class SDSSSpectraProcessor:
    def __init__(self,
                 input_dir: str = "data/raw",
                 output_dir: str = "data/processed",
                 *,
                 retry_with_and_mask: bool = True,
                 reference_dir: str | Path | None = None,
                 hdelta_plan: dict | None = None):
        """
        Initialize processor.

        Args:
            input_dir: root directory containing field*/ FITS spectra
            output_dir: root directory for processed spectra
            retry_with_and_mask: enable the guarded pipeline (default True):
                raw artefact masks, blue and Balmer repairs, boundary checks,
                the AND_MASK and raw-pixel retries, and step-split or partial
                recovery. With False only the plain spline fit runs.
            reference_dir: existing raw cache for comparison visits. Defaults
                to input_dir and can point to the parent cache for staged subsets.
            hdelta_plan: per-visit Hδ bridge plan for pass 2 (read_hdelta_plan);
                with an explicit plan, missing entries use the per-visit rule.
                With no plan, measure the bridge and defer its application.
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.retry_with_and_mask = retry_with_and_mask
        self.hdelta_plan = hdelta_plan
        self.failures = []
        self._failure_lock = threading.Lock()
        self.repeat_index = RepeatIndex(self.input_dir if reference_dir is None else reference_dir)

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Registry file, plus per-field parts written as fields finish
        self.registry_file = self.output_dir / "processed_registry.parquet"
        self.failure_file = self.output_dir / "failed_registry.parquet"
        self.parts_dir = self.output_dir / "registry_parts"

        # Load the existing registry and any parts left by an interrupted run
        frames = [pd.read_parquet(self.registry_file)] if self.registry_file.exists() else []
        if self.parts_dir.is_dir():
            frames += [pd.read_parquet(path) for path in sorted(self.parts_dir.glob("*.registry.parquet"))]
        frames = [frame for frame in frames if not frame.empty]
        if frames:
            self.registry = pd.concat(frames, ignore_index=True).drop_duplicates(
                subset=["field", "spectrum_name"], keep="last").reset_index(drop=True)
        else:
            self.registry = pd.DataFrame(columns=REGISTRY_COLUMNS)

    def save_registry(self):
        """Save the registry and the failures to Parquet.

        Failures combine the saved failure registry, per-field parts and this
        run's failures; a visit that has since been saved is dropped from them.
        """
        _write_parquet(self.registry, self.registry_file)
        frames = [pd.read_parquet(self.failure_file)] if self.failure_file.exists() else []
        parts_dir = getattr(self, "parts_dir", None)
        if parts_dir is not None and parts_dir.is_dir():
            frames += [pd.read_parquet(path) for path in sorted(parts_dir.glob("*.failures.parquet"))]
        if self.failures:
            frames.append(pd.DataFrame(self.failures))
        if frames:
            failures = pd.concat(frames, ignore_index=True).drop_duplicates(
                subset=["field", "spectrum_name"], keep="last")
            saved = set(zip(self.registry["field"].astype(str), self.registry["spectrum_name"].astype(str)))
            keep = [key not in saved for key in zip(failures["field"].astype(str),
                                                     failures["spectrum_name"].astype(str))]
            _write_parquet(failures[keep], self.failure_file)

    def _existing_registry_lookup(self):
        """Build a lookup: field -> already processed spectrum names."""
        lookup = {}
        if self.registry.empty:
            return lookup

        grouped = self.registry.groupby("field")["spectrum_name"]
        for field, names in grouped:
            lookup[field] = set(names.astype(str).tolist())
        return lookup


    def load_spectrum(self, fits_path: Path, *, include_masks=False, include_sky=False):
        """
        Load a single SDSS spectrum from FITS.

        Returns:
            loglam, flux and ivar arrays, followed by requested masks and SKY.
        """
        with fits.open(fits_path) as hdul:
            data = hdul[1].data
            loglam = data['LOGLAM']
            flux = data['FLUX'] #* 1e-17  # Convert SDSS units
            ivar = data['IVAR'] #/ 1e-34
            columns = (loglam, flux, ivar)
            if include_masks:
                columns += tuple(data[name] if name in data.names else None for name in ("AND_MASK", "OR_MASK"))
            if include_sky:
                columns += (data["SKY"] if "SKY" in data.names else None,)
        # FITS numeric columns may have non-native byte order. Some SciPy
        # routines require native arrays even when the floating precision matches.
        return tuple(None if col is None else np.asarray(col, dtype=col.dtype.newbyteorder("="))
                     for col in columns)

    def _visit_bridge(self, name):
        plans = getattr(self, "hdelta_plan", None)
        return (("off",), "") if plans is None else plans.get(name, (None, ""))

    def process_spectrum(self, fits_path: Path, *, recovery=None, bridge=None):
        """Fit a visit with the bridge deferred, or with an explicitly supplied plan."""
        plan, _ = self._visit_bridge(Path(fits_path).stem)
        # Direct scientific replays can supply a bridge through the context.
        override = HDELTA_BRIDGE_PLAN.get()
        token = HDELTA_BRIDGE_PLAN.set(plan if override is None else override)
        try:
            return self._fit_spectrum(fits_path, recovery=recovery, bridge=bridge)
        finally:
            HDELTA_BRIDGE_PLAN.reset(token)

    def _fit_spectrum(self, fits_path: Path, *, recovery=None, bridge=None):
        """
        Normalise one visit on its native grid; see the module docstring.

        Returns LOGLAM and normalised flux, inverse variance and continuum.
        ``recovery`` receives the JSON-serialisable record of any edge mask,
        partial fit or unsplit flux step; ``bridge`` the Hδ bridge record of
        the fit that produced the returned continuum.
        """
        raw = self.load_spectrum(fits_path, include_masks=self.retry_with_and_mask,
                                 include_sky=self.retry_with_and_mask)
        loglam = raw[0]
        wave = 10 ** loglam
        start = np.searchsorted(wave, MIN_WAVELENGTH)
        wave = wave[start:]
        raw = tuple(values[start:] if values is not None else None for values in raw)
        flux, ivar = raw[1:3]
        mask = support(wave, flux, ivar)

        if np.count_nonzero(mask) < 10:
            raise RuntimeError(f"Too few valid points above {MIN_WAVELENGTH:g} Å in {fits_path.name}")

        full, split = {}, {}
        chosen = full
        if not self.retry_with_and_mask:
            fit = normalise_spectrum(wave, flux, ivar, base_mask=mask)
            full.update(fit[3].get("hdelta_bridge", {}))
            fit = fit[:3]
        else:
            try:
                fit = _guarded_fit(wave, *raw[1:5], mask, fits_path, sky=raw[5], recovery=recovery, bridge=full)
            except InvalidContinuumError as full_failure:
                try:
                    fit = self._recover_partial(fits_path, raw, wave, mask, recovery, str(full_failure),
                                                bridge=split)[1:]
                    chosen = split
                except InvalidContinuumError as partial_failure:
                    raise InvalidContinuumError(f"{full_failure}; partial fit: {partial_failure}") from full_failure
            else:
                weighted = np.where(fit[1] > 0, ivar, 0.)
                if likely_flux_step(wave, flux, weighted, fit[0]):
                    try:
                        fit = self._recover_partial(
                            fits_path, raw, wave, mask, recovery, "confirmed steps after full fit", candidate=fit,
                            bridge=split,
                        )[1:]
                        if split.get("_split"):
                            chosen = split
                    except InvalidContinuumError as error:
                        # The full fit passed every check; keep it rather than lose the visit.
                        if recovery is not None:
                            recovery["unsplit_steps"] = str(error)
        if bridge is not None:
            bridge.clear()
            bridge.update({key: value for key, value in chosen.items() if key != "_split"})

        if start:
            fit = tuple(np.pad(values, (start, 0), constant_values=fill)
                        for values, fill in zip(fit, (np.nan, 0., np.nan)))
        return loglam, *fit

    @staticmethod
    def _fit_repeat_continua(raw, references):
        """Fit selected raw repeats on demand and match them to the target grid."""
        curves = []
        for path, _, reference, _, _ in references:
            wave = 10 ** reference[0]
            start = wave.searchsorted(MIN_WAVELENGTH)
            wave = wave[start:]
            repeat = tuple(v[start:] if v is not None else None for v in reference)
            _, flux, ivar, and_mask, or_mask, sky = repeat
            good = support(wave, flux, ivar)
            if good.sum() < MIN_SPAN_PIXELS:
                continue
            try:
                normalised, weight, continuum = _guarded_fit(wave, flux, ivar, and_mask, or_mask, good,
                                                            path, sky=sky)
            except InvalidContinuumError:
                continue
            use = weight > 0
            if or_mask is not None and np.any(use & _flagged_raw_spikes(flux, ivar, good, or_mask)):
                continue
            _, target_pixels, repeat_pixels = np.intersect1d(raw[0], repeat[0], assume_unique=True,
                                                            return_indices=True)
            base = np.full(len(raw[0]), np.nan)
            anchors = np.zeros(len(base), dtype=bool)
            base[target_pixels] = np.where(use[repeat_pixels], continuum[repeat_pixels], np.nan)
            anchors[target_pixels] = use[repeat_pixels] & (abs(normalised[repeat_pixels] - 1) < .15)
            curves.append((base, anchors, *log_flux_ratio(raw, repeat)))
        return curves

    def _recover_partial(self, path, raw, wave, mask, recovery, full_failure, *, candidate=None, bridge=None):
        limits = signal_span(wave, raw[1], raw[2])
        if limits is None:
            if candidate is not None:
                return raw[0], *candidate
            raise InvalidContinuumError("no wavelength range with sufficient signal")
        try:
            load_reference = partial(self.load_spectrum, include_masks=True, include_sky=True)
            references = self.repeat_index.select(path, raw, limits, load_reference)
        except OSError as error:
            _log(f"Could not read the repeat cache for {path.name}: {error}")
            references = []
        repeats = [reference[2] for reference in references]
        # After an accepted full fit, confirm only where the step screen looks
        # (>= MIN_STEP_WAVE); blue flux and Balmer lines are not screened.
        floor = MIN_STEP_WAVE if candidate is not None else -np.inf
        search = (max(limits[0], floor), limits[1])
        jumps = confirmed_jumps(raw, repeats, search) if search[0] < search[1] else []
        if repeats:
            measured_wave = wave[mask]
            extent = (float(2 * np.floor(measured_wave[0] / 2)), float(2 * np.ceil(measured_wave[-1] / 2)))
            wide = (max(extent[0], floor), extent[1])
            if wide != search and wide[0] < wide[1]:
                jumps = list(set(jumps + confirmed_jumps(raw, repeats, wide)))
            jumps.extend(measured_boundary_jumps(raw, repeats, extent[1], jumps))
            jumps = _outside_protected_lines(jumps)
            if jumps:
                limits = extent
                jumps.sort(key=lambda jump: (jump.lower, jump.upper, jump.centre, jump.method))
        if not jumps and candidate is not None:
            return raw[0], *candidate
        if not jumps and np.all((wave >= limits[0]) & (wave <= limits[1])):
            raise InvalidContinuumError("usable range matches the failed full fit")

        flux = np.full(len(wave), np.nan)
        ivar = np.zeros(len(wave))
        continuum = np.full(len(wave), np.nan)
        retained, rejected, repeat_fitted, segment_edges, trimmed = [], [], [], [], []
        # The Hδ bridge record comes from the first retained span in which the bridge had support.
        if bridge is not None:
            bridge.clear()
            bridge["_split"] = True
        repeat_curves = None
        sky = raw[5] if len(raw) > 5 else None
        pixel_masks = raw_pixel_masks(raw[1], raw[2], mask, raw[4], sky)
        outside_jumps = np.ones(len(wave), dtype=bool)
        for jump in jumps:
            outside_jumps &= (wave < jump.lower) | (wave > jump.upper)
        for lo, hi in spans_between_jumps(limits, jumps):
            pixels = np.flatnonzero(outside_jumps & (wave >= lo) & (wave <= hi))
            valid = mask[pixels]
            if valid.sum() < MIN_SPAN_PIXELS:
                short = pixels[valid & ~pixel_masks[1][pixels]]
                if jumps and lo >= MIN_STEP_WAVE and len(short) >= MIN_SHORT_PIXELS:
                    if repeat_curves is None:
                        repeat_curves = self._fit_repeat_continua(raw, references)
                    curve, reason = fit_short_span(wave, short, repeat_curves)
                    if curve is not None:
                        continuum[short] = curve
                        flux[short] = raw[1][short] / curve
                        ivar[short] = raw[2][short] * curve**2
                        extent = [float(wave[short[0]]), float(wave[short[-1]])]
                        retained.append(extent)
                        repeat_fitted.append(extent)
                        continue
                else:
                    reason = f"fewer than {MIN_SPAN_PIXELS} weighted pixels"
                rejected.append([lo, hi, reason])
                continue
            arrays = [values[pixels] if values is not None else None for values in raw[1:5]]
            part_masks = tuple(values[pixels] for values in pixel_masks)
            edge_report, span_bridge = {}, {}
            try:
                values = _guarded_fit(wave[pixels], *arrays, valid, path, segmented=bool(jumps),
                                      pixel_masks=part_masks, recovery=edge_report, bridge=span_bridge)
            except InvalidContinuumError as error:
                # Retry once on the span's own signal-bearing range, as for a
                # whole visit, so faint ends do not discard a measured span.
                trim = signal_span(wave[pixels], raw[1][pixels], raw[2][pixels])
                inside = (np.zeros(len(pixels), bool) if trim is None
                          else (wave[pixels] >= trim[0]) & (wave[pixels] <= trim[1]))
                if inside.all() or mask[pixels[inside]].sum() < MIN_SPAN_PIXELS:
                    rejected.append([lo, hi, str(error)])
                    continue
                pixels, valid = pixels[inside], valid[inside]
                arrays = [values[pixels] if values is not None else None for values in raw[1:5]]
                part_masks = tuple(values[pixels] for values in pixel_masks)
                edge_report = {}
                try:
                    values = _guarded_fit(wave[pixels], *arrays, valid, path, segmented=bool(jumps),
                                          pixel_masks=part_masks, recovery=edge_report, bridge=span_bridge)
                except InvalidContinuumError as retry:
                    rejected.append([lo, hi, f"{error}; signal range {trim} Å: {retry}"])
                    continue
                trimmed.append([lo, hi, *trim])
            fitted = values[1] > 0
            raw_flux, raw_ivar, _, flags = arrays
            if flags is not None:
                remaining = fitted & _flagged_raw_spikes(raw_flux, raw_ivar, valid, flags)
                if np.any(remaining):
                    rejected.append([lo, hi, f"{int(remaining.sum())} residual flagged raw spikes"])
                    continue
            pixels = pixels[fitted]
            if not len(pixels):
                rejected.append([lo, hi, "no weighted output pixels"])
                continue
            for array, value in zip((flux, ivar, continuum), values):
                array[pixels] = value[fitted]
            retained.append([float(wave[pixels[0]]), float(wave[pixels[-1]])])
            if bridge is not None and span_bridge.get("support") and not bridge.get("support"):
                bridge.update(span_bridge)
            if edge_report:
                segment_edges.append(edge_report)

        if not retained:
            raise InvalidContinuumError(f"no usable fit in {limits} Å: {rejected}")
        if candidate is not None:
            kept = np.count_nonzero(candidate[1][outside_jumps] > 0)
            if np.count_nonzero(ivar > 0) < MIN_SPLIT_RETENTION * kept:
                raise InvalidContinuumError(
                    f"split keeps {np.count_nonzero(ivar > 0)} of {kept} weighted pixels outside "
                    f"{len(jumps)} confirmed steps; rejected spans: {rejected}")
        details = dict(full_failure=full_failure, selected_range_A=limits,
                       retained_ranges_A=retained, rejected_ranges=rejected,
                       repeat_fitted_ranges_A=repeat_fitted, trimmed_spans_A=trimmed,
                       jumps=[asdict(jump) for jump in jumps],
                       repeat_visits=[dict(path=str(p), mjd=date, median_pixel_snr=snr, shared_pixels=n)
                                      for p, date, _, snr, n in references])
        if recovery is not None:
            recovery.pop("unfitted_edge_pixels", None)
            recovery.pop("unfitted_edge_ranges_A", None)
            if segment_edges:
                details["segment_edge_masks"] = segment_edges
            recovery.update(details)
        _log(f"Recovered partial spectrum {path.name}; retained {np.count_nonzero(ivar)} weighted pixels"
             f" across {retained} Å using {len(references)} repeats")
        return raw[0], flux, ivar, continuum

    def process_field(self, field_dir: Path,
                      existing_spectra=None,
                      show_progress: bool = True) -> pd.DataFrame:
        """
        Process all spectra in one field directory and save to HDF5.

        Returns registry rows for newly processed spectra. A spectrum already
        in the field's HDF5 file but not in the registry (left by an
        interrupted run) is registered from its saved attributes if its group
        is complete, and refitted otherwise. An unreadable field file is moved
        aside and the field refitted.
        """
        field_name = field_dir.name
        output_file = self.output_dir / f"{field_name}.h5"
        existing_spectra = existing_spectra or set()
        new_rows = []

        # Open HDF5 file for incremental updates
        with _open_field_file(output_file) as h5f:
            fits_files = sorted(field_dir.glob("*.fits"))

            iterator = fits_files
            if show_progress:
                iterator = tqdm(fits_files, desc=f"Field {field_name}")

            for fits_path in iterator:
                spec_name = fits_path.stem

                # Skip if already represented in the global registry snapshot.
                if spec_name in existing_spectra:
                    continue

                # Saved by an earlier run but not registered: register it if complete.
                if spec_name in h5f:
                    row = _registry_row_from_group(h5f, spec_name, field_name, output_file.name)
                    if row is not None:
                        new_rows.append(row)
                        continue
                    del h5f[spec_name]
                    _log(f"Removed incomplete {spec_name} from {output_file.name}; refitting it")

                try:
                    recovery, bridge = {}, {}
                    plan, flag = self._visit_bridge(spec_name)
                    # The store always uses its configured plan, even inside a scientific replay.
                    token = HDELTA_BRIDGE_PLAN.set(plan)
                    try:
                        loglam, flux, ivar, continuum = self.process_spectrum(fits_path, recovery=recovery,
                                                                              bridge=bridge)
                    finally:
                        HDELTA_BRIDGE_PLAN.reset(token)
                    bridge.update(plan="visit" if plan is None else plan[0], flag=flag)
                    status, attrs = "full", {"original_file": str(fits_path)}
                    if "retained_ranges_A" in recovery:
                        status = "partial"
                        attrs["partial_normalisation"] = json.dumps(recovery, allow_nan=False)
                    elif recovery:
                        if "unfitted_edge_pixels" in recovery:
                            status = "full_edge_masked"
                        attrs["normalisation_notes"] = json.dumps(recovery, allow_nan=False)
                    attrs["hdelta_bridge"] = json.dumps(_json_safe(bridge), allow_nan=False)
                    grp = h5f.create_group(spec_name)
                    grp.create_dataset("LOGLAM", data=loglam, compression="gzip", compression_opts=6)
                    grp.create_dataset("FLUX", data=flux, compression="gzip", compression_opts=6)
                    grp.create_dataset("IVAR", data=ivar, compression="gzip", compression_opts=6)
                    grp.create_dataset("CONTINUUM", data=continuum, compression="gzip", compression_opts=6)
                    grp.attrs.update(attrs)
                    # Written last: a group with processed_time is complete.
                    grp.attrs["processed_time"] = time.time()
                    h5f.flush()

                    new_rows.append({
                        "field": field_name,
                        "spectrum_name": spec_name,
                        "processed_time": grp.attrs["processed_time"],
                        "h5_file": output_file.name,
                        "status": status,
                        "hdelta_bridge": bridge["plan"],
                        "hdelta_flag": flag,
                    })

                except Exception as e:
                    if spec_name in h5f:
                        del h5f[spec_name]
                    with self._failure_lock:
                        self.failures.append({"field": field_name, "spectrum_name": spec_name,
                                              "processed_time": time.time(),
                                              "error": f"{type(e).__name__}: {e}"})
                    _log(f"Failed to process {fits_path}: {e}")

        return pd.DataFrame(new_rows, columns=REGISTRY_COLUMNS)

    def process_all_fields(self, max_workers: int = 1):
        """
        Process all field directories under input_dir.

        With max_workers > 1 the fields run in that many separate processes.
        They are forked, so each inherits the repeat-visit index; the index is
        built first unless it was filled. After each field, its registry rows
        and failures are written to registry_parts/, so an interrupted run
        loses at most the fields in progress (see main's --resume).
        """
        field_dirs = sorted([d for d in self.input_dir.iterdir() if d.is_dir()])
        total_fields = len(field_dirs)
        print(f"Found {total_fields} fields")
        print(f"Fields scheduled for processing: {total_fields}")

        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")

        registry_updates = []
        existing_lookup = self._existing_registry_lookup()
        completed_fields = 0
        failed_fields = 0
        broken = None
        self.parts_dir.mkdir(exist_ok=True)

        def finish(field_name, updates, failures):
            nonlocal completed_fields
            self._write_part(field_name, updates, failures)
            completed_fields += 1
            if not updates.empty:
                registry_updates.append(updates)
            _log(f"Completed field {field_name}: {len(updates)} new spectra")

        if max_workers == 1:
            for field_dir in field_dirs:
                field_name = field_dir.name
                start = len(self.failures)
                try:
                    updates = self.process_field(
                        field_dir,
                        existing_spectra=existing_lookup.get(field_name, set()),
                        show_progress=True,
                    )
                except Exception as e:
                    failed_fields += 1
                    _log(f"Failed field {field_name}: {e}")
                    continue
                finish(field_name, updates, self.failures[start:])
        else:
            print(f"Processing fields in parallel with {max_workers} worker processes")
            self.repeat_index.build()
            _WORKER["processor"] = self
            context = multiprocessing.get_context("fork")
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=context) as executor:
                future_to_field = {
                    executor.submit(_field_task, str(field_dir), existing_lookup.get(field_dir.name, set())):
                        field_dir.name
                    for field_dir in field_dirs
                }

                for future in concurrent.futures.as_completed(future_to_field):
                    field_name = future_to_field[future]
                    try:
                        updates, failures = future.result()
                    except BrokenProcessPool as e:
                        broken = e
                        _log(f"A worker process died ({e}); saving the fields completed so far")
                        break
                    except Exception as e:
                        failed_fields += 1
                        _log(f"Failed field {field_name}: {e}")
                        continue
                    self.failures.extend(failures)
                    finish(field_name, updates, failures)
            _WORKER.clear()

        if registry_updates:
            self.registry = pd.concat([self.registry, *registry_updates], ignore_index=True)
            self.registry = self.registry.drop_duplicates(
                subset=["field", "spectrum_name"],
                keep="last",
            ).reset_index(drop=True)

        self.save_registry()
        print("\nProcessing summary:")
        print(f"Fields scheduled: {total_fields}")
        print(f"Fields completed: {completed_fields}")
        print(f"Fields failed: {failed_fields}")
        print(f"Registry entries: {len(self.registry):,}")
        print("Registry head:")
        print(self.registry.head())
        if broken is not None:
            raise RuntimeError("a worker process died; rerun with --resume to finish the remaining fields") from broken

    def _write_part(self, field_name, updates, failures):
        """Record one finished field's registry rows and failures, merged with any earlier part."""
        path = self.parts_dir / f"{field_name}.registry.parquet"
        rows = updates if not updates.empty else pd.DataFrame(columns=REGISTRY_COLUMNS)
        if path.exists():
            rows = pd.concat([pd.read_parquet(path), rows], ignore_index=True).drop_duplicates(
                subset=["field", "spectrum_name"], keep="last")
        _write_parquet(rows, path)
        if failures:
            path = self.parts_dir / f"{field_name}.failures.parquet"
            frame = pd.DataFrame(failures)
            if path.exists():
                frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
            _write_parquet(frame, path)


def _code_checksums():
    """SHA-256 of this script and of the boss_* modules it uses."""
    files = [Path(__file__)] + sorted(Path(module.__file__) for name, module in sys.modules.items()
                                      if name.startswith(__package__ + ".boss_") and getattr(module, "__file__", None))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def _read_repeat_list(path):
    """Cached FITS paths from a CSV with a cache_path column, or from a text file with one per line."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=["cache_path"])["cache_path"].dropna().astype(str).tolist()
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input-dir", required=True, help="raw cache or field-organised view of it")
    parser.add_argument("--output-dir", required=True, help="new directory for HDF5 files and registries")
    parser.add_argument("--reference-dir", help="raw cache for repeat visits (default: input dir)")
    parser.add_argument("--workers", type=int, required=True, help="worker processes (1: run in this process)")
    parser.add_argument("--repeat-list",
                        help="cached FITS files to index for repeat visits, instead of listing the reference dir: "
                             "a CSV with a cache_path column (such as a download report) or one path per line")
    parser.add_argument("--hdelta-plan",
                        help="pass 2 of the per-star Hδ bridge: plan file written by boss_hdelta_star.py")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run in its output directory (same input, reference dir "
                             "and code, checked against its run_config.json)")
    args = parser.parse_args()
    output = Path(args.output_dir)
    config = {
        "input_dir": str(Path(args.input_dir).resolve()),
        "reference_dir": str(Path(args.reference_dir or args.input_dir).resolve()),
        "repeat_list": str(Path(args.repeat_list).resolve()) if args.repeat_list else None,
        "code_sha256": None,
        "hdelta_plan": None,
        "hdelta_stage": "legacy_refit" if args.hdelta_plan else "single_fit",
    }
    if args.hdelta_plan:
        plan_path = Path(args.hdelta_plan).resolve()
        config["hdelta_plan"] = {"path": str(plan_path),
                                 "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest()}
    config_file = output / "run_config.json"
    resuming = output.exists() and any(output.iterdir())
    if resuming and not args.resume:
        parser.error(f"{output} exists and is not empty; choose a new output directory or pass --resume")
    if resuming and not config_file.exists():
        parser.error(f"{output} has no run_config.json from this script; it cannot be resumed")
    processor = SDSSSpectraProcessor(input_dir=args.input_dir, output_dir=args.output_dir,
                                     reference_dir=args.reference_dir,
                                     hdelta_plan=read_hdelta_plan(args.hdelta_plan) if args.hdelta_plan else None)
    config["code_sha256"] = _code_checksums()
    if resuming:
        previous = json.loads(config_file.read_text())
        for key in ("input_dir", "reference_dir", "repeat_list", "code_sha256", "hdelta_plan", "hdelta_stage"):
            if previous.get(key) != config[key]:
                parser.error(f"cannot resume {output}: {key} differs from its run_config.json")
        print(f"Resuming {output}: {len(processor.registry):,} spectra already registered")
    else:
        config.update(workers=args.workers, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        config_file.write_text(json.dumps(config, indent=2))
    if args.repeat_list:
        processor.repeat_index.fill(_read_repeat_list(args.repeat_list))
    start = time.time()
    processor.process_all_fields(max_workers=args.workers)
    print(f"\nRegistry saved at {processor.registry_file}")
    print(f"Registry length: {len(processor.registry):,}; failures this run: {len(processor.failures):,}; "
          f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
