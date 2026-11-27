"""Recognise raw artefacts before continuum fitting."""

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label, maximum_filter1d, median_filter


def flagged_raw_spikes(flux, ivar, good, flags):
    """Identify large SDSS-flagged excursions relative to the local readings."""
    flagged = good & (flags != 0) if flags is not None else np.zeros_like(good)
    if not flagged.any():
        return flagged
    pixels = np.flatnonzero(good)
    filled = np.interp(np.arange(len(flux)), pixels, flux[pixels])
    local = median_filter(filled, size=101, mode="nearest")
    scatter = 1.4826 * median_filter(abs(filled - local), size=101, mode="nearest")
    deviation = abs(flux[flagged] - local[flagged])
    result = np.zeros_like(good)
    result[flagged] = ((deviation > 6 * np.maximum(abs(local[flagged]), scatter[flagged]))
                       & (deviation * np.sqrt(ivar[flagged]) > 10))
    return result


def extreme_pixels(flux, ivar, good):
    """Screen large excursions from the fit and mask grossly negative flux."""

    def local_median(values):
        return pd.Series(values).rolling(101, center=True, min_periods=10).median().to_numpy()

    measured = np.where(good, flux, np.nan)
    level = local_median(measured)
    scatter = 1.4826 * local_median(abs(measured - level))
    noise = np.full(len(ivar), np.nan)
    noise[good] = 1 / np.sqrt(ivar[good])
    scale = np.maximum.reduce([abs(level), scatter, local_median(noise)])
    extreme = good & (abs(measured - level) > 10 * scale)
    negative = extreme & (measured < -10 * scale)
    near_negative = maximum_filter1d(negative, size=11, mode="constant")
    return extreme, negative | (extreme & (measured > level) & near_negative)


def sky_ramps(flux, ivar, sky, good):
    """Detect sustained ramps cancelled by the recorded sky term."""
    mask = np.zeros_like(good)
    for (run,) in find_objects(label(good & np.isfinite(sky) & (sky < 0))[0]):
        f, s = flux[run], sky[run]
        if len(f) < 5 or np.count_nonzero(-s * np.sqrt(ivar[run]) > 5) < 5:
            continue
        if np.ptp(f) <= 10 * np.median(1 / np.sqrt(ivar[run])) or np.ptp(s) == 0:
            continue
        if np.ptp(f + s) < .2 * np.ptp(f) and np.corrcoef(f, s)[0, 1] < -.95:
            mask[run] = True
    return mask


def sky_cancellation(flux, ivar, sky, good, flagged):
    """Mask a short run of either sign when its sky evidence includes a flagged outlier."""
    mask = np.zeros_like(good)
    if not flagged.any():
        return mask
    measured = good & np.isfinite(sky)
    precision = np.sqrt(ivar[measured])
    flux_here, sky_here = flux[measured], sky[measured]
    consistent = np.zeros_like(good)
    consistent[measured] = (
        (np.signbit(flux_here) != np.signbit(sky_here))
        & (abs(flux_here) * precision > 5)
        & (abs(sky_here) * precision > 5)
        & (abs(flux_here + sky_here) <= .25 * abs(sky_here))
    )
    for sign in (-1, 1):
        groups, _ = label(consistent & (sign * flux > 0))
        mask |= np.isin(groups, groups[flagged & (groups != 0)])
    return mask


def positive_gap_mask(flux, ivar, good, extreme, flagged):
    """Mask a corroborated large positive excursion beside a data gap."""
    result = np.zeros_like(good)
    for (run,) in find_objects(label(extreme & (flux > 0))[0]):
        lo, hi = run.start, run.stop
        neighbours = (ivar[max(0, lo - 2):lo], ivar[hi:hi + 2])
        if not flagged[run].any() or not any(side.size == 2 and np.all(side == 0) for side in neighbours):
            continue
        result[run] = True
        nearby = slice(max(0, lo - 50), hi + 50)
        reference = good[nearby] & ~extreme[nearby]
        if not reference.any():
            continue
        values = flux[nearby][reference]
        level = np.median(values)
        scatter = max(1.4826 * np.median(abs(values - level)), np.median(1 / np.sqrt(ivar[nearby][reference])))
        for i, direction in ((lo - 1, -1), (hi, 1)):
            while 0 <= i < len(flux) and good[i]:
                if abs(flux[i] - level) <= 5 * max(scatter, ivar[i] ** -.5):
                    break
                result[i] = True
                i += direction
    return result


def ringing_pixels(flux, ivar, good, run=3):
    """Mark sawtooth runs whose pixel-to-pixel swings exceed both the errors and the flux.

    A pixel rings when the differences to both neighbours reverse sign and each
    exceeds ten times the combined quoted error and the local median flux. A
    resolved absorption core or emission peak gives one such pixel; extraction
    ringing at a detector edge gives long runs. Only runs of at least ``run``
    consecutive pixels are returned.
    """
    result = np.zeros_like(good)
    pixels = np.flatnonzero(good)
    if len(pixels) < run + 2:
        return result
    f = flux[pixels]
    sigma = 1 / np.sqrt(ivar[pixels])
    level = pd.Series(f).rolling(101, center=True, min_periods=10).median().to_numpy()
    step = np.diff(f)
    limit = np.maximum(10 * np.hypot(sigma[1:], sigma[:-1]), abs(level[1:]))
    big = abs(step) > limit
    zig = np.zeros(len(f), dtype=bool)
    zig[1:-1] = big[:-1] & big[1:] & (np.sign(step[:-1]) != np.sign(step[1:]))
    labels, count = label(zig)
    for index, (part,) in enumerate(find_objects(labels), start=1):
        if part.stop - part.start >= run:
            result[pixels[part.start - 1:part.stop + 1]] = True
    return result


def raw_pixel_masks(flux, ivar, good, flags, sky):
    """Return raw flags, fit exclusions and corroborated output exclusions."""
    flagged = flagged_raw_spikes(flux, ivar, good, flags)
    extreme, corrupt = extreme_pixels(flux, ivar, good)
    corrupt |= ringing_pixels(flux, ivar, good)
    corrupt[flagged] |= flux[flagged] * np.sqrt(ivar[flagged]) < -5
    if sky is not None:
        ramps = sky_ramps(flux, ivar, sky, good)
        corrupt |= ramps | sky_cancellation(flux, ivar, sky, good, flagged)
        corrupt |= positive_gap_mask(flux, ivar, good, extreme & ~ramps, flagged)
    else:
        corrupt |= positive_gap_mask(flux, ivar, good, extreme, flagged)
    return flagged, extreme | corrupt, corrupt
