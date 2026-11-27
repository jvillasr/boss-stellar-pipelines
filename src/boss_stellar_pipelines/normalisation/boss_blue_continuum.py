"""Repair unsupported blue continuum shapes using measured inter-line flux."""

import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter


BLUE_END = 4050.
BLUE_BANDS = [(lo, lo + 25) for lo in range(3600, 3800, 25)] + [
    (3800, 3821), (3858, 3875), (3905, 3924), (3942, 3955),
    (3986, 4000), (4000, 4025), (4025, 4050), (4050, 4075),
]
PROFILE_CENTRE = 3890.1


def smooth_blend(fraction):
    fraction = np.clip(fraction, 0., 1.)
    return fraction**2 * (3 - 2 * fraction)


def _anchors(wave, flux, ivar, measured):
    points = []
    for lo, hi in BLUE_BANDS:
        band = measured & (wave >= lo) & (wave < hi)
        if band.sum() < 5 or np.median(flux[band] * np.sqrt(ivar[band])) < 5:
            continue
        smooth = median_filter(flux[band], size=3, mode="nearest")
        upper = smooth >= np.quantile(smooth, .7)
        level = np.median(smooth[upper])
        if level > 0:
            points.append((np.median(wave[band][upper]), level, np.median(1 / np.sqrt(ivar[band])), lo))
    return np.asarray(points).reshape(-1, 4)


def _local_curve(wave, continuum, measured, points):
    trial = continuum.copy()
    bracketed = np.zeros(len(wave), dtype=bool)
    if not len(points):
        return trial, bracketed
    # Do not bridge a long hole in measured flux or select anchors in line cores.
    for part in np.split(points, np.flatnonzero(np.diff(points[:, 0]) > 78) + 1):
        if len(part) < 2:
            continue
        first_group = part[0, 0] == points[0, 0]
        x, y, noise, _ = part.T
        difference = abs(y - np.interp(x, wave, continuum))
        strength = np.clip(difference / np.maximum(.05 * y, 2 * noise) - 1, 0., 1.)
        curve = PchipInterpolator(x, y)
        bands = [(wave >= lo) & (wave <= hi) for lo, hi in zip(x[:-1], x[1:])]
        usable = [measured[band].mean() >= .8 and np.max(np.diff(wave[band & measured]), initial=0) <= 12
                  for band in bands]
        # The repair must rejoin the original continuum wherever it stops: at
        # the red end of the group, at a blue end facing another group and
        # beside every band it does not bridge; otherwise the continuum jumps
        # at that anchor. At the spectrum's blue end it is instead extended.
        strength[-1] = 0.
        if not first_group:
            strength[0] = 0.
        for i, ok in enumerate(usable):
            if not ok:
                strength[[i, i + 1]] = 0.
        for band, ok in zip(bands, usable):
            if not ok:
                continue
            bracketed |= band
            region = band & (wave < BLUE_END)
            lam = wave[region]
            mix = smooth_blend(np.interp(lam, x, strength) * np.clip((BLUE_END - lam) / 50, 0, 1))
            trial[region] = (1 - mix) * continuum[region] + mix * curve(lam)
        if first_group and strength[0] > 0:
            head = wave < x[0]
            mix = smooth_blend(strength[0] * np.clip((BLUE_END - wave[head]) / 50, 0, 1))
            trial[head] = (1 - mix) * continuum[head] + mix * y[0]
    return trial, bracketed


def _upper_agrees(flux, error, continuum):
    if len(flux) < 4:
        return False
    level = np.quantile(flux, .8)
    residual = np.quantile(flux - continuum, .8)
    return level > 0 and abs(residual) <= max(.15 * level, 2 * np.median(error))


def _leading_proposal(wave, flux, ivar, continuum, measured, suspect, bins, fold, edge_points):
    first = wave[measured][0]
    start = bins[measured][0]
    stop = start
    bad_bins = set(bins[suspect])
    while stop in bad_bins:
        stop += 25
    if stop == start:
        return None
    windows = np.arange(start, stop + 50, 25)
    points = [p[np.isin(p[:, 3], windows)] for p in edge_points]
    if any(not np.array_equal(p[:, 3], windows) or p[0, 0] - first > 12.5 for p in points):
        return None
    join = max(p[-2, 0] for p in points)
    end = min(p[-1, 0] for p in points)
    if end <= join:
        return None
    region = (wave >= first) & (wave < end)
    if np.max(np.diff(wave[region & measured]), initial=0) > 12:
        return None
    if np.any(suspect & measured & region & (wave > join)):
        return None
    blend = smooth_blend((wave[region] - join) / (end - join))
    proposals = []
    for parity, p in enumerate(points):
        x, y = p[:, :2].T
        lam = wave[region]
        curve = np.interp(lam, x, y)
        head = lam < x[0]
        curve[head] = y[0] + (lam[head] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
        proposal = continuum.copy()
        proposal[region] = (1 - blend) * curve + blend * continuum[region]
        held = measured & (fold != parity)
        boxes = [(lo, lo + 25) for lo in windows[:-1]] + [(join, end), (first, x[0])]
        for lo, hi in boxes:
            band = held & (wave >= lo) & (wave < hi)
            if not _upper_agrees(flux[band], 1 / np.sqrt(ivar[band]), proposal[band]):
                return None
        proposals.append(proposal[region])
    return region, np.mean(proposals, axis=0)


def _sideband_proposal(wave, flux, ivar, original, continuum, measured, suspect, fold):
    start = wave[measured & ~suspect]
    if not len(start):
        return None
    start = start[0]
    bands = [(lo, hi) for lo, hi in BLUE_BANDS if hi > start and hi <= BLUE_END]
    if len(bands) < 6:
        return None
    models, first_anchors = [], []
    for parity in (0, 1):
        anchors = []
        for lo, hi in bands:
            fit = measured & (fold == parity) & (wave >= max(lo, start)) & (wave < hi)
            count = fit.sum()
            if count < 5:
                return None
            smooth = median_filter(flux[fit], size=3, mode="nearest")
            x = np.median(wave[fit][smooth >= np.median(smooth)])
            anchors.append((x, np.quantile(smooth, .7), np.sqrt(count) / np.median(1 / np.sqrt(ivar[fit]))))
        x, y, weights = np.asarray(anchors).T
        models.append(Polynomial.fit(x, y, 3, w=weights))
        first_anchors.append(x[0])
    left = max(first_anchors)
    join, end = bands[-1]
    if not start < left < join:
        return None
    region = (wave >= start) & (wave < end)
    lam = wave[region]
    blend = smooth_blend(np.minimum((lam - start) / (left - start), (end - lam) / (end - join)))
    baseline = np.where(suspect & (wave >= left) & (wave < join), original, continuum)
    proposals = []
    for parity, model in enumerate(models):
        trial = baseline.copy()
        trial[region] += blend * (model(lam) - trial[region])
        held = measured & region & (fold != parity)
        for lo, hi in bands:
            band = held & (wave >= lo) & (wave < hi)
            if not _upper_agrees(flux[band], 1 / np.sqrt(ivar[band]), trial[band]):
                return None
        proposals.append(trial[region])
    return region, np.mean(proposals, axis=0)


def repair_blue_continuum(wave, flux, ivar, continuum, measured):
    """Revise the continuum below 4075 Å where local measurements support a better fit.

    Anchors are the upper flux levels of 25 Å inter-line bands (pixel S/N >= 5)
    from even pixels. Where they disagree with the input continuum by more than
    max(5%, 2 sigma), a monotone curve through them replaces it, tapering back
    to the input at the ends of each anchor group and towards 4050 Å. Bands
    whose odd pixels disagree with the input are then tested with a leading-
    edge or 3890 Å sideband proposal, accepted only if both pixel halves agree.
    """
    size = np.searchsorted(wave, 4075.)
    if size == 0 or not measured[:size].any():
        return continuum
    wave, flux, ivar, base, measured = (v[:size] for v in (wave, flux, ivar, continuum, measured))
    fold = np.arange(size) % 2
    even = _anchors(wave, flux, ivar, measured & (fold == 0))
    blue, bracketed = _local_curve(wave, base, measured, even)
    # These windows select fits to try. Low line flux alone does not remove pixels.
    bins = (wave // 25).astype(int) * 25
    suspect = np.zeros_like(measured)
    for lo in np.unique(bins[measured & (wave < BLUE_END) & ~bracketed]):
        box = measured & (bins == lo)
        check = box & (fold == 1)
        if not _upper_agrees(flux[check], 1 / np.sqrt(ivar[check]), base[check]):
            suspect |= box & ~bracketed
    if suspect.any():
        odd = _anchors(wave, flux, ivar, measured & (fold == 1))
        proposal = _leading_proposal(wave, flux, ivar, blue, measured, suspect, bins, fold, (even, odd))
        if proposal is None and np.any(suspect & (abs(wave - PROFILE_CENTRE) <= 12)):
            proposal = _sideband_proposal(wave, flux, ivar, base, blue, measured, suspect, fold)
        if proposal is not None:
            region, values = proposal
            if np.all(np.isfinite(values) & (values > 0)):
                blue[region] = values
    result = continuum.copy()
    result[:size] = blue
    return result
