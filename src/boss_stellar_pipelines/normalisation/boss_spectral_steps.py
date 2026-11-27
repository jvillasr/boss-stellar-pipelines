"""Screen for persistent flux steps and confirm them against different visits."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from boss_stellar_pipelines.normalisation.boss_continuum_recovery import Jump, MIN_PIXEL_SNR, support


MIN_STEP_WAVE = 4500.
FLANK_WIDTHS = (24., 40., 55., 75.)
MIN_CHANGE = np.log(1.15)
MIN_DIRECT_CHANGE = np.log(1.10)


def likely_flux_step(wave, flux, ivar, normalised):
    """Screen the optical and red measurements before loading any repeat."""
    measured = (support(wave, flux, ivar) & (wave >= MIN_STEP_WAVE) & np.isfinite(normalised)
                & (flux > 0) & (normalised > 0))
    pixels = np.flatnonzero(measured)
    width = 5
    far = 4 * width
    if len(pixels) < 2 * far:
        return False
    w, f, n = wave[pixels], flux[pixels], normalised[pixels]
    medians = np.median(sliding_window_view(f, width), axis=1)
    norm_medians = np.median(sliding_window_view(n, width), axis=1)
    i = np.arange(far, len(pixels) - far + 1)
    left, right = medians[i - width], medians[i]
    step = right - left
    scale = np.maximum(left, right)
    direction = np.sign(step)
    sustained = (medians[i + width] - medians[i - 2 * width]) * direction
    norm_left, norm_right = norm_medians[i - width], norm_medians[i]
    norm_step = (norm_right - norm_left) * direction
    far_left, far_right = medians[i - far], medians[i + far - width]
    far_norm_left, far_norm_right = norm_medians[i - far], norm_medians[i + far - width]
    # A line core can mimic one edge. Require the change in farther windows too.
    stable = ((abs(far_left - left) <= .55 * abs(step)) & (abs(far_right - right) <= .55 * abs(step))
              & ((far_right - far_left) * direction >= .6 * abs(step))
              & ((far_norm_right - far_norm_left) * direction >= .23 * np.maximum(far_norm_left, far_norm_right)))
    near_left = (f[i - 1] + f[i - 2]) / 2
    near_right = (f[i] + f[i + 1]) / 2
    abrupt = (near_right - near_left) * direction >= .18 * np.maximum(near_left, near_right)
    local = ((w[i - 1] - w[i - 2 * width] <= 50) & (w[i + 2 * width - 1] - w[i] <= 50)
             & (w[i] - w[i - 1] <= 100))
    snr = np.median(sliding_window_view(f * np.sqrt(ivar[pixels]), width), axis=1)
    return bool(np.any(local & abrupt & stable & (abs(step) >= .28 * scale)
                       & (sustained >= .6 * abs(step))
                       & (norm_step >= .25 * np.maximum(norm_left, norm_right))
                       & (snr[i - width] >= MIN_PIXEL_SNR) & (snr[i] >= MIN_PIXEL_SNR)))


def log_flux(raw):
    _, flux, ivar = raw[:3]
    snr = flux * np.sqrt(np.maximum(ivar, 0))
    measured = np.isfinite(snr) & (snr >= MIN_PIXEL_SNR)
    values = np.full(len(flux), np.nan)
    errors = values.copy()
    values[measured] = np.log(flux[measured])
    errors[measured] = 1 / snr[measured]
    return values, errors


def log_flux_ratio(raw, repeat, target=None):
    """Align native samples and propagate the uncertainty of their log ratio."""
    if target is None:
        target = log_flux(raw)
    _, i, j = np.intersect1d(raw[0], repeat[0], assume_unique=True, return_indices=True)
    flux, noise = log_flux(repeat)
    value = np.full(len(raw[0]), np.nan)
    error = value.copy()
    value[i] = target[0][i] - flux[j]
    error[i] = np.hypot(target[1][i], noise[j])
    return value, error


def _fit_flank(wave, values, errors, region, edge, centre, width):
    w = wave[region]
    y = values[region]
    valid = np.isfinite(y)
    if np.count_nonzero(valid) < 6:
        return None
    w, y = w[valid], y[valid]
    if w[-1] - w[0] < .25 * width or np.min(abs(w - edge)) > width / 3:
        return None
    x = w - centre
    left, right = np.triu_indices(len(x), k=1)
    slope = np.median((y[right] - y[left]) / (x[right] - x[left]))
    intercept = np.median(y - slope * x)
    residuals = y - (slope * x + intercept)
    scatter = max(1.4826 * np.median(abs(residuals)), np.median(errors[region][valid]))
    # Include the uncertainty from extending the fitted flanks into a gap.
    leverage = 1 / len(x) + np.mean(x)**2 / np.sum((x - np.mean(x))**2)
    return intercept, 1.2533 * scatter * np.sqrt(leverage)


def _change_across(wave, traces, left, right, width):
    a, b, c, d = np.searchsorted(wave, [left - width, left, right, right + width])
    centre = (left + right) / 2
    jumps, scores = [], []
    for values, errors in traces:
        before = _fit_flank(wave, values, errors, slice(a, b + 1), left, centre, width)
        after = _fit_flank(wave, values, errors, slice(c, d), right, centre, width)
        if before is None or after is None:
            return None
        change = after[0] - before[0]
        jumps.append(change)
        scores.append(abs(change) / np.hypot(before[1], after[1]))
    return np.asarray(jumps), np.asarray(scores)


def _candidate_pairs(wave, flux, measured):
    """Consider gaps and abrupt changes across adjacent measured points."""
    pixels = np.flatnonzero(measured)
    start, end = pixels[:-1], pixels[1:]
    near = np.zeros(len(start), bool)
    size = 4
    if len(pixels) >= 2 * size:
        smoothed = np.median(sliding_window_view(flux[pixels], size), axis=1)
        before, after = smoothed[:-size], smoothed[size:]
        scale = np.maximum(abs(before), abs(after))
        narrow = wave[pixels[2 * size - 1:]] - wave[pixels[:-(2 * size - 1)]] <= 30
        near[size - 1:len(pixels) - size] = (abs(after - before) > .08 * scale) & narrow
    keep = (end > start + 1) | near
    return zip(start[keep], end[keep])


def _direct_changes(wave, traces, left, right):
    first, last = np.searchsorted(wave, [left - 30, right + 30])
    i, j = np.searchsorted(wave, [left, right])
    changes = []
    for values, _ in traces:
        before, after = values[first:i + 1], values[j:last]
        before = before[np.isfinite(before)][-5:]
        after = after[np.isfinite(after)][:5]
        if min(len(before), len(after)) < 3:
            return None
        changes.append(np.median(after) - np.median(before))
    return np.asarray(changes)


def _locate_inside_gap(wave, measured, traces, i, j, sign):
    """Assign a tiny isolated group to a flank if its repeat ratios agree."""
    if j - i - 1 < 2:
        return i, j
    pixels = np.flatnonzero(measured)
    for edge, other, direction in [(i, j, -1), (j, i, 1)]:
        island = [edge]
        while len(island) < 4:
            next_pixel = island[-1] + direction
            if not 0 <= next_pixel < len(wave) or not measured[next_pixel]:
                break
            island.append(next_pixel)
        if len(island) > 3:
            continue
        beyond = direction * (wave - wave[island[-1]])
        opposite = -direction * (wave - wave[other])
        near = pixels[beyond[pixels] > 0]
        sample = wave[max(0, edge - 5):edge + 6]
        if not len(near) or np.min(beyond[near]) <= 2 * np.median(np.diff(sample)):
            continue
        near = near[beyond[near] <= 45]
        far = pixels[(opposite[pixels] >= 0) & (opposite[pixels] <= 45)]
        for values, errors in traces[1:]:
            same, other_values = values[near], values[far]
            same = same[np.isfinite(same)]
            other_values = other_values[np.isfinite(other_values)]
            if min(len(same), len(other_values)) < 5 or not np.all(np.isfinite(values[island])):
                break
            here, there = np.median(same), np.median(other_values)
            if (direction * sign * (there - here) >= 0
                    or not np.all(abs(values[island] - there) <= np.log(1.15) + 2 * errors[island])
                    or not np.all(abs(values[island] - here) > np.log(1.20) + 2 * errors[island])):
                break
        else:
            outside = int(near[np.argmin(beyond[near])])
            return (outside, island[-1]) if direction == -1 else (island[-1], outside)
    return i, j


@dataclass(frozen=True)
class _Boundary:
    left: float
    right: float
    sign: float
    score: float
    direct: float

    @property
    def centre(self):
        return (self.left + self.right) / 2


def measured_boundary_jumps(raw, repeats, upper, existing):
    """Split only where raw flux and repeat ratios agree at two flank widths."""
    if not repeats:
        return []
    wave = (10 ** raw[0]).astype(float)
    flux, ivar = raw[1:3]
    measured = support(wave, flux, ivar) & (wave >= MIN_STEP_WAVE) & (wave <= upper)
    target = log_flux(raw)
    traces = [target, *(log_flux_ratio(raw, repeat, target) for repeat in repeats)]
    hits = []
    for i, j in _candidate_pairs(wave, flux, measured):
        left, right = wave[i], wave[j]
        direct = _direct_changes(wave, traces, left, right)
        if direct is None or np.any(np.sign(direct[0]) * direct < MIN_DIRECT_CHANGE):
            continue
        sign = np.sign(direct[0])
        widths = FLANK_WIDTHS if j > i + 1 else FLANK_WIDTHS[:2]
        scores = []
        for width in widths:
            check = _change_across(wave, traces, left, right, width)
            if check is None or np.any(sign * check[0] < MIN_CHANGE) or np.any(check[1] < 3.):
                scores.clear()
                continue
            scores.append(check[1].min())
            if len(scores) == 2:
                break
        if len(scores) < 2:
            continue
        i, j = _locate_inside_gap(wave, measured, traces, i, j, sign)
        hits.append(_Boundary(wave[i], wave[j], sign, min(scores), abs(direct).min()))
    selected = []
    for hit in sorted(hits, key=lambda h: (-h.direct, -h.score)):
        if not any(abs(hit.centre - p.centre) <= 18 and hit.sign == p.sign for p in selected):
            selected.append(hit)
    return [Jump(h.centre, h.centre, h.centre, "change across measured boundary")
            for h in sorted(selected, key=lambda h: h.centre)
            if not any(j.lower <= h.right and j.upper >= h.left for j in existing)]
