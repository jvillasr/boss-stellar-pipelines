"""Adjust the continuum across broad Balmer absorption using nearby sidebands."""

from contextvars import ContextVar
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter

from boss_stellar_pipelines.normalisation.boss_blue_continuum import smooth_blend


# Inter-line bridge around Hδ (about 3993-4250 Å). The spline often runs below
# the inter-line flux here. It is limited to the Hδ region:
# - bands redward of 4240 Å lie in the Hγ wing of early-B stars;
# - 4198-4214 Å holds He II 4199.8 in O stars.
# It rejoins the input continuum at 4240-4255 Å.
INTERLINE_BANDS = [(4050, 4066), (4150, 4168)]
BRIDGE_LEFT = (3986, 4000)
BRIDGE_RIGHT = (4240, 4255)
USE_INTERLINE_BRIDGE = True
# Noise-aware trigger (adopted 2026-11-21). The bridge raises the continuum
# when the two bands' inter-line excess, after removing its expected noise
# bias, is at least TRIGGER_FLOOR and TRIGGER_SIGMA times its uncertainty; it
# never lowers the continuum, because flux below it in these bands is real
# (Balmer wings in hot stars, metal lines in cool stars). Noise model measured
# from inter-line bands of 962 validation visits: true pixel noise is
# NOISE_SCALE times the BOSS quoted error, with correlation NOISE_RHO between
# neighbouring pixels. On those visits the trigger leaves 3 of 702 measurable
# visits with a significantly low continuum near Hδ and fires on 0.12% of
# noise-only simulations.
NOISE_SCALE = 0.84
NOISE_RHO = 0.40
TRIGGER_SIGMA = 3.
TRIGGER_FLOOR = .02
MIN_BAND_PIXELS = 8
LEVEL_DRAWS = 20000
# Per-star bridge (WS0, 2026-11-25). A per-visit bridge switches on for some
# visits of a star and off for others, and each visit's bridge follows its own
# noisy inter-line flux, so repeat visits disagree. A two-pass run decides the
# bridge once per star and gives every visit of a bridged star the star's
# median anchor ratios (boss_hdelta_star). The processor sets this plan around
# each visit:
# - None: the per-visit rule above (the default and pass 1);
# - ("off",): no bridge;
# - ("shape", (r_left, r_band1, r_band2)): bridge heights are these ratios
#   times the visit's own input continuum at BRIDGE_LEFT and INTERLINE_BANDS;
#   the trigger and the S/N guard are skipped, the pixel-support and
#   positivity guards kept.
HDELTA_BRIDGE_PLAN = ContextVar("HDELTA_BRIDGE_PLAN", default=None)
# Each line has two disjoint pairs of sidebands for independent confirmation.
BALMER_BANDS = [
    (3971.2, ((3905, 3915), (4030, 4043)), ((3916, 3926), (4009, 4019))),  # Hε
    (4341.7, ((4215, 4240), (4425, 4450)), ((4241, 4260), (4395, 4420))),  # Hγ
    (4862.7, ((4775, 4795), (4920, 4940)), ((4750, 4770), (4945, 4965))),  # Hβ
]


def _upper_level(values):
    smooth = median_filter(values, size=3, mode="nearest")
    smooth.sort()
    index, fraction = divmod(.7 * (len(smooth) - 1), 1.)
    index = int(index)
    return smooth[index] + fraction * (smooth[index + 1] - smooth[index])


def _band_pixels(wave, measured, band):
    start = wave.searchsorted(band[0])
    end = wave.searchsorted(band[1], side="right")
    return start + np.flatnonzero(measured[start:end])


@lru_cache(maxsize=None)
def _level_noise(n, correlated):
    """Bias and scatter of ``_upper_level`` for ``n`` pixels of unit noise about 1.

    ``level - 1`` scales with the pixel error, so for errors ``s`` the bias is
    ``bias * s`` and the scatter ``scatter * s``. Neighbouring pixels have
    correlation NOISE_RHO when ``correlated`` (a contiguous band); every other
    pixel (one half of a band) is uncorrelated. Fixed seed, so runs repeat.
    """
    rng = np.random.default_rng(2 * n + bool(correlated))
    z = rng.standard_normal((LEVEL_DRAWS, n + 1))
    if correlated:
        root = np.sqrt(1 - 4 * NOISE_RHO ** 2)
        noise = np.sqrt((1 + root) / 2) * z[:, 1:] + np.sqrt((1 - root) / 2) * z[:, :-1]
    else:
        noise = z[:, 1:]
    smooth = median_filter(noise, size=(1, 3), mode="nearest")
    smooth.sort(axis=1)
    index, fraction = divmod(.7 * (n - 1), 1.)
    index = int(index)
    level = smooth[:, index] + fraction * (smooth[:, index + 1] - smooth[:, index])
    return float(level.mean()), float(level.std())


def _band_noise(ivar, continuum, pixels, correlated):
    """Noise bias and scatter of the band level of flux / continuum at these pixels."""
    error = NOISE_SCALE * np.sqrt(np.mean(1 / (ivar[pixels] * continuum[pixels] ** 2)))
    bias, scatter = _level_noise(len(pixels), correlated)
    return bias * error, scatter * error


def _band_excess(flux, ivar, continuum, pixels, correlated):
    level = _upper_level(flux[pixels] / continuum[pixels])
    bias, scatter = _band_noise(ivar, continuum, pixels, correlated)
    return level - 1 - bias, scatter


def _support(wave, ivar, continuum, measured, fold):
    """Anchor pixels, or None when BRIDGE_LEFT or INTERLINE_BANDS lack pixel support or the bands a positive continuum."""
    bands = [_band_pixels(wave, measured, band) for band in INTERLINE_BANDS]
    if any(np.any(continuum[p] <= 0) for p in bands):
        return None
    left = _band_pixels(wave, measured, BRIDGE_LEFT)
    for p in (left, *bands):
        if len(p) < MIN_BAND_PIXELS or np.any(ivar[p] <= 0) or min(np.sum(fold[p] == 0), np.sum(fold[p] == 1)) < 3:
            return None
    return left, *bands


def _anchor_heights(flux, ivar, continuum, anchors, fold):
    """Noise-corrected inter-line flux level at each anchor (mean of the even and odd pixels)."""
    heights = []
    for p in anchors:
        per_half = []
        for parity in (0, 1):
            q = p[fold[p] == parity]
            bias = _band_noise(ivar, continuum, q, False)[0]
            per_half.append(_upper_level(flux[q]) - bias * np.median(continuum[q]))
        heights.append(np.mean(per_half))
    return heights


def _draw_bridge(wave, continuum, anchors, red, heights):
    """Blend a PCHIP curve through the anchor heights into the continuum, rejoining it at BRIDGE_RIGHT."""
    axis = [np.median(wave[p]) for p in (*anchors, red)]
    height = list(heights) + [np.median(continuum[red])]
    if np.min(height) <= 0:
        return False
    region = slice(wave.searchsorted(axis[0]), wave.searchsorted(axis[-1], side="right"))
    lam = wave[region]
    mix = smooth_blend(np.minimum((lam - axis[0]) / 32, (axis[-1] - lam) / 30))
    continuum[region] = (1 - mix) * continuum[region] + mix * PchipInterpolator(axis, height)(lam)
    return True


def measure_interline(wave, flux, ivar, continuum, measured):
    """What the bridge sees on this input continuum, for the per-star decision (boss_hdelta_star).

    support: the anchors have pixel support and the bands a positive continuum;
    then excess, sigma, even and odd: the noise-corrected inter-line excess of
    INTERLINE_BANDS, its uncertainty and its value in the even and odd pixels
    (fractions; the quantities the per-visit trigger tests). snr_guard: every
    anchor has median pixel S/N of at least 5. geometry: the bridge can be
    built (positive input continuum at every anchor, red anchor, positive
    heights); then ratios: anchor height / median input continuum at
    BRIDGE_LEFT and INTERLINE_BANDS, and ratio_sigma their correlated noise.
    """
    fold = np.arange(len(wave)) % 2
    record = {"support": False, "snr_guard": False, "geometry": False}
    anchors = _support(wave, ivar, continuum, measured, fold)
    if anchors is None:
        return record
    bands = anchors[1:]
    record["support"] = True
    excess, weight = np.array([_band_excess(flux, ivar, continuum, p, True) for p in bands]).T
    weight = weight ** -2.
    record["excess"] = float(np.sum(excess * weight) / np.sum(weight))
    record["sigma"] = float(np.sum(weight) ** -.5)
    for name, parity in (("even", 0), ("odd", 1)):
        halves, scatter = np.array([_band_excess(flux, ivar, continuum, p[fold[p] == parity], False) for p in bands]).T
        scatter = scatter ** -2.
        record[name] = float(np.sum(halves * scatter) / np.sum(scatter))
    record["snr_guard"] = bool(all(np.median(flux[p] * np.sqrt(ivar[p])) >= 5 for p in anchors))
    red = _band_pixels(wave, measured, BRIDGE_RIGHT)
    if any(np.any(continuum[p] <= 0) for p in anchors) or len(red) < 6 or np.median(continuum[red]) <= 0:
        return record
    heights = _anchor_heights(flux, ivar, continuum, anchors, fold)
    if min(heights) <= 0:
        return record
    record["geometry"] = True
    record["ratios"] = [float(h / np.median(continuum[p])) for h, p in zip(heights, anchors)]
    record["ratio_sigma"] = [float(_band_noise(ivar, continuum, p, True)[1]) for p in anchors]
    return record


def _bridge_interline(wave, flux, ivar, continuum, measured, record=None):
    """Raise the continuum around Hδ to the inter-line flux when it is significantly low.

    Under the default plan (HDELTA_BRIDGE_PLAN None): BRIDGE_LEFT and both
    INTERLINE_BANDS need MIN_BAND_PIXELS measured pixels with a median pixel
    S/N of at least 5. The inter-line excess (band level minus 1 minus its
    noise bias, combined over INTERLINE_BANDS with inverse-variance weights)
    must be at least max(TRIGGER_FLOOR, TRIGGER_SIGMA x its uncertainty), and
    positive in both the even and the odd pixels. The curve then runs through
    the noise-corrected levels of the bands (mean of the two halves) and
    rejoins the input continuum at BRIDGE_RIGHT, so nothing redward of it
    changes. Other plans: see HDELTA_BRIDGE_PLAN. ``record``, when given,
    receives measure_interline on the input continuum, the plan and whether
    the bridge was applied.
    """
    plan = HDELTA_BRIDGE_PLAN.get()
    if record is not None:
        record.clear()
        record.update(measure_interline(wave, flux, ivar, continuum, measured),
                      plan="visit" if plan is None else plan[0], applied=False)
    if plan is not None and plan[0] == "off":
        return
    fold = np.arange(len(wave)) % 2
    if plan is not None:
        anchors = _support(wave, ivar, continuum, measured, fold)
        if anchors is None:
            return
        heights = [ratio * np.median(continuum[p]) for ratio, p in zip(plan[1], anchors)]
    else:
        bands = [_band_pixels(wave, measured, band) for band in INTERLINE_BANDS]
        if any(np.any(continuum[p] <= 0) for p in bands):
            return
        left = _band_pixels(wave, measured, BRIDGE_LEFT)
        for p in (left, *bands):
            if (len(p) < MIN_BAND_PIXELS or np.any(ivar[p] <= 0) or np.median(flux[p] * np.sqrt(ivar[p])) < 5
                    or min(np.sum(fold[p] == 0), np.sum(fold[p] == 1)) < 3):
                return
        excess, weight = np.array([_band_excess(flux, ivar, continuum, p, True) for p in bands]).T
        weight = weight ** -2.
        combined, sigma = np.sum(weight * excess) / np.sum(weight), np.sum(weight) ** -.5
        if combined < max(TRIGGER_FLOOR, TRIGGER_SIGMA * sigma):
            return
        for parity in (0, 1):
            halves = np.array([_band_excess(flux, ivar, continuum, p[fold[p] == parity], False) for p in bands])
            if np.sum(halves[:, 0] / halves[:, 1] ** 2) <= 0:
                return
        anchors = (left, *bands)
        heights = None
    red = _band_pixels(wave, measured, BRIDGE_RIGHT)
    if len(red) < 6:
        return
    if heights is None:
        heights = _anchor_heights(flux, ivar, continuum, anchors, fold)
    applied = _draw_bridge(wave, continuum, anchors, red, heights)
    if record is not None:
        record["applied"] = applied


def _sidebands(wave, flux, ivar, measured, bands):
    points = []
    for band in bands:
        p = _band_pixels(wave, measured, band)
        if len(p) < 8 or np.median(flux[p] * np.sqrt(ivar[p])) < 5:
            return None
        points.append((np.median(wave[p]), _upper_level(flux[p])))
    return np.asarray(points).T


def repair_balmer_continuum(wave, flux, ivar, continuum, measured, record=None):
    """Apply a smooth local change when measured sidebands agree on its direction.

    ``record``, when given, receives what the Hδ inter-line bridge measured and did.
    """
    trial = continuum.copy()
    if USE_INTERLINE_BRIDGE:
        _bridge_interline(wave, flux, ivar, trial, measured, record)
    for centre, primary, alternate in BALMER_BANDS:
        core = _band_pixels(wave, measured, (centre - 2, centre + 2))
        if not len(core):
            continue
        x_core, before = np.median(wave[core]), np.median(trial[core])
        points = _sidebands(wave, flux, ivar, measured, primary)
        if points is None or np.min(points[1]) <= 0:
            continue
        estimate = np.interp(x_core, *points)
        direction = 1 - before / estimate
        if abs(direction) <= .05:
            continue
        check = _sidebands(wave, flux, ivar, measured, alternate)
        if check is None or np.min(check[1]) <= 0:
            continue
        confirmation = np.interp(x_core, *check)
        if (np.sign(direction) * (1 - before / confirmation) <= .05
                or abs(estimate - confirmation) >= abs(before - confirmation)):
            continue
        (lo, interior_lo), (interior_hi, hi) = primary
        region = slice(wave.searchsorted(lo), wave.searchsorted(hi))
        lam = wave[region]
        mix = smooth_blend(np.minimum((lam - lo) / (interior_lo - lo), (hi - lam) / (hi - interior_hi)))
        x, y = points
        line = y[0] + (lam - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
        replacement = (1 - mix) * trial[region] + mix * line
        if np.all(replacement > 0):
            trial[region] = replacement
    return trial
