"""Fit short wavelength spans using a continuum supported by repeat visits."""

import numpy as np
from numpy.polynomial import Polynomial


MIN_SHORT_PIXELS = 20


def _ratio_model(x, values, errors, pixels, degree):
    model = Polynomial.fit(x[pixels], values[pixels], degree, w=1 / errors[pixels], domain=[-1, 1])
    residual = values[pixels] - model(x[pixels])
    centre = np.median(residual)
    scatter = 1.4826 * np.median(abs(residual - centre))
    keep = pixels[abs(residual - centre) <= 3 * np.hypot(errors[pixels], scatter)]
    if len(keep) < 5 or np.ptp(x[keep]) < 1.25:
        return None
    return Polynomial.fit(x[keep], values[keep], degree, w=1 / errors[keep], domain=[-1, 1])


def fit_short_span(wave, pixels, references):
    """Scale each usable repeat continuum and verify the ratio on held-out measurements.

    Repeats lacking coverage or failing the held-out check are skipped. The
    passing curves must agree within 15%; their mean is returned.
    """
    if not references:
        return None, "no usable repeat continuum"
    if len(pixels) < MIN_SHORT_PIXELS:
        return None, f"fewer than {MIN_SHORT_PIXELS} usable measurements"
    w = wave[pixels]
    x = 2 * (w - w[0]) / (w[-1] - w[0]) - 1
    curves, reasons = [], []
    for base, anchors, ratio, noise in references:
        values, errors = ratio[pixels], noise[pixels]
        samples = np.flatnonzero(anchors[pixels] & np.isfinite(values) & np.isfinite(errors) & (errors > 0))
        continuum = base[pixels]
        if len(samples) < 18 or not np.all(np.isfinite(continuum) & (continuum > 0)):
            reasons.append("repeat continuum lacks coverage")
            continue
        for degree in (1, 2):
            proposals = []
            for parity in (0, 1):
                train, held = samples[parity::2], samples[1 - parity::2]
                model = _ratio_model(x, values, errors, train, degree)
                if model is None:
                    break
                residual = abs(values - model(x))
                good = all(np.median(residual[b]) <= max(np.log(1.12), 2 * np.median(errors[b]))
                           for b in np.array_split(held, 3))
                if not good or np.quantile(residual[held], .8) > np.log(1.30):
                    break
                proposals.append(model(x))
            if len(proposals) == 2 and np.max(abs(proposals[1] - proposals[0])) <= np.log(1.15):
                curves.append(continuum * np.exp(np.mean(proposals, axis=0)))
                break
        else:
            reasons.append("smooth ratio failed the held-out check")
    if not curves:
        return None, "; ".join(dict.fromkeys(reasons))
    if len(curves) > 1 and np.max(abs(np.log(curves[0] / curves[1]))) > np.log(1.15):
        return None, "repeat continua disagree by more than 15%"
    return np.mean(curves, axis=0), "held-out ratios agree"
