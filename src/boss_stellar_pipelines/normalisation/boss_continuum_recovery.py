"""Find usable coverage and confirmed flux discontinuities in cached BOSS visits."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

from astropy.io import fits
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


MIN_PIXEL_SNR = 5.0
MIN_COVERAGE = 0.7
MIN_SPAN_PIXELS = 100
RAW_STEP_FRACTION = 0.30
RATIO_FLANKS = ((5, 32), (25, 55), (48, 78))


@dataclass(frozen=True)
class Jump:
    centre: float
    lower: float
    upper: float
    method: str


def support(wave, flux, ivar):
    return np.isfinite(wave) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)


def signal_span(wave, flux, ivar):
    """Join signal-bearing 50 Å blocks across up to two weak blocks."""
    valid = support(wave, flux, ivar)
    if not valid.any():
        return None
    edges = np.arange(np.floor(wave[valid][0] / 50) * 50, wave[valid][-1] + 50, 50)
    blocks = np.searchsorted(wave, edges)
    good = []
    for i, (start, stop) in enumerate(zip(blocks[:-1], blocks[1:])):
        keep = valid[start:stop]
        if keep.any() and keep.mean() >= MIN_COVERAGE:
            snr = flux[start:stop][keep] * np.sqrt(ivar[start:stop][keep])
            if np.median(snr) >= MIN_PIXEL_SNR:
                good.append(i)
    if not good:
        return None
    runs = np.split(good, np.flatnonzero(np.diff(good) > 3) + 1)
    best = max(runs, key=lambda run: run[-1] - run[0])
    return float(edges[best[0]]), float(edges[best[-1] + 1])


def visit_identity(path):
    """Verify the star and collect catalogue aliases from the FITS metadata.

    Results are cached per file: each visit of a star checks the same
    candidate repeats, and opening a FITS file costs about 60 ms.
    """
    return _visit_identity(str(path))


@lru_cache(maxsize=16384)
def _visit_identity(path):
    with fits.open(path) as hdul:
        if 'SPALL' not in hdul or not len(hdul['SPALL'].data):
            return None
        row = hdul['SPALL'].data[0]
        if 'SDSS_ID' not in hdul['SPALL'].columns.names or 'MJD' not in hdul['SPALL'].columns.names:
            return None
        sdss_id, mjd = int(row['SDSS_ID']), int(row['MJD'])
        if sdss_id <= 0 or mjd <= 0:
            return None
        aliases = frozenset(str(int(row[name])) for name in ('CATALOGID', 'CATALOGID_V0', 'CATALOGID_V0P5',
                                                               'CATALOGID_V1')
                            if name in hdul['SPALL'].columns.names and int(row[name]) > 0)
    return sdss_id, mjd, aliases


class RepeatIndex:
    """Index cached filenames once, on the first visit that needs repeat visits.

    The first lookup lists every field directory under ``root`` while holding
    a lock; other workers that need repeats wait for it. Listing the full
    cache takes about 10 minutes, so a run can instead ``fill`` the index from
    a list of cached files (for example a download report), or ``build`` it
    once before starting worker processes, which then inherit it.
    """

    def __init__(self, root):
        self.root = Path(root)
        self._files = None
        self._lock = Lock()

    def build(self):
        """List the cache now, if not yet indexed."""
        self._paths(())
        return self

    def fill(self, paths):
        """Index these cached files (``<field>/spec-*.fits`` below ``root``) instead of listing it."""
        files = defaultdict(list)
        for path in map(Path, paths):
            if path.name.startswith('spec-') and path.suffix == '.fits':
                files[path.stem.rsplit('-', 1)[-1]].append((path.parent.name, path.name))
        with self._lock:
            self._files = files
        return self

    def _paths(self, aliases):
        with self._lock:
            if self._files is None:
                files = defaultdict(list)
                for directory in self.root.iterdir():
                    if not directory.is_dir():
                        continue
                    for path in directory.glob('spec-*-*-*.fits'):
                        catalogue_id = path.stem.rsplit('-', 1)[-1]
                        files[catalogue_id].append((directory.name, path.name))
                self._files = files
            lookup = self._files
        return sorted({self.root / field / name for key in aliases for field, name in lookup.get(key, ())})

    def select(self, path, raw, limits, load):
        """Choose up to two distinct nights by signal on the shared usable grid."""
        try:
            identity = visit_identity(path)
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return []
        if identity is None or not identity[2]:
            return []
        sdss_id, mjd, aliases = identity
        wave = 10 ** raw[0]
        in_span = support(wave, raw[1], raw[2]) & (wave >= limits[0]) & (wave <= limits[1])
        minimum = max(MIN_SPAN_PIXELS, MIN_COVERAGE * np.count_nonzero(in_span))
        by_night = {}
        for candidate in self._paths(aliases):
            try:
                metadata = visit_identity(candidate)
                if metadata is None or metadata[0] != sdss_id or metadata[1] == mjd:
                    continue
                reference = load(candidate)
                _, i, j = np.intersect1d(raw[0], reference[0], assume_unique=True, return_indices=True)
                good = in_span[i] & support(reference[0][j], reference[1][j], reference[2][j])
                j = j[good]
                if len(j) < minimum:
                    continue
                snr = float(np.median(reference[1][j] * np.sqrt(reference[2][j])))
                if snr < MIN_PIXEL_SNR:
                    continue
                date = metadata[1]
                rank = (-snr, -len(j), str(candidate))
                if date not in by_night or rank < by_night[date][0]:
                    by_night[date] = (rank, candidate, date, reference, snr, len(j))
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                continue
        return [item[1:] for item in sorted(by_night.values())[:2]]


def side_medians(wave, values, centre, inner, outer):
    starts = np.searchsorted(wave, (centre - outer, centre + inner))
    ends = np.searchsorted(wave, (centre - inner, centre + outer), side='right')
    if np.min(ends - starts) < 5:
        return None
    return np.array([np.median(values[a:b]) for a, b in zip(starts, ends)])


def side_medians_grid(wave, values, centres, inner, outer):
    """``side_medians`` for many centres at once.

    Returns an (n, 2) array with NaN where ``side_medians`` returns None
    (fewer than 5 pixels on a side). Each median is taken as ``np.median``
    takes it (the middle value, or the mean of the two middle values), so the
    results are identical, in the dtype of ``values``.
    """
    values = np.asarray(values)
    out = np.full((len(centres), 2), np.nan,
                  dtype=values.dtype if np.issubdtype(values.dtype, np.floating) else float)
    sides = ((centres - outer, centres - inner), (centres + inner, centres + outer))
    starts = [np.searchsorted(wave, lo) for lo, _ in sides]
    counts = np.stack([np.searchsorted(wave, hi, side='right') - start
                       for (_, hi), start in zip(sides, starts)], axis=1)
    valid = counts.min(axis=1) >= 5
    if not valid.any():
        return out
    for side, start in enumerate(starts):
        first, n = start[valid], counts[valid, side]
        offsets = np.arange(n.max())
        inside = offsets[None, :] < n[:, None]
        window = np.where(inside, values[np.minimum(first[:, None] + offsets[None, :], len(values) - 1)], np.inf)
        has_nan = np.isnan(window).any(axis=1)
        window.sort(axis=1)
        rows, half = np.arange(len(n)), n // 2
        upper, lower = window[rows, half], window[rows, np.maximum(half - 1, 0)]
        median = np.where(n % 2 == 1, upper, (lower + upper) / 2)
        out[valid, side] = np.where(has_nan, np.nan, median)
    return out


def fraction(levels):
    scale = np.max(abs(levels))
    return float((levels[1] - levels[0]) / scale) if scale else 0.0


def _fractions(levels):
    """``fraction`` for each row of an (n, 2) array, as float64 like ``float()``."""
    scale = np.max(abs(levels), axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        change = (levels[:, 1] - levels[:, 0]) / scale
    return np.where(scale != 0, change, 0).astype(np.float64)


def _detrended_rows(inner, outer, index):
    """``detrended`` for each row of (n, 2) arrays, as float64 like ``float()``."""
    distance = np.mean(RATIO_FLANKS[index])
    span = np.mean(RATIO_FLANKS[-1]) - distance
    with np.errstate(invalid='ignore', divide='ignore'):
        levels = inner + (inner - outer) * distance / span
        return ((levels[:, 1] - levels[:, 0]) / np.max(abs(inner), axis=1)).astype(np.float64)


def detrended(inner, outer, index):
    distance = np.mean(RATIO_FLANKS[index])
    span = np.mean(RATIO_FLANKS[-1]) - distance
    levels = inner + (inner - outer) * distance / span
    return float((levels[1] - levels[0]) / np.max(abs(inner)))


def raw_support(wave, flux, centre, direction):
    near, middle, far = (side_medians(wave, flux, centre, *bounds) for bounds in RATIO_FLANKS)
    return far is not None and all(
        flank is not None and np.max(abs(flank)) > 0
        and direction * detrended(flank, far, i) >= RAW_STEP_FRACTION
        for i, flank in enumerate((near, middle))
    )


def sliding_medians(values, width):
    samples = sliding_window_view(values, width)
    enough = np.sum(np.isfinite(samples), axis=1) >= MIN_COVERAGE * width
    medians = np.full(len(samples), np.nan)
    medians[enough] = np.nanmedian(samples[enough], axis=1)
    return medians


def raw_steps(wave, flux, ivar):
    if len(wave) < 85:
        return []
    good = support(wave, flux, ivar)
    measured = np.where(good, flux, np.nan)
    f5, f17, f18 = (sliding_medians(measured, width) for width in (5, 17, 18))
    signal = sliding_medians(measured * np.sqrt(np.where(good, ivar, 0)), 17)
    i = np.arange(42, len(wave) - 42)
    left, right = f17[i - 22], f17[i + 5]
    past, future = f18[i - 42], f18[i + 24]
    before, after = f5[i - 5], f5[i]
    step = right - left
    amplitude, direction = abs(step), np.sign(step)
    inner = np.maximum(abs(before), abs(after))
    strong = amplitude >= .26 * np.maximum(abs(left), abs(right))
    abrupt = (inner > 0) & (direction * (after - before) >= .18 * inner)
    persists = direction * (future - past) >= .65 * amplitude
    stable = (abs(past - left) <= .55 * amplitude) & (abs(future - right) <= .55 * amplitude)
    measured = (signal[i - 22] >= MIN_PIXEL_SNR) & (signal[i + 5] >= MIN_PIXEL_SNR)
    hits = np.flatnonzero(strong & abrupt & persists & stable & measured & (amplitude > 0))
    centres = (wave[i - 1] + wave[i]) / 2
    groups = np.split(hits, np.flatnonzero(np.diff(centres[hits]) > 45) + 1)
    out = []
    for group in groups:
        if len(group):
            peak = group[np.argmax(abs(after[group] - before[group]) / inner[group])]
            out.append((Jump(float(centres[peak]), float(centres[group[0]] - 22),
                             float(centres[group[-1]] + 22), 'raw pixels and repeat'), direction[peak]))
    return out


def matched_ratio(raw, repeat):
    wave, i, j = np.intersect1d(raw[0], repeat[0], assume_unique=True, return_indices=True)
    good = (support(wave, raw[1][i], raw[2][i]) & support(wave, repeat[1][j], repeat[2][j])
            & (repeat[1][j] > 0))
    return 10 ** wave[good], raw[1][i[good]] / repeat[1][j[good]]


def repeat_steps(ratios, limits):
    """Steps in the target/repeat flux ratios on a 2 Å grid of trial centres.

    At each centre the inner flank pair (near, then middle) and the outer pair
    must all change by at least 30% in the same direction, with the inner
    change at least 0.62 (near) or 0.76 (middle) of the outer one. The grid is
    evaluated with whole-array operations, identical to evaluating each centre
    with ``side_medians``.
    """
    grid = np.arange(limits[0], limits[1] + 1, 2)
    strengths, residuals = np.zeros(len(grid)), np.zeros(len(grid))
    if not ratios:
        return
    profiles = [[side_medians_grid(x, r, grid, *flank) for flank in RATIO_FLANKS] for x, r in ratios]
    done = np.zeros(len(grid), bool)
    for index, minimum_shape in enumerate((.62, .76)):
        inner, outer = [p[index] for p in profiles], [p[-1] for p in profiles]
        ok = ~done & np.all([~np.isnan(level).any(axis=1) for level in inner + outer], axis=0)
        a, b = [_fractions(level) for level in inner], [_fractions(level) for level in outer]
        sign = np.sign(b[0])
        with np.errstate(invalid='ignore'):
            for change in a + b:
                ok &= sign * change >= .30
            for x, y in zip(a, b):
                ok &= abs(x) >= minimum_shape * abs(y)
            strength = sign * np.min(np.abs(a + b), axis=0)
            residual = np.min([sign * _detrended_rows(x, y, index) for x, y in zip(inner, outer)], axis=0)
        strengths[ok], residuals[ok] = strength[ok], residual[ok]
        done |= ok
    hits = np.flatnonzero(strengths)
    breaks = (np.diff(grid[hits]) > 38) | (np.diff(np.sign(strengths[hits])) != 0)
    for group in np.split(hits, np.flatnonzero(breaks) + 1):
        if len(group) and np.max(residuals[group]) >= .21:
            lo, hi = grid[group[[0, -1]]]
            if hi - lo >= 14:
                centre = (lo + hi) / 2
                yield (Jump(float(centre), float(centre - 24), float(centre + 24), 'repeat ratios and raw flux'),
                       np.sign(strengths[group[0]]), lo, hi)


def extend_edge(ratios, edge, direction):
    agreed = None
    for wave, ratio in ratios:
        distance = direction * (wave - edge)
        flank = ratio[(distance > 6) & (distance <= 24)]
        if len(flank) < 5 or np.median(flank) <= 0:
            return edge
        offset = ratio / np.median(flank) - 1
        close = (distance > 0) & (distance <= 6) & (abs(offset) > .30)
        marked = set(zip(wave[close], np.sign(offset[close])))
        agreed = marked if agreed is None else agreed & marked
    if not agreed:
        return edge
    outer = max(direction * (w - edge) for w, _ in agreed)
    return float(edge + direction * (outer + .25))


def confirmed_jumps(raw, repeats, limits):
    if not repeats:
        return []
    wave = 10 ** raw[0]
    lo, hi = limits
    inside = (wave >= lo) & (wave < hi)
    good = support(wave, raw[1], raw[2])
    x, flux = wave[good], raw[1][good]
    ratios = [matched_ratio(raw, reference) for reference in repeats]
    confirmed = []
    for step, sign in raw_steps(wave[inside], raw[1][inside], raw[2][inside]):
        flanks = [side_medians(*ratios[0], step.centre, a, b) for a, b in ((5, 29), (33, 55))]
        if all(level is not None and sign * fraction(level) >= .20 for level in flanks):
            if len(repeats) == 2 or raw_support(x, flux, step.centre, sign):
                confirmed.append(step)
    snr = raw[1][good] * np.sqrt(raw[2][good])
    for step, sign, a, b in repeat_steps(ratios, limits):
        if any(previous.lower <= b and previous.upper >= a for previous in confirmed):
            continue
        # As for raw steps, a step can only be confirmed where the target's
        # own flux is measured on both sides; ratios of noise are not evidence.
        flanks = side_medians(x, snr, step.centre, *RATIO_FLANKS[0])
        if flanks is None or np.min(flanks) < MIN_PIXEL_SNR:
            continue
        if raw_support(x, flux, step.centre, sign):
            confirmed.append(step)
    return sorted(
        (Jump(s.centre, max(lo, extend_edge(ratios, s.lower, -1)),
              min(hi, extend_edge(ratios, s.upper, 1)), s.method) for s in confirmed),
        key=lambda jump: jump.lower,
    )


def spans_between_jumps(limits, jumps):
    """Yield disjoint fit spans, merging neighbouring or overlapping cuts."""
    end, upper = limits
    for jump in jumps:
        if end < jump.lower:
            yield end, jump.lower
        end = max(end, jump.upper)
    if end < upper:
        yield end, upper
