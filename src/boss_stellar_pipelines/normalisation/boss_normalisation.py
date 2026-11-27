#!/usr/bin/env python3
"""
Normalise BOSS spectra using sigma-clip + spline continuum (from synth_sample_normalisation.ipynb)
and save diagnostic plots.
"""

import argparse
import random
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.interpolate import LSQUnivariateSpline, UnivariateSpline
from scipy.ndimage import gaussian_filter1d, percentile_filter

from boss_stellar_pipelines.normalisation.boss_balmer_continuum import repair_balmer_continuum
from boss_stellar_pipelines.normalisation.boss_blue_continuum import BLUE_END, repair_blue_continuum

# Use a non-interactive backend so the script works in headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_KMS = 299_792.458
TELLURIC_BANDS = [
    (5560, 5590),  # [OI] 5577
    (5870, 5905),  # Na D
    (6250, 6330),  # [OI] 6300 + sky
    (6850, 6965),  # B band
    (7120, 7400),  # sky/telluric blend
    (7560, 7710),  # A band
    (8120, 8360),  # strong OH
    (8900, 9700),  # red OH forest
]


class InvalidContinuumError(RuntimeError):
    """The fitted continuum is invalid on weighted pixels."""


def _estimate_dv_kms(wave: np.ndarray) -> float:
    """Approximate pixel scale in km/s for a (nearly) log-λ grid."""
    wave = np.asarray(wave, float)
    return C_KMS * np.nanmedian(np.diff(np.log(wave)))


def continuum_iterative_sigma_clip(
    wave,
    flux,
    *,
    base_mask=None,
    R=None,
    vsini=None,
    dv=None,
    win_kms=3000.0,
    min_win_px=51,
    sigma_lower=2.0,
    sigma_upper=3.0,
    n_iter=3,
    spline_order=3,
    smooth_scale=500.0,
    adaptive_smooth=True,
    smooth_scale_blue=300.0,
    smooth_scale_red=700.0,
    smooth_pivot=6500.0,
    smooth_scale_blue_low=None,
    smooth_blue_limit=3950.0,
    use_mad=False,
    telluric_masks=None,
    eps=1e-12,
):
    """Iterative sigma-clipping continuum fit using a spline.

    The metadata record whether a spline was fitted (``spline_fit``);
    otherwise the smoothed percentile estimate is returned.
    """
    if dv is None:
        dv = _estimate_dv_kms(wave)

    win_px = max(int(min_win_px), int(round(win_kms / dv)))
    if win_px % 2 == 0:
        win_px += 1

    if base_mask is not None:
        base_mask = np.asarray(base_mask, dtype=bool)
        if base_mask.shape != np.shape(flux):
            raise ValueError("base_mask must have the same shape as flux")
        if base_mask.sum() == 0:
            raise ValueError("base_mask has no valid points")
        flux_init = np.asarray(flux, float).copy()
        missing = ~base_mask
        if missing.any():
            # Fill the starting estimate only. The spline still uses measured pixels.
            flux_init[missing] = np.interp(wave[missing], wave[base_mask], flux_init[base_mask])
    else:
        flux_init = flux

    cont_init = percentile_filter(flux_init, percentile=90, size=win_px, mode="nearest")
    cont_init = gaussian_filter1d(cont_init, sigma=max(5, win_px // 20), mode="nearest")

    mask = np.ones_like(flux, dtype=bool) if base_mask is None else base_mask.copy()
    if telluric_masks:
        for lo, hi in telluric_masks:
            mask &= ~((wave >= lo) & (wave <= hi))
    valid_mask = mask.copy()
    last_anchor = None
    spline_error = None

    for iteration in range(n_iter):
        ratio = flux / np.clip(cont_init, eps, None)
        if mask.sum() < 100:
            break

        median_ratio = np.median(ratio[mask])
        if use_mad:
            mad = np.median(np.abs(ratio[mask] - median_ratio))
            std_ratio = 1.4826 * mad if mad > 0 else np.std(ratio[mask])
        else:
            std_ratio = np.std(ratio[mask])

        new_mask = valid_mask & (ratio > median_ratio - sigma_lower * std_ratio) & (
            ratio < median_ratio + sigma_upper * std_ratio
        )
        if np.array_equal(mask, new_mask) and last_anchor is not None:
            break
        mask = new_mask

        wave_fit = wave[mask]
        try:
            if adaptive_smooth:
                w0, w1 = wave_fit[0], wave_fit[-1]
                pivot = np.clip(smooth_pivot, w0, w1)
                blue_limit = np.clip(smooth_blue_limit, w0, w1)

                def spacing(lam):
                    if smooth_scale_blue_low is not None and lam < blue_limit:
                        return float(smooth_scale_blue_low)
                    return float(
                        np.interp(lam, [w0, pivot, w1], [smooth_scale_blue, smooth_scale_blue, smooth_scale_red])
                    )

                knots_list = []
                x = w0
                while True:
                    x += spacing(x)
                    if x >= w1:
                        break
                    knots_list.append(x)
                knots = np.asarray(knots_list)
            else:
                n_knots = max(spline_order + 1, int((wave_fit[-1] - wave_fit[0]) / smooth_scale))
                knots = np.linspace(wave_fit[0], wave_fit[-1], n_knots + 2)[1:-1]

            if len(knots) >= spline_order + 1:
                spline = LSQUnivariateSpline(wave_fit, flux[mask], t=knots, k=spline_order)
            else:
                spline = UnivariateSpline(
                    wave_fit, flux[mask], k=spline_order, s=len(wave_fit) * std_ratio**2
                )
            cont_init = spline(wave)
            last_anchor = float(wave_fit[-1])
        except Exception as exc:  # pragma: no cover
            spline_error = str(exc)
            break

    continuum = np.clip(cont_init, eps, None)
    return continuum, dict(
        dv_kms=float(dv),
        win_kms=float(win_kms),
        n_iter=int(n_iter),
        n_continuum_pts=int(mask.sum()),
        last_spline_anchor_A=last_anchor,
        spline_fit=last_anchor is not None,
        spline_error=spline_error,
        frac_masked=float(mask.sum() / len(mask)),
        R=None if R is None else float(R),
        vsini=None if vsini is None else float(vsini),
        adaptive=bool(adaptive_smooth),
        use_mad=bool(use_mad),
        telluric_masked=bool(telluric_masks),
    )


def normalise_fits(
    fits_path: Path,
    *,
    base_mask=None,
    R=None,
    vsini=None,
    dv=None,
    win_kms=3000.0,
    sigma_lower=2.0,
    sigma_upper=3.0,
    n_iter=3,
    spline_order=3,
    smooth_scale=500.0,
    adaptive_smooth=False,
    smooth_scale_blue=300.0,
    smooth_scale_red=700.0,
    smooth_pivot=6500.0,
    smooth_scale_blue_low=None,
    smooth_blue_limit=3950.0,
    blue_refine=False,
    blue_blend=50.0,
    blue_smooth_scale=None,
    blue_win_kms=None,
    blue_sigma_lower=None,
    blue_sigma_upper=None,
    use_mad=False,
    telluric_masks=None,
    local_refine=True,
    local_lo=8400.0,
    local_hi=9700.0,
    local_smooth_scale=500.0,
    local_win_kms=200.0,
    local_sigma_lower=1.2,
    local_sigma_upper=None,
    eps=1e-12,
):
    """Compute continuum and normalised flux from a BOSS spec FITS file (read-only)."""
    fits_path = Path(fits_path)
    with fits.open(fits_path) as hdul:
        if len(hdul) < 2 or not isinstance(hdul[1], fits.BinTableHDU):
            raise RuntimeError(f"{fits_path.name}: HDU 1 is not a binary table.")
        tbl = Table(hdul[1].data)
        names = {n.upper(): n for n in tbl.colnames}

        def getcol(key):
            k = key.upper()
            if k not in names:
                raise RuntimeError(f"{fits_path.name}: required column '{key}' not found.")
            return np.asarray(tbl[names[k]], dtype=float)

        if "LOGLAM" in names:
            wave = 10.0 ** getcol("LOGLAM")
        elif "WAVELENGTH" in names:
            wave = getcol("WAVELENGTH")
        else:
            raise RuntimeError(f"{fits_path.name}: need LOGLAM or WAVELENGTH.")

        flux = getcol("FLUX")
        ivar = getcol("IVAR") if "IVAR" in names else None

    flux_norm, ivar_norm, continuum, meta = normalise_spectrum(
        wave,
        flux,
        ivar,
        base_mask=base_mask,
        R=R,
        vsini=vsini,
        dv=dv,
        win_kms=win_kms,
        sigma_lower=sigma_lower,
        sigma_upper=sigma_upper,
        n_iter=n_iter,
        spline_order=spline_order,
        smooth_scale=smooth_scale,
        adaptive_smooth=adaptive_smooth,
        smooth_scale_blue=smooth_scale_blue,
        smooth_scale_red=smooth_scale_red,
        smooth_pivot=smooth_pivot,
        smooth_scale_blue_low=smooth_scale_blue_low,
        smooth_blue_limit=smooth_blue_limit,
        blue_refine=blue_refine,
        blue_blend=blue_blend,
        blue_smooth_scale=blue_smooth_scale,
        blue_win_kms=blue_win_kms,
        blue_sigma_lower=blue_sigma_lower,
        blue_sigma_upper=blue_sigma_upper,
        use_mad=use_mad,
        telluric_masks=telluric_masks,
        local_refine=local_refine,
        local_lo=local_lo,
        local_hi=local_hi,
        local_smooth_scale=local_smooth_scale,
        local_win_kms=local_win_kms,
        local_sigma_lower=local_sigma_lower,
        local_sigma_upper=local_sigma_upper,
        eps=eps,
    )

    return dict(
        wave=wave,
        flux=flux,
        flux_norm=flux_norm,
        continuum=continuum,
        ivar=ivar,
        ivar_norm=ivar_norm,
        meta=meta,
    )


def normalise_spectrum(
    wave,
    flux,
    ivar=None,
    *,
    base_mask=None,
    R=None,
    vsini=None,
    dv=None,
    win_kms=3000.0,
    sigma_lower=2.0,
    sigma_upper=3.0,
    n_iter=3,
    spline_order=3,
    smooth_scale=500.0,
    adaptive_smooth=True,
    smooth_scale_blue=300.0,
    smooth_scale_red=700.0,
    smooth_pivot=6500.0,
    smooth_scale_blue_low=None,
    smooth_blue_limit=3950.0,
    blue_refine=False,
    blue_blend=50.0,
    blue_smooth_scale=None,
    blue_win_kms=None,
    blue_sigma_lower=None,
    blue_sigma_upper=None,
    use_mad=False,
    telluric_masks=None,
    local_refine=True,
    local_lo=8400.0,
    local_hi=9700.0,
    local_smooth_scale=500.0,
    local_win_kms=200.0,
    local_sigma_lower=1.2,
    local_sigma_upper=None,
    plot=False,
    show=False,
    plot_dir="normalisation_plots",
    plot_filename=None,
    mask_min_wave=3900.0,
    norm_split=6500.0,
    xlim=None,
    eps=1e-12,
    mask_local_refine=False,
    repair_blue=False,
):
    """
    Normalise arrays of (wave, flux, ivar) using sigma-clip + spline continuum.
    Returns flux_norm, ivar_norm, continuum, meta.
    Set mask_local_refine to use base_mask in the red refinement as well.
    repair_blue switches on the blue repair (below 4075 Å), the Balmer repair
    (3905-4965 Å, with an inter-line bridge around Hδ over about 3993-4250 Å;
    see boss_balmer_continuum) and the edge mask: if the continuum is
    invalid below 4050 Å, every pixel from the blue end to the last invalid one
    gets zero weight; an invalid run red of the last spline knot reaching the
    red end is treated the same way. The metadata record the intervals;
    invalid pixels elsewhere still reject the fit. With the repairs, the
    metadata also hold what the Hδ bridge measured and did ("hdelta_bridge").
    """
    wave = np.asarray(wave, float)
    flux = np.asarray(flux, float)
    ivar = np.asarray(ivar, float) if ivar is not None else None

    if base_mask is None and ivar is not None:
        base_mask = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    elif base_mask is not None:
        base_mask = np.asarray(base_mask, dtype=bool)

    blue_limit = float(smooth_blue_limit)
    base_mask_main = base_mask
    smooth_scale_blue_low_main = None if blue_refine else smooth_scale_blue_low

    continuum, meta = continuum_iterative_sigma_clip(
        wave,
        flux,
        base_mask=base_mask_main,
        R=R,
        vsini=vsini,
        dv=dv,
        win_kms=win_kms,
        sigma_lower=sigma_lower,
        sigma_upper=sigma_upper,
        n_iter=n_iter,
        spline_order=spline_order,
        smooth_scale=smooth_scale,
        adaptive_smooth=adaptive_smooth,
        smooth_scale_blue=smooth_scale_blue,
        smooth_scale_red=smooth_scale_red,
        smooth_pivot=smooth_pivot,
        smooth_scale_blue_low=smooth_scale_blue_low_main,
        smooth_blue_limit=smooth_blue_limit,
        use_mad=use_mad,
        telluric_masks=telluric_masks,
        eps=eps,
    )

    if blue_refine:
        blue_blend = max(0.0, float(blue_blend))
        blue_smooth = smooth_scale_blue_low if smooth_scale_blue_low is not None else smooth_scale
        if blue_smooth_scale is not None:
            blue_smooth = blue_smooth_scale
        blue_win = blue_win_kms if blue_win_kms is not None else win_kms
        blue_sig_lo = blue_sigma_lower if blue_sigma_lower is not None else sigma_lower
        blue_sig_hi = blue_sigma_upper if blue_sigma_upper is not None else sigma_upper

        blue_hi = blue_limit + blue_blend
        m_blue = wave <= blue_hi
        if m_blue.sum() > 50:
            base_mask_blue = base_mask[m_blue] if base_mask is not None else None
            cont_blue, _ = continuum_iterative_sigma_clip(
                wave[m_blue],
                flux[m_blue],
                base_mask=base_mask_blue,
                R=R,
                vsini=vsini,
                dv=dv,
                win_kms=blue_win,
                sigma_lower=blue_sig_lo,
                sigma_upper=blue_sig_hi,
                n_iter=n_iter,
                spline_order=spline_order,
                smooth_scale=blue_smooth,
                adaptive_smooth=False,
                smooth_scale_blue=smooth_scale_blue,
                smooth_scale_red=smooth_scale_red,
                smooth_pivot=smooth_pivot,
                use_mad=use_mad,
                telluric_masks=telluric_masks,
                eps=eps,
            )
            cont_blue_full = np.full_like(wave, np.nan, dtype=float)
            cont_blue_full[m_blue] = cont_blue

            if blue_blend > 0.0:
                lo = blue_limit - blue_blend
                hi = blue_limit + blue_blend
                m_blend = (wave >= lo) & (wave <= hi) & np.isfinite(cont_blue_full)
                if m_blend.any():
                    weight = (wave[m_blend] - lo) / (hi - lo)
                    continuum[m_blend] = (
                        (1.0 - weight) * cont_blue_full[m_blend] + weight * continuum[m_blend]
                    )

            m_replace = (wave < (blue_limit - blue_blend)) & np.isfinite(cont_blue_full)
            continuum[m_replace] = cont_blue_full[m_replace]

    if local_refine:
        m_local = (wave >= local_lo) & (wave <= local_hi)
        base_mask_local = None
        if mask_local_refine and base_mask is not None:
            base_mask_local = base_mask[m_local]
        if m_local.sum() > 50 and (base_mask_local is None or base_mask_local.any()):
            lw = local_win_kms if local_win_kms is not None else win_kms
            lsig_lo = local_sigma_lower if local_sigma_lower is not None else sigma_lower
            lsig_hi = local_sigma_upper if local_sigma_upper is not None else sigma_upper
            cont_local, _ = continuum_iterative_sigma_clip(
                wave[m_local],
                flux[m_local],
                base_mask=base_mask_local,
                dv=dv,
                win_kms=lw,
                min_win_px=11,
                sigma_lower=lsig_lo,
                sigma_upper=lsig_hi,
                n_iter=n_iter,
                spline_order=spline_order,
                smooth_scale=local_smooth_scale,
                adaptive_smooth=False,
                use_mad=use_mad,
                telluric_masks=telluric_masks,
                eps=eps,
            )
            continuum[m_local] = cont_local

    # A numerical floor is not a measured continuum. Check every output
    # pixel carrying weight, including pixels excluded only from the fit.
    output_support = np.isfinite(wave) & np.isfinite(flux)
    if ivar is not None:
        output_support &= np.isfinite(ivar) & (ivar > 0)
    elif base_mask is not None:
        output_support &= np.asarray(base_mask, dtype=bool)
    if repair_blue and ivar is not None:
        measured = output_support if base_mask is None else output_support & base_mask
        continuum = repair_blue_continuum(wave, flux, ivar, continuum, measured)
        meta["hdelta_bridge"] = {}
        continuum = repair_balmer_continuum(wave, flux, ivar, continuum, measured, meta["hdelta_bridge"])

    invalid_continuum = output_support & (
        ~np.isfinite(continuum) | (continuum <= eps)
    )
    edge_mask = np.zeros_like(output_support)
    if repair_blue and ivar is not None and invalid_continuum.any():
        # A continuum that fails below 4050 Å makes the whole blue side up to
        # that point untrustworthy: zero-weight every supported pixel from the
        # blue end to the last failed blue pixel, so the mask is a true edge.
        blue_invalid = np.flatnonzero(invalid_continuum & (wave < BLUE_END))
        if len(blue_invalid):
            edge_mask = output_support & (np.arange(len(wave)) <= blue_invalid[-1])
        red_invalid = np.flatnonzero(invalid_continuum & (wave >= BLUE_END))
        last_anchor = meta.get("last_spline_anchor_A")
        if len(red_invalid) and last_anchor is not None:
            first = red_invalid[0]
            if wave[first] > max(local_hi, last_anchor) and not np.any(output_support[first:] & ~invalid_continuum[first:]):
                edge_mask[red_invalid] = True
        if np.count_nonzero(output_support & ~edge_mask) >= 10 and edge_mask.any():
            pixels = np.flatnonzero(edge_mask)
            runs = np.split(pixels, np.flatnonzero(np.diff(pixels) > 1) + 1)
            meta["unfitted_edge_ranges_A"] = [[float(wave[p[0]]), float(wave[p[-1]])] for p in runs]
            meta["unfitted_edge_pixels"] = len(pixels)
            continuum[edge_mask] = np.nan
            invalid_continuum &= ~edge_mask
    if np.any(invalid_continuum):
        raise InvalidContinuumError(
            f"Invalid fitted continuum on {int(invalid_continuum.sum())} "
            "supported pixels; refusing numerical-floor normalisation"
        )

    flux_norm = flux / continuum

    ivar_norm = None
    if ivar is not None:
        ivar_norm = np.zeros_like(ivar, dtype=float)
        mpos = (ivar > 0) & ~edge_mask
        ivar_norm[mpos] = ivar[mpos] * (continuum[mpos] ** 2)

    if plot:
        Path(plot_dir).mkdir(parents=True, exist_ok=True)
        fname = f"{plot_filename}_norm.png" if plot_filename else "spectrum_norm.png"
        out_png = Path(plot_dir) / fname
        plot_normalisation(
            dict(
                wave=wave,
                flux=flux,
                flux_norm=flux_norm,
                continuum=continuum,
                meta=meta,
            ),
            out_path=out_png,
            mask_min_wave=mask_min_wave,
            xlim=xlim,
            norm_split=norm_split,
        )
        if show:
            plt.show()

    return flux_norm, ivar_norm, continuum, meta


def plot_normalisation(result, *, out_path: Path, mask_min_wave=3900.0, xlim=None, norm_split=6500.0):
    """Save a three-panel diagnostic plot (continuum + two normalised regions)."""
    wave = result["wave"]
    flux = result["flux"]
    flux_norm = result["flux_norm"]
    continuum = result["continuum"]
    meta = result["meta"]

    mask = np.ones_like(wave, dtype=bool)
    if mask_min_wave is not None:
        mask &= wave >= float(mask_min_wave)

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[2, 1, 1])
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])

    ax0.plot(wave[mask], flux[mask], alpha=0.6, label="Flux")
    ax0.plot(wave[mask], continuum[mask], lw=2, label="Continuum", color="C1")
    ax0.set_ylabel("Flux")
    ax0.legend()
    if xlim:
        ax0.set_xlim(*xlim)
    else:
        ax0.set_xlim(wave[mask].min(initial=3900), wave[mask].max(initial=10000))

    m_blue = mask & (wave <= norm_split)
    ax1.plot(wave[m_blue], flux_norm[m_blue], lw=1.0, color="C2")
    ax1.axvspan(4000, 4160, color="red", alpha=0.2)
    ax1.axhline(1.0, ls="--", color="gray", alpha=0.5)
    ax1.set_ylabel("Norm flux (<= {:.0f} Å)".format(norm_split))
    if xlim:
        ax1.set_xlim(xlim[0], min(norm_split if norm_split else xlim[1], xlim[1]))
    else:
        ax1.set_xlim(3880, norm_split if norm_split else wave[m_blue].max(initial=10000))
    ax1.set_ylim(0.4, 1.2)

    m_red = mask & (wave > norm_split)
    ax2.plot(wave[m_red], flux_norm[m_red], lw=1.0, color="C2")
    ax2.axvspan(8400, 9100, color="red", alpha=0.2)
    ax2.axhline(1.0, ls="--", color="gray", alpha=0.5)
    ax2.set_xlabel("Wavelength (Å)")
    ax2.set_ylabel("Norm flux (> {:.0f} Å)".format(norm_split))
    if xlim:
        ax2.set_xlim(norm_split, xlim[1])
    else:
        ax2.set_xlim(norm_split, 10000)
    ax2.set_ylim(0.4, 1.2)

    title = (
        f"{out_path.stem}  (σ-clip={meta['n_iter']} iter, "
        f"{meta['frac_masked']:.1%} pts used, dv={meta['dv_kms']:.1f} km/s)"
    )
    plt.suptitle(title)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def reservoir_sample_fits(root: Path, n=5, seed=None, max_scan=None):
    """
    Reservoir-sample FITS files under root without loading everything in memory.
    Shallow search (*/.fits) plus optional scan cap to avoid long walks.
    """
    rng = random.Random(seed)
    chosen = []
    total = 0
    root = Path(root)

    for path in root.glob("*/*.fits"):
        if not path.is_file():
            continue
        total += 1
        if max_scan is not None and total > max_scan:
            break
        if len(chosen) < n:
            chosen.append(path)
        else:
            j = rng.randint(0, total - 1)
            if j < n:
                chosen[j] = path

    return chosen, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--n-spectra", type=int, default=5, help="Number of random spectra.")
    parser.add_argument(
        "--boss-root",
        type=Path,
        required=True,
        help="Root directory containing reduced spectra.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        required=True,
        help="Where to write diagnostic PNGs.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility.")
    parser.add_argument("--mask-min-wave", type=float, default=3900.0, help="Mask wavelengths below this.")
    parser.add_argument(
        "--xlim",
        type=float,
        nargs=2,
        metavar=("WMIN", "WMAX"),
        default=None,
        help="Optional wavelength limits for the top panel.",
    )
    parser.add_argument("--win-kms", type=float, default=3000.0, help="Running window size (km/s).")
    parser.add_argument("--sigma-lower", type=float, default=2.0, help="Lower sigma for clipping.")
    parser.add_argument("--sigma-upper", type=float, default=3.0, help="Upper sigma for clipping.")
    parser.add_argument("--n-iter", type=int, default=3, help="Sigma-clip iterations.")
    parser.add_argument("--smooth-scale", type=float, default=500.0, help="Spline knot spacing (Angstrom).")
    parser.add_argument("--R", type=float, default=None, help="Optional resolving power metadata.")
    parser.add_argument("--vsini", type=float, default=None, help="Optional vsini metadata (km/s).")
    parser.add_argument("--use-mad", action="store_true", help="Use MAD-based sigma clipping.")
    parser.add_argument(
        "--mask-telluric",
        action="store_true",
        help="Mask common telluric/sky bands before clipping (recommended for red end).",
    )
    parser.add_argument(
        "--smooth-adaptive",
        action="store_true",
        default=True,
        help="Use adaptive spline spacing (denser in blue, smoother in red).",
    )
    parser.add_argument(
        "--smooth-blue",
        type=float,
        default=300.0,
        help="Baseline spacing in the blue for adaptive smoothing (Angstrom).",
    )
    parser.add_argument(
        "--smooth-blue-low",
        type=float,
        default=None,
        help="Optional extra smoothing scale below --smooth-blue-limit (Angstrom).",
    )
    parser.add_argument(
        "--smooth-blue-limit",
        type=float,
        default=3950.0,
        help="Wavelength below which --smooth-blue-low applies (Angstrom).",
    )
    parser.add_argument(
        "--blue-refine",
        action="store_true",
        help="Fit a separate blue-end continuum below --smooth-blue-limit and blend it in.",
    )
    parser.add_argument(
        "--blue-blend",
        type=float,
        default=50.0,
        help="Blend width (Angstrom) around the blue limit when merging continua.",
    )
    parser.add_argument(
        "--blue-smooth-scale",
        type=float,
        default=None,
        help="Spline knot spacing (Angstrom) for the blue refine fit.",
    )
    parser.add_argument(
        "--blue-win-kms",
        type=float,
        default=None,
        help="Window (km/s) for the blue refine fit; default is --win-kms.",
    )
    parser.add_argument(
        "--blue-sigma-lower",
        type=float,
        default=None,
        help="Lower sigma for the blue refine fit; default is --sigma-lower.",
    )
    parser.add_argument(
        "--blue-sigma-upper",
        type=float,
        default=None,
        help="Upper sigma for the blue refine fit; default is --sigma-upper.",
    )
    parser.add_argument(
        "--smooth-red",
        type=float,
        default=700.0,
        help="Spacing in the red for adaptive smoothing (Angstrom).",
    )
    parser.add_argument(
        "--smooth-pivot",
        type=float,
        default=6500.0,
        help="Pivot wavelength where spacing transitions from blue to red values.",
    )
    parser.add_argument(
        "--max-scan",
        type=int,
        default=500,
        help="Optional cap on how many FITS files to look at (for faster starts).",
    )
    parser.add_argument(
        "--norm-split",
        type=float,
        default=6500.0,
        help="Wavelength pivot (Å) to split normalised panels (<= split and > split).",
    )
    parser.add_argument(
        "--local-refine",
        action="store_true",
        default=True,
        help="Second-pass continuum fit only in a local window (default 8400–9700 Å) with a smoother spline.",
    )
    parser.add_argument("--local-lo", type=float, default=8400.0, help="Local refine lower bound (Å).")
    parser.add_argument("--local-hi", type=float, default=9700.0, help="Local refine upper bound (Å).")
    parser.add_argument(
        "--local-smooth-scale",
        type=float,
        default=500.0,
        help="Spline knot spacing (Å) for local refine (larger = smoother).",
    )
    parser.add_argument(
        "--local-win-kms",
        type=float,
        default=200.0,
        help="Window (km/s) for local refine; default is global win-kms.",
    )
    parser.add_argument(
        "--local-sigma-lower",
        type=float,
        default=1.2,
        help="Lower sigma for local refine; default is global sigma-lower.",
    )
    parser.add_argument(
        "--local-sigma-upper",
        type=float,
        default=None,
        help="Upper sigma for local refine; default is global sigma-upper.",
    )

    args = parser.parse_args()

    rng_seed = args.seed
    plot_dir = Path(args.plot_dir)
    telluric_masks = TELLURIC_BANDS if args.mask_telluric else None

    print(f"Scanning {args.boss_root} (shallow */*.fits search)...")
    picks, total = reservoir_sample_fits(
        args.boss_root, n=args.n_spectra, seed=rng_seed, max_scan=args.max_scan
    )
    if not picks:
        raise SystemExit(f"No FITS files found under {args.boss_root}")

    print(f"Found {total} spectra; processing {len(picks)} random selections.")

    for path in picks:
        print(f"Normalising {path} ...")
        try:
            result = normalise_fits(
                path,
                R=args.R,
                vsini=args.vsini,
                dv=None,
                win_kms=args.win_kms,
                sigma_lower=args.sigma_lower,
                sigma_upper=args.sigma_upper,
                n_iter=args.n_iter,
                spline_order=3,
                smooth_scale=args.smooth_scale,
                adaptive_smooth=args.smooth_adaptive,
                smooth_scale_blue=args.smooth_blue,
                smooth_scale_red=args.smooth_red,
                smooth_pivot=args.smooth_pivot,
                smooth_scale_blue_low=args.smooth_blue_low,
                smooth_blue_limit=args.smooth_blue_limit,
                blue_refine=args.blue_refine,
                blue_blend=args.blue_blend,
                blue_smooth_scale=args.blue_smooth_scale,
                blue_win_kms=args.blue_win_kms,
                blue_sigma_lower=args.blue_sigma_lower,
                blue_sigma_upper=args.blue_sigma_upper,
                use_mad=args.use_mad,
                telluric_masks=telluric_masks,
                local_refine=args.local_refine,
                local_lo=args.local_lo,
                local_hi=args.local_hi,
                local_smooth_scale=args.local_smooth_scale,
                local_win_kms=args.local_win_kms,
                local_sigma_lower=args.local_sigma_lower,
                local_sigma_upper=args.local_sigma_upper,
            )
            out_png = plot_dir / f"{path.stem}_norm.png"
            plot_normalisation(
                result,
                out_path=out_png,
                mask_min_wave=args.mask_min_wave,
                xlim=args.xlim,
                norm_split=args.norm_split,
            )
            print(f"Saved plot -> {out_png}")
        except Exception as exc:  # pragma: no cover
            print(f"[skipped] {path}: {exc}")


if __name__ == "__main__":
    main()
