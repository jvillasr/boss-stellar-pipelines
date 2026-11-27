from __future__ import annotations

NA_WINDOW_AIR = (5877.0, 5910.0)

NA_ASYMMETRY_WARNING_RATIO = 2.0

def asymmetry_warnings(reasons, ratio, cutoff=NA_ASYMMETRY_WARNING_RATIO):
    """Update the asymmetry warning while retaining other fit diagnostics."""
    warnings = set(reasons) - {'ASYMMETRIC_ERRORS'}
    if ratio > cutoff:
        warnings.add('ASYMMETRIC_ERRORS')
    return warnings
