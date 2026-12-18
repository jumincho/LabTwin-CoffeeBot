"""Depth gate for the paper-cup experiment, independent of a scene coordinate system."""

import numpy as np


def estimate(opening, surface):
    """Return the first valid estimate in grams, or None to keep dispensing disabled.

    opening is the measured slider displacement in metres, shape (steps,).
    surface contains nine reconstructed heights above the hopper bottom in metres
    at each step. Mark occluded or unreachable rays with NaN.
    """
    opening = np.asarray(opening, float)
    surface = np.asarray(surface, float)
    if surface.shape != (len(opening), 9):
        raise ValueError("Expected nine height readings per step")
    readings = []
    for aperture, row in zip(opening, surface):
        heights = np.sort(row[np.isfinite(row)])
        if not aperture > 0.030 or len(heights) < 5:
            readings.clear()
            continue
        # Match torch.nanmedian, which uses the lower of two middle values.
        height = heights[(len(heights) - 1) // 2]
        readings.append(height * 0.112 * 0.090 * 350000)
        if len(readings) == 6:
            return float(np.mean(readings))
    return None


def permit(grams):
    return grams is not None and np.isfinite(grams) and grams >= 18 + 2
