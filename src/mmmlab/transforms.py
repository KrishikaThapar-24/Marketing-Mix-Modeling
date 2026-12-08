"""Reference implementations of adstock and Hill saturation.

Meridian learns these transforms inside the model; these functions exist to
illustrate and unit-test the concepts (and to draw the explainer figure).
"""
import numpy as np


def geometric_adstock(x, alpha: float, max_lag: int = 8) -> np.ndarray:
    """Normalised finite-lag geometric adstock (vectorised).

    adstock_t = sum_{l=0..L} alpha^l * x_{t-l} / sum_{l=0..L} alpha^l
    Weeks before the series starts are treated as zero spend.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if max_lag < 0:
        raise ValueError("max_lag must be >= 0")
    x = np.asarray(x, dtype=float)
    if (x < 0).any() or not np.isfinite(x).all():
        raise ValueError("media values must be finite and non-negative")
    w = alpha ** np.arange(max_lag + 1)
    w = w / w.sum()
    return np.convolve(x, w, mode="full")[: len(x)]


def hill(x, ec: float, slope: float = 1.0) -> np.ndarray:
    """Hill saturation: x^s / (x^s + ec^s), in [0, 1); equals 0.5 at x = ec."""
    if ec <= 0 or slope <= 0:
        raise ValueError("ec and slope must be positive")
    x = np.asarray(x, dtype=float)
    xs = np.power(x, slope)
    return xs / (xs + ec**slope)
