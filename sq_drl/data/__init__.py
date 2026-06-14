from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def ceb_tou_price(hour: int, off_peak: float = 13.0, day: float = 25.0, peak: float = 54.0) -> float:
    if 18 <= int(hour) <= 22:
        return float(peak)
    if 5 <= int(hour) <= 17:
        return float(day)
    return float(off_peak)


def representative_residential_load_profile(datetimes: pd.Series, profile: str = "default", seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hour = pd.to_datetime(datetimes).dt.hour.to_numpy()
    n = len(hour)
    if profile == "flat":
        return rng.uniform(0.7, 1.2, n)
    if profile == "high_evening":
        base = rng.uniform(0.25, 0.6, n)
        evening = np.where((hour >= 17) & (hour <= 23), rng.uniform(2.5, 4.5, n), 0.0)
        morning = np.where((hour >= 6) & (hour <= 8), rng.uniform(0.7, 1.7, n), 0.0)
        return base + morning + evening
    if profile == "noisy":
        base = rng.uniform(0.2, 0.8, n)
        evening = np.where((hour >= 18) & (hour <= 22), rng.uniform(1.2, 4.0, n), 0.0)
        noise = rng.normal(0.0, 0.25, n)
        return np.clip(base + evening + noise, 0.05, None)
    base = rng.uniform(0.2, 0.5, n)
    morning = np.where((hour >= 6) & (hour <= 8), rng.uniform(0.5, 1.5, n), 0.0)
    evening = np.where((hour >= 18) & (hour <= 22), rng.uniform(1.5, 3.5, n), 0.0)
    return base + morning + evening


def synthetic_load_profile(datetimes: pd.Series, profile: str = "default", seed: int = 42) -> np.ndarray:
    """Backward-compatible alias for the representative residential profile."""
    return representative_residential_load_profile(datetimes, profile=profile, seed=seed)

