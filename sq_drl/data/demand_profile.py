from __future__ import annotations

import numpy as np
import pandas as pd


DEMAND_SCENARIOS = {
    "low": 0.8,
    "nominal": 1.0,
    "high": 1.2,
}

PROFILE_NAME = "Representative Residential Demand Profile"


def scenario_multiplier(scenario: str) -> float:
    if scenario not in DEMAND_SCENARIOS:
        raise ValueError(f"Unknown demand scenario '{scenario}'. Expected one of {sorted(DEMAND_SCENARIOS)}")
    return DEMAND_SCENARIOS[scenario]


def apply_demand_scenario(
    load_kw: pd.Series,
    scenario: str,
    max_load_kw: float,
) -> pd.Series:
    scaled = load_kw.astype(float) * scenario_multiplier(scenario)
    return pd.Series(np.clip(scaled, 0.0, float(max_load_kw)), index=load_kw.index)

