from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ACTION_CHARGE = 0
ACTION_DISCHARGE = 1
ACTION_IDLE = 2
ACTION_LABELS = {ACTION_CHARGE: "CHARGE", ACTION_DISCHARGE: "DISCHARGE", ACTION_IDLE: "IDLE"}


@dataclass(frozen=True)
class BatterySafetyConfig:
    capacity_kwh: float = 10.0
    max_charge_kw: float = 2.0
    soc_min: float = 0.05
    soc_max: float = 0.95
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95

    @classmethod
    def from_dict(cls, cfg: dict) -> "BatterySafetyConfig":
        return cls(
            capacity_kwh=float(cfg.get("capacity_kwh", 10.0)),
            max_charge_kw=float(cfg.get("max_charge_kw", 2.0)),
            soc_min=float(cfg.get("soc_min", 0.05)),
            soc_max=float(cfg.get("soc_max", 0.95)),
            charge_efficiency=float(cfg.get("charge_efficiency", 0.95)),
            discharge_efficiency=float(cfg.get("discharge_efficiency", 0.95)),
        )

    @property
    def charge_delta_soc(self) -> float:
        return (self.max_charge_kw / self.capacity_kwh) * self.charge_efficiency

    @property
    def discharge_delta_soc(self) -> float:
        return (self.max_charge_kw / self.capacity_kwh) / self.discharge_efficiency


@dataclass(frozen=True)
class ShieldResult:
    raw_action: int
    safe_action: int
    shield_fired: bool
    projected_soc: float
    raw_projected_soc: float


def project_soc(action: int, soc: float, cfg: BatterySafetyConfig) -> float:
    if action == ACTION_CHARGE:
        return soc + cfg.charge_delta_soc
    if action == ACTION_DISCHARGE:
        return soc - cfg.discharge_delta_soc
    return soc


def apply_soc_shield(raw_action: int, soc: float, cfg: BatterySafetyConfig) -> ShieldResult:
    """Apply the Tier-1 next-state feasibility shield before battery physics."""
    action = int(raw_action)
    if action not in ACTION_LABELS:
        action = ACTION_IDLE

    bounded_soc = float(np.clip(soc, cfg.soc_min, cfg.soc_max))
    raw_projected = project_soc(action, bounded_soc, cfg)
    feasible = cfg.soc_min <= raw_projected <= cfg.soc_max
    safe_action = action if feasible else ACTION_IDLE
    projected_soc = project_soc(safe_action, bounded_soc, cfg)
    projected_soc = float(np.clip(projected_soc, cfg.soc_min, cfg.soc_max))
    return ShieldResult(
        raw_action=action,
        safe_action=safe_action,
        shield_fired=not feasible,
        projected_soc=projected_soc,
        raw_projected_soc=float(raw_projected),
    )
