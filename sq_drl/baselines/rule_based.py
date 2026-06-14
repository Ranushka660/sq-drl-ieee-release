from __future__ import annotations


def rule_based_action(soc: float, price_per_kwh: float, soc_min: float = 0.05, soc_max: float = 0.95) -> int:
    if price_per_kwh <= 13.5 and soc < soc_max:
        return 0
    if price_per_kwh >= 53.5 and soc > soc_min:
        return 1
    return 2

