from __future__ import annotations


def lkr_to_usd(value_lkr: float, lkr_per_usd: float) -> float:
    if lkr_per_usd <= 0:
        raise ValueError("lkr_per_usd must be positive.")
    return float(value_lkr) / float(lkr_per_usd)


def add_usd_columns(row: dict, lkr_per_usd: float, suffix: str = "_rs") -> dict:
    enriched = dict(row)
    for key, value in row.items():
        if key.endswith(suffix) and isinstance(value, (int, float)):
            enriched[f"{key[:-len(suffix)]}_usd"] = lkr_to_usd(value, lkr_per_usd)
    return enriched

