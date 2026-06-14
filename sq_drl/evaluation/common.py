from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sq_drl.baselines.mpc import MPCBaseline
from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.utils.config import save_config_snapshot


def evaluate_controller(
    name: str,
    controller: Any,
    config: dict[str, Any],
    window_starts: list[int] | None = None,
    window_size: int | None = None,
    initial_soc: float | None = None,
) -> list[dict[str, Any]]:
    window_starts = window_starts or list(config["evaluation"]["window_starts"])
    window_size = int(window_size or config["evaluation"]["window_size"])
    initial_soc = float(initial_soc if initial_soc is not None else config["battery"]["initial_soc"])
    rows: list[dict[str, Any]] = []

    for window_idx, start in enumerate(window_starts):
        env = MicrogridEnv(config=config)
        obs = env.set_window(start, initial_soc=initial_soc)
        cumulative_cost = 0.0
        for t in range(window_size):
            if isinstance(controller, MPCBaseline):
                action = controller.predict_with_env(env)
            elif callable(controller) and not hasattr(controller, "predict"):
                action = int(controller(obs, env))
            else:
                action, _ = controller.predict(obs, deterministic=True)
                action = int(action)
            obs, reward, terminated, truncated, info = env.step(action)
            cumulative_cost += info["cost_rs"]
            rows.append(
                {
                    "agent": name,
                    "window": window_idx,
                    "window_start": start,
                    "step": t,
                    "raw_action": info["raw_action"],
                    "safe_action": info["safe_action"],
                    "shield_fired": int(info["shield_fired"]),
                    "tier2_fired": int(info["tier2_fired"]),
                    "soc": info["soc"],
                    "cost_rs": info["cost_rs"],
                    "cumulative_cost_rs": cumulative_cost,
                    "terminal_penalty_rs": info["terminal_penalty_rs"],
                }
            )
    return rows


def save_evaluation_rows(rows: list[dict[str, Any]], out_csv: str | Path, config: dict[str, Any]) -> pd.DataFrame:
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    save_config_snapshot(config, path.with_suffix(".config.json"))
    return df


def summarize_step_rows(df: pd.DataFrame) -> pd.DataFrame:
    per_window = (
        df.groupby(["agent", "window"], as_index=False)
        .agg(
            total_cost_rs=("cost_rs", "sum"),
            shield_fires=("shield_fired", "sum"),
            tier2_fires=("tier2_fired", "sum"),
            soc_min=("soc", "min"),
            soc_max=("soc", "max"),
        )
    )
    return (
        per_window.groupby("agent", as_index=False)
        .agg(
            n=("total_cost_rs", "count"),
            cost_mean=("total_cost_rs", "mean"),
            cost_std=("total_cost_rs", "std"),
            shield_mean=("shield_fires", "mean"),
            violations=("tier2_fires", "sum"),
            soc_min=("soc_min", "min"),
            soc_max=("soc_max", "max"),
        )
    )

