from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sq_drl.safety.shield import BatterySafetyConfig, apply_soc_shield


@dataclass
class MPCBaseline:
    """Finite-horizon dynamic-programming MPC over discrete charge/discharge/idle actions."""

    horizon: int = 12
    soc_grid_step: float = 0.05
    terminal_soc_weight_rs_per_soc: float = 500.0

    def predict(self, observation, deterministic: bool = True):
        raise RuntimeError("Use predict_with_env(env) so MPC can access the forecast window.")

    def predict_with_env(self, env) -> int:
        soc0 = float(env.soc)
        cfg: BatterySafetyConfig = env.safety_cfg
        memo: dict[tuple[int, int], tuple[float, int]] = {}
        soc_grid = np.round(np.arange(cfg.soc_min, cfg.soc_max + 1e-9, self.soc_grid_step), 3)

        def nearest_soc(soc: float) -> float:
            return float(soc_grid[int(np.argmin(np.abs(soc_grid - soc)))])

        def immediate_cost(step: int, soc: float, action: int) -> tuple[float, float]:
            shield = apply_soc_shield(action, soc, cfg)
            row = env.df.iloc[(env.current_step + step) % env.total_steps]
            battery_power = 0.0
            throughput = 0.0
            if shield.safe_action == 0:
                battery_power = -cfg.max_charge_kw
                throughput = cfg.max_charge_kw
            elif shield.safe_action == 1:
                battery_power = cfg.max_charge_kw
                throughput = cfg.max_charge_kw
            net_load = float(row["load_kw"]) - float(row["solar_kw"]) - battery_power
            cost = max(0.0, net_load) * float(row["price_per_kwh"])
            cost += throughput * float(getattr(env, "cycle_cost_rs_per_kwh", 0.0))
            return cost, shield.projected_soc

        def value(step: int, soc: float) -> tuple[float, int]:
            key = (step, int(round(soc * 100)))
            if key in memo:
                return memo[key]
            if step >= self.horizon:
                deficit = max(0.0, soc0 - soc)
                return deficit * self.terminal_soc_weight_rs_per_soc, 2
            best_cost = float("inf")
            best_action = 2
            for action in (0, 1, 2):
                cost, next_soc = immediate_cost(step, soc, action)
                future, _ = value(step + 1, nearest_soc(next_soc))
                total = cost + future
                if total < best_cost:
                    best_cost = total
                    best_action = action
            memo[key] = (best_cost, best_action)
            return memo[key]

        _, action = value(0, nearest_soc(soc0))
        return int(action)
