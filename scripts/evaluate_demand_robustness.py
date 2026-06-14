from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_baselines import make_rule_controller
from sq_drl.baselines.mpc import MPCBaseline
from sq_drl.data.demand_profile import DEMAND_SCENARIOS
from sq_drl.evaluation.common import evaluate_controller
from sq_drl.utils.config import load_config, save_config_snapshot
from sq_drl.utils.currency import lkr_to_usd


AGENT_ORDER = ["SQ-DRL PPO", "Rule-Based", "DQN", "Soft-PPO", "MPC"]
HORIZON_KEYS = ["72h", "30d", "90d", "180d"]


def load_controllers(config: dict, baselines_only: bool = False) -> list[tuple[str, object]]:
    controllers: list[tuple[str, object]] = [("Rule-Based", make_rule_controller), ("MPC", MPCBaseline(horizon=12, soc_grid_step=0.05))]
    if baselines_only:
        return controllers
    model_dir = Path(config["project"]["models_dir"])
    specs = [
        ("SQ-DRL PPO", PPO, model_dir / "ppo_seed_99.zip"),
        ("DQN", DQN, model_dir / "dqn_seed_99.zip"),
        ("Soft-PPO", PPO, model_dir / "soft_ppo_seed_99.zip"),
    ]
    for label, cls, path in specs:
        if path.exists():
            controllers.append((label, cls.load(str(path.with_suffix("")), device="cpu")))
    return sorted(controllers, key=lambda item: AGENT_ORDER.index(item[0]) if item[0] in AGENT_ORDER else 99)


def horizon_window_starts(test_len: int, horizon: int, max_windows: int | None = None) -> list[int]:
    starts = list(range(0, max(1, test_len - horizon + 1), horizon)) or [0]
    if max_windows is not None:
        starts = starts[:max_windows]
    return starts


def summarize(rows: list[dict], config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.DataFrame(rows)
    per_window = (
        raw.groupby(["agent", "demand_scenario", "evaluation_horizon", "window"], as_index=False)
        .agg(
            total_cost_lkr=("cost_rs", "sum"),
            shield_activations=("shield_fired", "sum"),
            soc_violations=("tier2_fired", "sum"),
            soc_min=("soc", "min"),
            soc_max=("soc", "max"),
        )
    )
    lkr_per_usd = float(config["currency"]["lkr_per_usd"])
    summary_rows = []
    stats_rows = []
    for keys, group in per_window.groupby(["agent", "demand_scenario", "evaluation_horizon"]):
        agent, scenario, horizon = keys
        values = group["total_cost_lkr"].to_numpy(float)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        if len(values) > 1:
            ci = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
        else:
            ci = 0.0
        summary_rows.append(
            {
                "agent": agent,
                "demand_scenario": scenario,
                "evaluation_horizon": horizon,
                "n_windows": len(values),
                "mean_cost_lkr": mean,
                "mean_cost_usd": lkr_to_usd(mean, lkr_per_usd),
                "std_cost_lkr": std,
                "ci95_low_lkr": mean - ci,
                "ci95_high_lkr": mean + ci,
                "soc_violations": int(group["soc_violations"].sum()),
                "shield_activations": int(group["shield_activations"].sum()),
                "soc_min": float(group["soc_min"].min()),
                "soc_max": float(group["soc_max"].max()),
            }
        )

    summary = pd.DataFrame(summary_rows)
    target = "SQ-DRL PPO"
    for (scenario, horizon), hgroup in per_window.groupby(["demand_scenario", "evaluation_horizon"]):
        target_values = hgroup[hgroup["agent"] == target].sort_values("window")["total_cost_lkr"].to_numpy(float)
        for agent in sorted(hgroup["agent"].unique()):
            values_df = hgroup[hgroup["agent"] == agent].sort_values("window")
            values = values_df["total_cost_lkr"].to_numpy(float)
            p_value = np.nan
            effect = np.nan
            test_name = "reference"
            if agent != target and len(target_values) == len(values) and len(values) > 1:
                diff = values - target_values
                try:
                    _, p_value = stats.wilcoxon(diff, alternative="greater")
                    test_name = "Wilcoxon signed-rank, one-sided"
                except ValueError:
                    _, p_value = stats.ttest_rel(values, target_values, alternative="greater")
                    test_name = "paired t-test, one-sided"
                sd = np.std(diff, ddof=1)
                effect = float(np.mean(diff) / sd) if sd > 0 else np.inf
            stats_rows.append(
                {
                    "agent": agent,
                    "demand_scenario": scenario,
                    "evaluation_horizon": horizon,
                    "test_vs": target,
                    "test": test_name,
                    "p_value": p_value,
                    "effect_size_paired_cohens_d": effect,
                }
            )
    return summary, pd.DataFrame(stats_rows)


def plot_results(raw: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_df = summary[summary["evaluation_horizon"] == "72h"]
    ax = plot_df.pivot_table(index="demand_scenario", columns="agent", values="mean_cost_lkr").reindex(["low", "nominal", "high"]).plot(kind="bar", figsize=(9, 4))
    ax.set_ylabel("Mean cost (LKR)")
    ax.set_xlabel("Demand scenario")
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "demand_sensitivity_cost.png", dpi=300)
    plt.close(ax.figure)

    soc_df = raw[raw["evaluation_horizon"] == "72h"].groupby(["demand_scenario", "step"])["soc"].mean().reset_index()
    ax = soc_df.pivot(index="step", columns="demand_scenario", values="soc")[["low", "nominal", "high"]].plot(figsize=(8, 4))
    ax.set_ylabel("Mean SoC")
    ax.set_xlabel("Step")
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "demand_sensitivity_soc.png", dpi=300)
    plt.close(ax.figure)

    cum = raw[raw["evaluation_horizon"] == "72h"].groupby(["demand_scenario", "agent", "step"])["cost_rs"].mean().groupby(level=[0, 1]).cumsum().reset_index()
    plot_agent = "SQ-DRL PPO" if "SQ-DRL PPO" in set(cum["agent"]) else sorted(cum["agent"].unique())[0]
    cum_pivot = cum[cum["agent"] == plot_agent].pivot(index="step", columns="demand_scenario", values="cost_rs")
    ax = cum_pivot[[c for c in ["low", "nominal", "high"] if c in cum_pivot.columns]].plot(figsize=(8, 4))
    ax.set_ylabel("Mean cumulative cost (LKR)")
    ax.set_xlabel("Step")
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "demand_sensitivity_cumulative_cost.png", dpi=300)
    plt.close(ax.figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None, help="Optional smoke-test limit per horizon/scenario.")
    parser.add_argument("--horizons", nargs="*", default=HORIZON_KEYS)
    args = parser.parse_args()
    base_config = load_config(args.config)
    test_len = len(pd.read_csv(base_config["data"]["split_files"]["test"]))
    controllers = load_controllers(base_config, baselines_only=args.baselines_only)
    all_rows: list[dict] = []

    for scenario in DEMAND_SCENARIOS:
        for horizon_key in args.horizons:
            config = copy.deepcopy(base_config)
            config.setdefault("demand", {})["scenario"] = scenario
            horizon = int(config["evaluation"]["horizons_hours"][horizon_key])
            starts = horizon_window_starts(test_len, horizon, args.max_windows)
            for agent, controller in controllers:
                rows = evaluate_controller(agent, controller, config, window_starts=starts, window_size=horizon)
                for row in rows:
                    row["demand_scenario"] = scenario
                    row["evaluation_horizon"] = horizon_key
                all_rows.extend(rows)

    raw = pd.DataFrame(all_rows)
    Path("results/statistics").mkdir(parents=True, exist_ok=True)
    raw.to_csv("results/statistics/demand_robustness_raw.csv", index=False)
    summary, stats_table = summarize(all_rows, base_config)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    summary.to_csv("results/tables/demand_robustness_results.csv", index=False)
    stats_table.to_csv("results/tables/demand_robustness_statistics.csv", index=False)
    save_config_snapshot(base_config, "results/statistics/demand_robustness.config.json")
    plot_results(raw, summary)
    print(summary.to_string(index=False))
    print(stats_table.to_string(index=False))


if __name__ == "__main__":
    main()
