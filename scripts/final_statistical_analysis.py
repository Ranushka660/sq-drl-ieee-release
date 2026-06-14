from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.utils.config import load_config, save_config_snapshot
from sq_drl.utils.currency import lkr_to_usd


TARGET_AGENT = "SQ-DRL PPO"
COMPARATORS = ["MPC", "Rule-Based", "DQN", "Soft-PPO"]


def ci95(values: np.ndarray) -> tuple[float, float]:
    if len(values) == 0:
        return np.nan, np.nan
    mean = float(np.mean(values))
    if len(values) == 1:
        return mean, mean
    half_width = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean - half_width, mean + half_width


def effect_size_independent(comparator: np.ndarray, target: np.ndarray) -> float:
    if len(comparator) < 2 or len(target) < 2:
        return np.nan
    n1 = len(comparator)
    n2 = len(target)
    pooled_num = (n1 - 1) * np.var(comparator, ddof=1) + (n2 - 1) * np.var(target, ddof=1)
    pooled_den = n1 + n2 - 2
    if pooled_den <= 0:
        return np.nan
    pooled_sd = float(np.sqrt(pooled_num / pooled_den))
    return float((np.mean(comparator) - np.mean(target)) / pooled_sd) if pooled_sd > 0 else np.inf


def effect_size_paired(comparator: np.ndarray, target: np.ndarray) -> float:
    diff = comparator - target
    if len(diff) < 2:
        return np.nan
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 0 else np.inf


def paired_values(df: pd.DataFrame, agent: str) -> tuple[np.ndarray, np.ndarray, str]:
    target = df[df["agent"] == TARGET_AGENT]
    comp = df[df["agent"] == agent]
    if agent in {"DQN", "Soft-PPO"}:
        merged = target.merge(
            comp,
            on=["seed", "window_start", "window_end"],
            suffixes=("_target", "_comp"),
        )
        if not merged.empty:
            return (
                merged["cost_lkr_comp"].to_numpy(float),
                merged["cost_lkr_target"].to_numpy(float),
                "paired-by-seed-and-window",
            )
    merged = target.groupby(["window_start", "window_end"], as_index=False)["cost_lkr"].mean().merge(
        comp.groupby(["window_start", "window_end"], as_index=False)["cost_lkr"].mean(),
        on=["window_start", "window_end"],
        suffixes=("_target", "_comp"),
    )
    if not merged.empty:
        return (
            merged["cost_lkr_comp"].to_numpy(float),
            merged["cost_lkr_target"].to_numpy(float),
            "paired-by-window-mean",
        )
    return comp["cost_lkr"].to_numpy(float), target["cost_lkr"].to_numpy(float), "independent"


def p_value_and_effect(comparator: np.ndarray, target: np.ndarray, pairing: str) -> tuple[str, float, float]:
    if len(comparator) == 0 or len(target) == 0:
        return "insufficient-data", np.nan, np.nan
    if pairing.startswith("paired") and len(comparator) == len(target) and len(comparator) > 1:
        diff = comparator - target
        try:
            _, p_value = stats.wilcoxon(diff, alternative="greater")
            test_name = "Wilcoxon signed-rank, one-sided"
        except ValueError:
            _, p_value = stats.ttest_rel(comparator, target, alternative="greater")
            test_name = "paired t-test, one-sided"
        return test_name, float(p_value), effect_size_paired(comparator, target)
    if len(comparator) > 1 and len(target) > 1:
        _, p_value = stats.mannwhitneyu(comparator, target, alternative="greater")
        return "Mann-Whitney U, one-sided", float(p_value), effect_size_independent(comparator, target)
    return "insufficient-data", np.nan, np.nan


def generate_table(input_csv: str | Path, config: dict) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    required = {"agent", "demand_scenario", "evaluation_horizon", "cost_lkr"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {input_csv}: {sorted(missing)}")
    lkr_per_usd = float(config["currency"]["lkr_per_usd"])
    rows = []
    group_cols = ["demand_scenario", "evaluation_horizon"]
    for (scenario, horizon), group in df.groupby(group_cols):
        target_values = group[group["agent"] == TARGET_AGENT]["cost_lkr"].to_numpy(float)
        if len(target_values) == 0:
            continue
        target_ci = ci95(target_values)
        rows.append(
            {
                "agent": TARGET_AGENT,
                "compare_against": "reference",
                "demand_scenario": scenario,
                "evaluation_horizon": horizon,
                "n_observations": len(target_values),
                "mean_cost_lkr": float(np.mean(target_values)),
                "mean_cost_usd": lkr_to_usd(float(np.mean(target_values)), lkr_per_usd),
                "std_cost_lkr": float(np.std(target_values, ddof=1)) if len(target_values) > 1 else 0.0,
                "ci95_low_lkr": target_ci[0],
                "ci95_high_lkr": target_ci[1],
                "test": "reference",
                "pairing": "reference",
                "p_value": np.nan,
                "effect_size": np.nan,
                "effect_size_definition": "positive means comparator cost exceeds SQ-DRL PPO cost",
            }
        )
        for agent in COMPARATORS:
            if agent not in set(group["agent"]):
                continue
            values = group[group["agent"] == agent]["cost_lkr"].to_numpy(float)
            bounds = ci95(values)
            comparator_values, paired_target_values, pairing = paired_values(group, agent)
            test_name, p_value, effect = p_value_and_effect(comparator_values, paired_target_values, pairing)
            rows.append(
                {
                    "agent": agent,
                    "compare_against": TARGET_AGENT,
                    "demand_scenario": scenario,
                    "evaluation_horizon": horizon,
                    "n_observations": len(values),
                    "mean_cost_lkr": float(np.mean(values)),
                    "mean_cost_usd": lkr_to_usd(float(np.mean(values)), lkr_per_usd),
                    "std_cost_lkr": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "ci95_low_lkr": bounds[0],
                    "ci95_high_lkr": bounds[1],
                    "test": test_name,
                    "pairing": pairing,
                    "p_value": p_value,
                    "effect_size": effect,
                    "effect_size_definition": "positive means comparator cost exceeds SQ-DRL PPO cost",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--input", default="results/tables/final_evaluation_seeded_results.csv")
    parser.add_argument("--output", default="results/tables/final_statistical_significance.csv")
    args = parser.parse_args()
    config = load_config(args.config)
    table = generate_table(args.input, config)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    save_config_snapshot(config, out.with_suffix(".config.json"))
    print(f"Saved final statistical significance table: {out}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
