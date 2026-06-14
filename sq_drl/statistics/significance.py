from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from sq_drl.utils.config import load_config, save_config_snapshot
from sq_drl.utils.currency import lkr_to_usd


def _ci95(values: np.ndarray) -> tuple[float, float]:
    if len(values) < 2:
        return float(values[0]), float(values[0])
    mean = float(np.mean(values))
    half = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean - half, mean + half


def _cohens_d_paired(baseline: np.ndarray, target: np.ndarray) -> float:
    diff = baseline - target
    sd = np.std(diff, ddof=1)
    return float(np.mean(diff) / sd) if sd > 0 else float("inf")


def generate_significance_table(raw_csv: str | Path, config: dict, target_agent: str = "SQ-DRL PPO") -> pd.DataFrame:
    df = pd.read_csv(raw_csv)
    if {"agent", "window", "cost_rs"}.issubset(df.columns):
        per_window = df.groupby(["agent", "window"], as_index=False)["cost_rs"].sum()
        value_col = "cost_rs"
    else:
        per_window = df.copy()
        value_col = "total_cost_rs"

    target = per_window[per_window["agent"] == target_agent].sort_values("window")
    if target.empty:
        raise ValueError(f"Target agent not found: {target_agent}")

    lkr_per_usd = float(config["currency"]["lkr_per_usd"])
    rows = []
    for agent in sorted(per_window["agent"].unique()):
        values = per_window[per_window["agent"] == agent].sort_values("window")
        merged = target[["window", value_col]].merge(
            values[["window", value_col]], on="window", suffixes=("_target", "_baseline")
        )
        baseline_vals = merged[f"{value_col}_baseline"].to_numpy(float)
        target_vals = merged[f"{value_col}_target"].to_numpy(float)
        ci_low, ci_high = _ci95(baseline_vals)
        if agent == target_agent:
            p_value = np.nan
            effect = np.nan
            test = "reference"
        else:
            diff = baseline_vals - target_vals
            try:
                _, p_value = stats.wilcoxon(diff, alternative="greater")
                test = "Wilcoxon signed-rank, one-sided"
            except ValueError:
                _, p_value = stats.ttest_rel(baseline_vals, target_vals, alternative="greater")
                test = "paired t-test, one-sided"
            effect = _cohens_d_paired(baseline_vals, target_vals)
        mean_lkr = float(np.mean(baseline_vals))
        rows.append(
            {
                "agent": agent,
                "n_windows": len(baseline_vals),
                "mean_cost_lkr": mean_lkr,
                "mean_cost_usd": lkr_to_usd(mean_lkr, lkr_per_usd),
                "std_cost_lkr": float(np.std(baseline_vals, ddof=1)) if len(baseline_vals) > 1 else 0.0,
                "ci95_low_lkr": ci_low,
                "ci95_high_lkr": ci_high,
                "test_vs_target": test,
                "p_value_one_sided_baseline_greater": p_value,
                "cohens_d_paired": effect,
                "lkr_per_usd": lkr_per_usd,
                "currency_rate_date": config["currency"]["rate_date"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--input", default="results/statistics/eval_all_agents_raw.csv")
    parser.add_argument("--target", default="SQ-DRL PPO")
    parser.add_argument("--output", default="results/tables/table_statistical_significance.csv")
    args = parser.parse_args()
    config = load_config(args.config)
    table = generate_significance_table(args.input, config, args.target)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    save_config_snapshot(config, out.with_suffix(".config.json"))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
