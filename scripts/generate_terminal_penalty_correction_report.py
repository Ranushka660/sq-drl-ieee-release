from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def ranking(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("agent", as_index=False)
        .agg(
            mean_cost_lkr=("cost_lkr", "mean"),
            total_soc_violations=("soc_violations", "sum"),
            total_shield_activations=("shield_activations", "sum"),
            mean_terminal_deficit=("terminal_soc_deficit", "mean"),
        )
        .sort_values("mean_cost_lkr")
        .reset_index(drop=True)
    )


def significance_overview(path: Path) -> str:
    if not path.exists():
        return "Corrected statistical significance table not found."
    df = pd.read_csv(path)
    if df.empty:
        return "Corrected statistical significance table is empty."
    rows = []
    for _, row in df[df["compare_against"] == "SQ-DRL PPO"].iterrows():
        rows.append(
            f"- {row['demand_scenario']} / {row['evaluation_horizon']} / {row['agent']}: "
            f"p={row['p_value']}, effect={row['effect_size']}"
        )
    return "\n".join(rows[:40]) if rows else "No comparator rows found."


def table_md(df: pd.DataFrame) -> str:
    display = df.copy()
    display["rank"] = range(1, len(display) + 1)
    display = display[["rank", "agent", "mean_cost_lkr", "total_soc_violations", "total_shield_activations", "mean_terminal_deficit"]]
    return dataframe_to_markdown(display)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in headers:
            value = row[col]
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="results/tables/pre_terminal_penalty_fix/final_evaluation_seeded_results.csv")
    parser.add_argument("--corrected", default="results/tables/final_evaluation_seeded_results.csv")
    parser.add_argument("--stats", default="results/tables/final_statistical_significance.csv")
    parser.add_argument("--output", default="reports/terminal_penalty_correction_report.md")
    args = parser.parse_args()

    old_path = Path(args.old)
    corrected_path = Path(args.corrected)
    if not old_path.exists():
        raise FileNotFoundError(f"Old pre-correction table not found: {old_path}")
    if not corrected_path.exists():
        raise FileNotFoundError(f"Corrected table not found: {corrected_path}")

    old = pd.read_csv(old_path)
    corrected = pd.read_csv(corrected_path)
    old_rank = ranking(old)
    corrected_rank = ranking(corrected)
    merged = old_rank[["agent", "mean_cost_lkr"]].merge(
        corrected_rank[["agent", "mean_cost_lkr"]], on="agent", suffixes=("_old", "_corrected")
    )
    merged["absolute_change_lkr"] = merged["mean_cost_lkr_corrected"] - merged["mean_cost_lkr_old"]
    merged["relative_change_pct"] = (merged["absolute_change_lkr"] / merged["mean_cost_lkr_old"]) * 100.0

    lines = [
        "# Terminal Penalty Correction Report",
        "",
        "## Root Cause",
        "",
        "The environment was configured with 168-hour training episodes. `MicrogridEnv.step()` applies the terminal SoC penalty when `episode_step >= episode_length`. The final evaluation script rolled out 30-day, 90-day, and 180-day windows without resetting at the 168-hour training episode boundary, so the terminal SoC penalty could be applied repeatedly after hour 168.",
        "",
        "## Correction Applied",
        "",
        "Training remains unchanged. The final evaluation script now disables the environment's training-episode terminal SoC penalty during long closed-loop evaluation and applies the cyclic terminal SoC penalty exactly once at the end of each reported evaluation window. This matches the scientific interpretation of the 72h/30d/90d/180d horizons as evaluation windows.",
        "",
        "## Old Ranking",
        "",
        table_md(old_rank),
        "",
        "## Corrected Ranking",
        "",
        table_md(corrected_rank),
        "",
        "## Cost Change After Correction",
        "",
        dataframe_to_markdown(merged),
        "",
        "## Effect On Statistical Significance",
        "",
        significance_overview(Path(args.stats)),
        "",
        "## IEEE Access Recommendation",
        "",
        "Use the corrected ranking in the IEEE Access paper. The pre-correction ranking should not be reported as a final result because it mixes 168-hour training episode termination semantics with longer evaluation-window rollouts.",
        "",
        "## Reproducibility",
        "",
        "- Old table: `" + old_path.as_posix() + "`",
        "- Corrected table: `" + corrected_path.as_posix() + "`",
        "- Corrected statistics: `" + Path(args.stats).as_posix() + "`",
    ]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved terminal penalty correction report: {out}")


if __name__ == "__main__":
    main()
