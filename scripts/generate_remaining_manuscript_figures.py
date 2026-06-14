from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def corrected_demand_soc() -> None:
    df = pd.read_csv("results/tables/final_evaluation_seeded_results.csv")
    # Use 72h windows for a readable SoC trajectory and average over the five
    # SQ-DRL PPO seeds. Values are terminal SoC after each corrected evaluation
    # window, not hourly state traces.
    plot = (
        df[(df["agent"] == "SQ-DRL PPO") & (df["evaluation_horizon"] == "72h")]
        .groupby(["demand_scenario", "window_start"], as_index=False)
        .agg(terminal_soc=("terminal_soc", "mean"))
        .sort_values(["demand_scenario", "window_start"])
    )
    colors = {"low": "#147a63", "nominal": "#2f5d8c", "high": "#9b3d30"}
    plt.figure(figsize=(9.0, 4.8))
    for scenario in ["low", "nominal", "high"]:
        g = plot[plot["demand_scenario"] == scenario].reset_index(drop=True)
        plt.plot(g.index + 1, g["terminal_soc"], label=scenario.title(), color=colors[scenario], linewidth=1.8)
    plt.axhline(0.05, color="#333333", linestyle="--", linewidth=0.9)
    plt.axhline(0.95, color="#333333", linestyle="--", linewidth=0.9)
    plt.xlabel("Corrected 72h test windows")
    plt.ylabel("Mean terminal SoC")
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False, ncol=3)
    savefig(FIG_DIR / "corrected_demand_robustness_soc_trajectories.png")


def corrected_edge_closed_loop() -> None:
    edge = pd.read_csv("results/edge_validation/edge_closed_loop.csv")
    config = json.loads(Path("configs/default.json").read_text(encoding="utf-8"))
    initial_soc = float(config["battery"]["initial_soc"])
    penalty_per_soc = float(config["environment"]["terminal_soc_penalty_rs_per_soc"])

    # Keep the original edge closed-loop physics trace. For cumulative cost,
    # apply the corrected methodology by adding terminal SoC penalty exactly
    # once at the end of each agent/window trajectory.
    rows = []
    for (agent, window), group in edge.groupby(["agent", "window"], sort=False):
        group = group.sort_values("step").copy()
        cumulative = group["cost_rs"].cumsum().to_list()
        terminal_soc = float(group["soc"].iloc[-1])
        terminal_penalty = max(0.0, initial_soc - terminal_soc) * penalty_per_soc
        if cumulative:
            cumulative[-1] += terminal_penalty
        group["corrected_cumulative_cost_rs"] = cumulative
        group["corrected_terminal_penalty_rs"] = 0.0
        if len(group):
            group.loc[group.index[-1], "corrected_terminal_penalty_rs"] = terminal_penalty
        rows.append(group)
    corrected = pd.concat(rows, ignore_index=True)
    corrected.to_csv("results/edge_validation/corrected_edge_closed_loop_for_figures.csv", index=False)

    plt.figure(figsize=(9.0, 4.8))
    for agent, group in corrected.groupby("agent", sort=False):
        g = group.sort_values(["window", "step"]).reset_index(drop=True)
        plt.plot(g.index + 1, g["soc"], label=agent, linewidth=1.6)
    plt.axhline(0.05, color="#333333", linestyle="--", linewidth=0.9)
    plt.axhline(0.95, color="#333333", linestyle="--", linewidth=0.9)
    plt.xlabel("Edge closed-loop step")
    plt.ylabel("SoC")
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False)
    savefig(FIG_DIR / "corrected_edge_closed_loop_soc.png")

    plt.figure(figsize=(9.0, 4.8))
    for agent, group in corrected.groupby("agent", sort=False):
        g = group.sort_values(["window", "step"]).reset_index(drop=True)
        plt.plot(g.index + 1, g["corrected_cumulative_cost_rs"], label=agent, linewidth=1.8)
    plt.xlabel("Edge closed-loop step")
    plt.ylabel("Corrected cumulative cost (LKR)")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False)
    savefig(FIG_DIR / "corrected_edge_closed_loop_cumulative_cost.png")


def main() -> None:
    corrected_demand_soc()
    corrected_edge_closed_loop()
    print("Generated:")
    print(FIG_DIR / "corrected_demand_robustness_soc_trajectories.png")
    print(FIG_DIR / "corrected_edge_closed_loop_soc.png")
    print(FIG_DIR / "corrected_edge_closed_loop_cumulative_cost.png")


if __name__ == "__main__":
    main()
