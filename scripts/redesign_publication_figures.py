from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd


FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

AGENT_ORDER = ["MPC", "SQ-DRL PPO", "Rule-Based", "Soft-PPO", "DQN"]
AGENT_COLORS = {
    "MPC": "#2f5d8c",
    "SQ-DRL PPO": "#147a63",
    "Rule-Based": "#7a6f2b",
    "Soft-PPO": "#8b4a8f",
    "DQN": "#9b3d30",
}
SCENARIO_ORDER = ["low", "nominal", "high"]
SCENARIO_LABELS = {"low": "Low", "nominal": "Nominal", "high": "High"}
SCENARIO_COLORS = {"low": "#147a63", "nominal": "#2f5d8c", "high": "#9b3d30"}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "figure.dpi": 160,
            "savefig.dpi": 600,
        }
    )


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close()


def ordered_agents(values) -> list[str]:
    present = set(values)
    return [agent for agent in AGENT_ORDER if agent in present]


def redesign_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, w, h, text, fc, ec="#4a5568", lw=1.2, fs=9):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.018,rounding_size=0.018",
            linewidth=lw,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1a202c")
        return rect

    def arrow(x1, y1, x2, y2, label="", color="#2d3748", rad=0.0):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=1.4,
                color=color,
                shrinkA=6,
                shrinkB=6,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, label, ha="center", va="center", fontsize=8, color=color)

    # Context bands keep the deployment boundary visible without crowding the flow.
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.26, 0.12),
            0.53,
            0.72,
            boxstyle="round,pad=0.012",
            facecolor="#eef4fb",
            edgecolor="#b7c6d8",
            lw=1.0,
            linestyle="--",
        )
    )
    ax.text(0.525, 0.80, "Raspberry Pi Deployment", ha="center", va="center", fontsize=10, fontweight="bold", color="#2b6cb0")

    obs = box(0.05, 0.56, 0.16, 0.15, "Observation\nPV, load, SoC,\ntariff", "#d9ead3", fs=8)
    policy = box(0.30, 0.56, 0.16, 0.15, "PPO Policy\nFP32 / INT8\nONNX", "#dbeafe", fs=8)
    shield = box(
        0.57,
        0.54,
        0.19,
        0.19,
        "Next-State\nSafety Shield\nprojects action if\nSoC$_{t+1}\\notin[0.05,0.95]$",
        "#fdecc8",
        ec="#b7791f",
        lw=1.6,
        fs=7.2,
    )
    returned = box(0.82, 0.56, 0.13, 0.15, "Returned\nSafe Action", "#fff3cd", ec="#b7791f", lw=1.4, fs=8)
    env = box(0.82, 0.25, 0.13, 0.14, "Microgrid\nenvironment\nphysics", "#d9ead3", fs=7.6)
    api = box(0.36, 0.23, 0.18, 0.12, "Edge API\nraw, safe,\nshield, latency", "#e0ecff", fs=7.4)

    arrow(0.21, 0.635, 0.30, 0.635, "Observation")
    arrow(0.46, 0.635, 0.57, 0.635, "Raw Action")
    arrow(0.76, 0.635, 0.82, 0.635, "Shielded Action", color="#975a16")
    arrow(0.885, 0.56, 0.885, 0.39, "Safe Action", color="#975a16")
    arrow(0.82, 0.25, 0.13, 0.56, "", rad=-0.42)
    ax.text(0.47, 0.12, "Next state feedback", ha="center", va="center", fontsize=8, color="#2d3748")
    arrow(0.45, 0.56, 0.45, 0.35, "", color="#2b6cb0")
    ax.text(0.38, 0.44, "inference", ha="center", va="center", fontsize=8, color="#2b6cb0")
    arrow(0.54, 0.29, 0.60, 0.54, "", color="#2b6cb0", rad=-0.16)
    ax.text(0.61, 0.40, "shield call", ha="center", va="center", fontsize=8, color="#2b6cb0")

    ax.text(0.5, 0.95, "SQ-DRL edge-safe inference pipeline", ha="center", va="center", fontsize=13, fontweight="bold")
    plt.savefig(FIG_DIR / "block-diagram.jpg", dpi=600, bbox_inches="tight")
    plt.savefig(FIG_DIR / "block-diagram.pdf", dpi=600, bbox_inches="tight")
    plt.close()


def redesign_cumulative_cost(final: pd.DataFrame) -> None:
    logical = (
        final.groupby(["agent", "demand_scenario", "evaluation_horizon", "window_start", "window_end"], as_index=False)
        .agg(cost_lkr=("cost_lkr", "mean"))
        .sort_values(["demand_scenario", "evaluation_horizon", "window_start", "agent"])
    )
    plt.figure(figsize=(7.2, 3.6))
    for agent in ordered_agents(logical["agent"].unique()):
        g = logical[logical["agent"] == agent].reset_index(drop=True)
        plt.plot(g.index + 1, g["cost_lkr"].cumsum() / 1e6, label=agent, color=AGENT_COLORS[agent], linewidth=1.8)
    plt.xlabel("Ordered final evaluation windows")
    plt.ylabel("Cumulative mean cost (million LKR)")
    plt.grid(axis="y", alpha=0.22, linewidth=0.7)
    plt.legend(frameon=False, ncol=3, loc="upper left")
    savefig(FIG_DIR / "corrected_cumulative_cost_comparison.png")


def redesign_terminal_soc(final: pd.DataFrame) -> None:
    soc = (
        final.groupby(["agent", "demand_scenario", "evaluation_horizon", "window_start", "window_end"], as_index=False)
        .agg(terminal_soc=("terminal_soc", "mean"))
        .sort_values(["demand_scenario", "evaluation_horizon", "window_start", "agent"])
    )
    plt.figure(figsize=(7.2, 3.6))
    for agent in ordered_agents(soc["agent"].unique()):
        g = soc[soc["agent"] == agent].reset_index(drop=True)
        plt.plot(g.index + 1, g["terminal_soc"], label=agent, color=AGENT_COLORS[agent], linewidth=1.2, alpha=0.9)
    plt.axhline(0.05, color="#222222", linestyle="--", linewidth=0.8)
    plt.axhline(0.95, color="#222222", linestyle="--", linewidth=0.8)
    plt.text(2, 0.955, "SoC max", ha="left", va="bottom", fontsize=7)
    plt.text(2, 0.055, "SoC min", ha="left", va="bottom", fontsize=7)
    plt.xlabel("Ordered final evaluation windows")
    plt.ylabel("Mean terminal SoC")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.22, linewidth=0.7)
    plt.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.72, 1.01))
    savefig(FIG_DIR / "corrected_soc_trajectory_comparison.png")


def redesign_cost_distribution(final: pd.DataFrame) -> None:
    agents = ordered_agents(final["agent"].unique())
    data = [final[final["agent"] == agent]["cost_lkr"].to_numpy(float) for agent in agents]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    box = ax.boxplot(data, tick_labels=agents, patch_artist=True, showfliers=False)
    for patch, agent in zip(box["boxes"], agents):
        patch.set_facecolor(AGENT_COLORS[agent])
        patch.set_alpha(0.78)
    ax.set_ylabel("Window cost (LKR)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    savefig(FIG_DIR / "corrected_cost_distribution_comparison.png")


def redesign_action_distribution(summary: pd.DataFrame) -> None:
    action_cols = ["action_charge_count", "action_discharge_count", "action_idle_count"]
    totals = summary.groupby("agent", as_index=False)[action_cols].sum()
    agents = ordered_agents(totals["agent"].unique())
    labels = ["Charge", "Discharge", "Idle"]
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    y = np.arange(len(agents))
    left = np.zeros(len(agents))
    for col, label, color in zip(action_cols, labels, colors):
        vals = np.array([float(totals.loc[totals["agent"] == agent, col].iloc[0]) for agent in agents])
        den = np.array([float(totals.loc[totals["agent"] == agent, action_cols].sum(axis=1).iloc[0]) for agent in agents])
        shares = vals / np.maximum(1.0, den)
        ax.barh(y, shares, left=left, label=label, color=color)
        left += shares
    ax.set_yticks(y, agents)
    ax.set_xlabel("Action share")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    savefig(FIG_DIR / "corrected_action_distribution_comparison.png")


def redesign_demand_robustness(final: pd.DataFrame, summary: pd.DataFrame) -> None:
    agg = summary.groupby(["agent", "demand_scenario"], as_index=False).agg(mean_cost_lkr=("mean_cost_lkr", "mean"))
    agents = ordered_agents(agg["agent"].unique())
    x = np.arange(len(SCENARIO_ORDER))
    width = 0.15

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    handles = []
    labels = []
    for idx, agent in enumerate(agents):
        vals = [
            float(agg[(agg["agent"] == agent) & (agg["demand_scenario"] == scenario)]["mean_cost_lkr"].mean()) / 1000.0
            for scenario in SCENARIO_ORDER
        ]
        bars = ax.bar(x + (idx - 2) * width, vals, width=width, label=agent, color=AGENT_COLORS[agent])
        handles.append(bars[0])
        labels.append(agent)
    ax.set_xticks(x, [SCENARIO_LABELS[s] for s in SCENARIO_ORDER])
    ax.set_xlabel("Demand scenario")
    ax.set_ylabel("Mean cost (thousand LKR)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.set_title("(a) Demand robustness cost", loc="left", fontweight="bold", pad=8)

    ax = axes[1]
    plot = final[(final["agent"] == "SQ-DRL PPO") & (final["evaluation_horizon"] == "72h")]
    data = [plot[plot["demand_scenario"] == s]["terminal_soc"].to_numpy(float) for s in SCENARIO_ORDER]
    bp = ax.boxplot(data, tick_labels=[SCENARIO_LABELS[s] for s in SCENARIO_ORDER], patch_artist=True, showfliers=False)
    for patch, s in zip(bp["boxes"], SCENARIO_ORDER):
        patch.set_facecolor(SCENARIO_COLORS[s])
        patch.set_alpha(0.78)
    ax.axhline(0.05, color="#222222", linestyle="--", linewidth=0.8)
    ax.axhline(0.95, color="#222222", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Demand scenario")
    ax.set_ylabel("SQ-DRL terminal SoC")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.set_title("(b) Safety / terminal SoC", loc="left", fontweight="bold", pad=8)

    fig.legend(handles, labels, frameon=False, ncol=len(labels), loc="upper center", bbox_to_anchor=(0.5, 0.985))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86), w_pad=2.0)
    plt.savefig(FIG_DIR / "corrected_demand_robustness_comparison.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # Keep the old filename as a readable companion image for backward compatibility.
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for scenario in SCENARIO_ORDER:
        g = (
            plot[plot["demand_scenario"] == scenario]
            .groupby("window_start", as_index=False)
            .agg(terminal_soc=("terminal_soc", "mean"))
            .sort_values("window_start")
            .reset_index(drop=True)
        )
        ax.plot(g.index + 1, g["terminal_soc"], label=SCENARIO_LABELS[scenario], color=SCENARIO_COLORS[scenario], linewidth=1.2)
    ax.axhline(0.05, color="#222222", linestyle="--", linewidth=0.8)
    ax.axhline(0.95, color="#222222", linestyle="--", linewidth=0.8)
    ax.set_xlabel("72-hour test windows")
    ax.set_ylabel("Mean terminal SoC")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False, ncol=3)
    savefig(FIG_DIR / "corrected_demand_robustness_soc_trajectories.png")


def redesign_quantization() -> None:
    agreement = pd.read_csv("results/statistics/fp32_vs_int8.csv").set_index("metric")["value"].astype(float)
    safety = pd.read_csv("results/tables/table_quantization_safety.csv").iloc[0]
    labels = ["Agreement", "Raw\ndisagreement", "Post-shield\nviolation"]
    vals = [agreement["agreement_pct"], float(safety["disagreement_pct"]), float(safety["post_shield_violation_pct"])]
    sizes = [agreement["fp32_size_kb"], agreement["int8_size_kb"]]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    bars = ax.bar(labels, vals, color=["#147a63", "#b56b2b", "#9b3d30"])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 1.0) + 1.0, f"{val:.3f}%", ha="center", va="bottom", fontsize=7)
    ax.set_title("(a) Action consistency", loc="left", fontweight="bold", pad=8)

    ax = axes[1]
    bars = ax.bar(["FP32", "INT8"], sizes, color=["#2f5d8c", "#147a63"])
    ax.set_ylabel("Model size (KB)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    for bar, val in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("(b) Size reduction", loc="left", fontweight="bold", pad=8)
    savefig(FIG_DIR / "corrected_quantization_agreement.png")


def redesign_edge_latency() -> None:
    pi = pd.read_csv("results/tables/pi_fp32_vs_int8.csv")
    labels = ["Mean", "P95", "P99"]
    cols = ["server_mean_ms", "server_p95_ms", "server_p99_ms"]
    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for idx, model in enumerate(["FP32", "INT8"]):
        row = pi[pi["model_type"] == model].iloc[0]
        vals = [float(row[c]) for c in cols]
        ax.bar(x + (idx - 0.5) * width, vals, width, label=model, color=["#2f5d8c", "#147a63"][idx])
    ax.set_xticks(x, labels)
    ax.set_ylabel("Server-side latency (ms)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False)
    savefig(FIG_DIR / "corrected_edge_latency_distribution.png")


def edge_with_window_cost() -> pd.DataFrame:
    edge = pd.read_csv("results/edge_validation/corrected_edge_closed_loop_for_figures.csv")
    rows = []
    for (agent, window), group in edge.groupby(["agent", "window"], sort=False):
        g = group.sort_values("step").copy()
        if "corrected_cumulative_cost_rs" in g.columns:
            g["window_cumulative_cost_lkr"] = g["corrected_cumulative_cost_rs"]
        else:
            g["window_cumulative_cost_lkr"] = g["cost_rs"].cumsum()
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def redesign_edge_closed_loop() -> None:
    edge = edge_with_window_cost()
    rep = edge[edge["window"] == 0].copy()
    rep = rep[rep["step"] < 72]

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    colors = {"FP32_ONNX": "#2f5d8c", "INT8_ONNX": "#f58518"}
    labels = {"FP32_ONNX": "FP32 ONNX", "INT8_ONNX": "INT8 ONNX"}
    for agent, group in rep.groupby("agent", sort=False):
        g = group.sort_values("step")
        ax.plot(g["step"], g["soc"], label=labels.get(agent, agent), color=colors.get(agent, None), linewidth=1.4, alpha=0.9)
    ax.axhline(0.05, color="#222222", linestyle="--", linewidth=0.8)
    ax.axhline(0.95, color="#222222", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Representative edge window step (hour)")
    ax.set_ylabel("SoC")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01))
    savefig(FIG_DIR / "corrected_edge_closed_loop_soc.png")

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for agent, group in rep.groupby("agent", sort=False):
        g = group.sort_values("step")
        ax.plot(g["step"], g["window_cumulative_cost_lkr"], label=labels.get(agent, agent), color=colors.get(agent, None), linewidth=1.5, alpha=0.9)
    ax.set_xlabel("Representative edge window step (hour)")
    ax.set_ylabel("Cumulative cost (LKR)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False)
    savefig(FIG_DIR / "corrected_edge_closed_loop_cumulative_cost.png")


def main() -> None:
    style()
    final = pd.read_csv("results/tables/final_evaluation_seeded_results.csv")
    summary = pd.read_csv("results/tables/final_evaluation_summary.csv")
    redesign_architecture()
    redesign_cumulative_cost(final)
    redesign_terminal_soc(final)
    redesign_cost_distribution(final)
    redesign_action_distribution(summary)
    redesign_demand_robustness(final, summary)
    redesign_quantization()
    redesign_edge_latency()
    redesign_edge_closed_loop()
    print("Redesigned publication figures written to results/figures")


if __name__ == "__main__":
    main()
