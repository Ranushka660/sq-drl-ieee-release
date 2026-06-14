from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


AGENT_ORDER = ["MPC", "SQ-DRL PPO", "Rule-Based", "Soft-PPO", "DQN"]
AGENT_COLORS = {
    "MPC": "#2f5d8c",
    "SQ-DRL PPO": "#147a63",
    "Rule-Based": "#7a6f2b",
    "Soft-PPO": "#8b4a8f",
    "DQN": "#9b3d30",
}
CORRECTED_FIGURES = {
    "corrected_cumulative_cost_comparison.png": "Corrected cumulative cost comparison",
    "corrected_soc_trajectory_comparison.png": "Corrected terminal SoC trajectory comparison",
    "corrected_demand_robustness_comparison.png": "Corrected demand robustness comparison",
    "corrected_action_distribution_comparison.png": "Corrected action distribution comparison",
    "corrected_cost_distribution_comparison.png": "Corrected cost distribution comparison",
    "corrected_quantization_agreement.png": "Quantization agreement",
    "corrected_edge_latency_distribution.png": "Edge latency distribution",
}
KNOWN_STALE_PATTERNS = [
    "fig6_",
    "demand_sensitivity_",
    "forensic_",
    "72-hours-load-balancing",
]


def ordered_agents(values) -> list[str]:
    present = set(values)
    return [agent for agent in AGENT_ORDER if agent in present]


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_cumulative_cost(df: pd.DataFrame, fig_dir: Path) -> None:
    logical = (
        df.groupby(["agent", "demand_scenario", "evaluation_horizon", "window_start", "window_end"], as_index=False)
        .agg(cost_lkr=("cost_lkr", "mean"))
        .sort_values(["demand_scenario", "evaluation_horizon", "window_start", "agent"])
    )
    plt.figure(figsize=(8.8, 4.8))
    for agent in ordered_agents(logical["agent"].unique()):
        g = logical[logical["agent"] == agent].copy().reset_index(drop=True)
        plt.plot(g.index + 1, g["cost_lkr"].cumsum(), label=agent, color=AGENT_COLORS[agent], linewidth=2)
    plt.xlabel("Ordered corrected evaluation windows")
    plt.ylabel("Cumulative mean cost (LKR)")
    plt.legend(frameon=False, ncol=2)
    plt.grid(axis="y", alpha=0.25)
    savefig(fig_dir / "corrected_cumulative_cost_comparison.png")


def plot_soc_trajectory(df: pd.DataFrame, fig_dir: Path) -> None:
    soc = (
        df.groupby(["agent", "demand_scenario", "evaluation_horizon", "window_start", "window_end"], as_index=False)
        .agg(terminal_soc=("terminal_soc", "mean"))
        .sort_values(["demand_scenario", "evaluation_horizon", "window_start", "agent"])
    )
    plt.figure(figsize=(8.8, 4.8))
    for agent in ordered_agents(soc["agent"].unique()):
        g = soc[soc["agent"] == agent].copy().reset_index(drop=True)
        plt.plot(g.index + 1, g["terminal_soc"], label=agent, color=AGENT_COLORS[agent], linewidth=1.8)
    plt.axhline(0.05, color="#333333", linestyle="--", linewidth=0.9)
    plt.axhline(0.95, color="#333333", linestyle="--", linewidth=0.9)
    plt.xlabel("Ordered corrected evaluation windows")
    plt.ylabel("Mean terminal SoC")
    plt.ylim(0.0, 1.0)
    plt.legend(frameon=False, ncol=2)
    plt.grid(axis="y", alpha=0.25)
    savefig(fig_dir / "corrected_soc_trajectory_comparison.png")


def plot_demand_robustness(summary: pd.DataFrame, fig_dir: Path) -> None:
    demand_order = ["low", "nominal", "high"]
    agg = summary.groupby(["agent", "demand_scenario"], as_index=False).agg(mean_cost_lkr=("mean_cost_lkr", "mean"))
    x = np.arange(len(demand_order))
    agents = ordered_agents(agg["agent"].unique())
    width = 0.14
    plt.figure(figsize=(9.2, 4.8))
    for idx, agent in enumerate(agents):
        vals = [
            float(agg[(agg["agent"] == agent) & (agg["demand_scenario"] == scenario)]["mean_cost_lkr"].mean())
            for scenario in demand_order
        ]
        plt.bar(x + (idx - 2) * width, vals, width=width, label=agent, color=AGENT_COLORS[agent])
    plt.xticks(x, ["Low", "Nominal", "High"])
    plt.xlabel("Demand scenario")
    plt.ylabel("Mean corrected cost (LKR)")
    plt.legend(frameon=False, ncol=3)
    plt.grid(axis="y", alpha=0.25)
    savefig(fig_dir / "corrected_demand_robustness_comparison.png")


def plot_action_distribution(summary: pd.DataFrame, fig_dir: Path) -> None:
    action_cols = ["action_charge_count", "action_discharge_count", "action_idle_count"]
    totals = summary.groupby("agent", as_index=False)[action_cols].sum()
    agents = ordered_agents(totals["agent"].unique())
    labels = ["Charge", "Discharge", "Idle"]
    x = np.arange(len(agents))
    bottom = np.zeros(len(agents))
    plt.figure(figsize=(8.8, 4.8))
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    for col, label, color in zip(action_cols, labels, colors):
        vals = np.array([float(totals[totals["agent"] == agent][col].iloc[0]) for agent in agents])
        shares = vals / np.maximum(1.0, np.array([float(totals[totals["agent"] == agent][action_cols].sum(axis=1).iloc[0]) for agent in agents]))
        plt.bar(x, shares, bottom=bottom, label=label, color=color)
        bottom += shares
    plt.xticks(x, agents, rotation=20, ha="right")
    plt.ylabel("Action share")
    plt.ylim(0, 1)
    plt.legend(frameon=False, ncol=3)
    plt.grid(axis="y", alpha=0.25)
    savefig(fig_dir / "corrected_action_distribution_comparison.png")


def plot_cost_distribution(df: pd.DataFrame, fig_dir: Path) -> None:
    agents = ordered_agents(df["agent"].unique())
    data = [df[df["agent"] == agent]["cost_lkr"].to_numpy(float) for agent in agents]
    plt.figure(figsize=(8.8, 4.8))
    box = plt.boxplot(data, labels=agents, patch_artist=True, showfliers=False)
    for patch, agent in zip(box["boxes"], agents):
        patch.set_facecolor(AGENT_COLORS[agent])
        patch.set_alpha(0.75)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Corrected window cost (LKR)")
    plt.grid(axis="y", alpha=0.25)
    savefig(fig_dir / "corrected_cost_distribution_comparison.png")


def plot_quantization(fig_dir: Path) -> None:
    fp_path = Path("results/statistics/fp32_vs_int8.csv")
    safety_path = Path("results/tables/table_quantization_safety.csv")
    if not fp_path.exists() or not safety_path.exists():
        return
    metrics = dict(pd.read_csv(fp_path).astype(str).values)
    safety = pd.read_csv(safety_path).iloc[0].to_dict()
    labels = ["Agreement", "Disagreement", "Post-shield violation"]
    values = [
        float(metrics.get("agreement_pct", 0.0)),
        float(safety.get("disagreement_pct", 0.0)),
        float(safety.get("post_shield_violation_pct", 0.0)),
    ]
    plt.figure(figsize=(7.4, 4.4))
    bars = plt.bar(labels, values, color=["#147a63", "#b56b2b", "#9b3d30"])
    plt.ylabel("Percentage (%)")
    plt.ylim(0, max(105, max(values) * 1.15))
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}%", ha="center", va="bottom", fontsize=9)
    plt.grid(axis="y", alpha=0.25)
    savefig(fig_dir / "corrected_quantization_agreement.png")


def plot_edge_latency(fig_dir: Path) -> None:
    path = Path("results/edge_validation/pi_latency_benchmark.csv")
    if not path.exists():
        return
    row = pd.read_csv(path).iloc[0]
    labels = ["Mean", "P50", "P95", "P99"]
    values = [
        float(row["server_mean_ms"]),
        float(row["server_p50_ms"]),
        float(row["server_p95_ms"]),
        float(row["server_p99_ms"]),
    ]
    plt.figure(figsize=(7.4, 4.4))
    bars = plt.bar(labels, values, color="#2f5d8c")
    plt.ylabel("Server-side latency (ms)")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    plt.grid(axis="y", alpha=0.25)
    savefig(fig_dir / "corrected_edge_latency_distribution.png")


def benchmark_local_onnx(calls: int, warmup: int) -> tuple[Path | None, str]:
    fp32 = Path("models/fp32/sq_drl_agent.onnx")
    int8 = Path("models/int8/sq_drl_agent_quantized.onnx")
    if not fp32.exists() or not int8.exists():
        return None, "FP32 and/or INT8 ONNX model is missing."
    try:
        import psutil
        from sq_drl.deployment.onnx_inference import OnnxPolicy
    except Exception as exc:
        return None, f"Local ONNX benchmark dependencies unavailable: {exc}"

    rng = np.random.default_rng(42)
    observations = rng.uniform(0.0, 1.0, size=(warmup + calls, 4)).astype(np.float32)
    rows = []
    for label, path in [("FP32", fp32), ("INT8", int8)]:
        policy = OnnxPolicy(path)
        latencies = []
        actions = {0: 0, 1: 0, 2: 0}
        for obs in observations[:warmup]:
            policy.predict_action(obs)
        process = psutil.Process()
        for obs in observations[warmup:]:
            action, latency = policy.predict_action(obs)
            latencies.append(latency)
            actions[action] = actions.get(action, 0) + 1
        arr = np.asarray(latencies, dtype=float)
        rows.append(
            {
                "benchmark_environment": "local_cpu_not_raspberry_pi",
                "model_type": label,
                "model_path": path.as_posix(),
                "n_calls": calls,
                "mean_latency_ms": float(arr.mean()),
                "p95_latency_ms": float(np.percentile(arr, 95)),
                "p99_latency_ms": float(np.percentile(arr, 99)),
                "throughput_inf_per_s": float(1000.0 / arr.mean()) if arr.mean() > 0 else math.nan,
                "ram_rss_mb": float(process.memory_info().rss / 1024 / 1024),
                "model_size_kb": float(path.stat().st_size / 1024),
                "action_charge_n": actions.get(0, 0),
                "action_discharge_n": actions.get(1, 0),
                "action_idle_n": actions.get(2, 0),
            }
        )
    out = Path("results/tables/local_fp32_vs_int8_benchmark.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out, "Local CPU ONNX benchmark completed. This is not a Raspberry Pi benchmark."


def detect_stale(fig_dir: Path) -> pd.DataFrame:
    corrected = set(CORRECTED_FIGURES)
    rows = []
    for path in sorted(fig_dir.glob("*")):
        if not path.is_file():
            continue
        name = path.name
        if name in corrected:
            continue
        stale_reason = ""
        if any(pattern in name for pattern in KNOWN_STALE_PATTERNS):
            stale_reason = "Potentially stale or diagnostic figure; not generated from corrected final tables."
        elif name.startswith("nasa_power_") or name.startswith("fig_edge_") or name in {"block-diagram.jpg", "Figure_1.png", "Figure_1.pdf"}:
            stale_reason = "Non-final-performance figure; verify caption/source before manuscript use."
        else:
            stale_reason = "Unclassified legacy figure; verify before manuscript use."
        rows.append({"stale_or_legacy_figure": name, "reason": stale_reason, "corrected_replacement": replacement_for(name)})
    return pd.DataFrame(rows)


def replacement_for(name: str) -> str:
    if "cost" in name or "load" in name:
        return "corrected_cumulative_cost_comparison.png or corrected_cost_distribution_comparison.png"
    if "soc" in name:
        return "corrected_soc_trajectory_comparison.png"
    if "action" in name:
        return "corrected_action_distribution_comparison.png"
    if "demand" in name:
        return "corrected_demand_robustness_comparison.png"
    if "edge_latency" in name or "latency" in name:
        return "corrected_edge_latency_distribution.png"
    return "No direct replacement; verify manually."


def verify_ranking(summary: pd.DataFrame) -> pd.DataFrame:
    rank = (
        summary.groupby("agent", as_index=False)
        .agg(mean_cost_lkr=("mean_cost_lkr", "mean"))
        .sort_values("mean_cost_lkr")
        .reset_index(drop=True)
    )
    rank["rank"] = rank.index + 1
    return rank[["rank", "agent", "mean_cost_lkr"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()

    final = pd.read_csv("results/tables/final_evaluation_seeded_results.csv")
    summary = pd.read_csv("results/tables/final_evaluation_summary.csv")
    _ = pd.read_csv("results/tables/final_statistical_significance.csv")
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_cumulative_cost(final, fig_dir)
    plot_soc_trajectory(final, fig_dir)
    plot_demand_robustness(summary, fig_dir)
    plot_action_distribution(summary, fig_dir)
    plot_cost_distribution(final, fig_dir)
    plot_quantization(fig_dir)
    plot_edge_latency(fig_dir)

    stale = detect_stale(fig_dir)
    stale_out = Path("results/tables/stale_figure_audit.csv")
    stale_out.parent.mkdir(parents=True, exist_ok=True)
    stale.to_csv(stale_out, index=False)

    rank = verify_ranking(summary)
    rank_out = Path("results/tables/corrected_figure_ranking_verification.csv")
    rank.to_csv(rank_out, index=False)

    local_benchmark_path, local_benchmark_note = benchmark_local_onnx(args.calls, args.warmup)
    manifest_rows = [
        {"figure": name, "title": title, "path": (fig_dir / name).as_posix(), "exists": (fig_dir / name).exists()}
        for name, title in CORRECTED_FIGURES.items()
    ]
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv("results/tables/corrected_publication_figure_manifest.csv", index=False)

    metadata = {
        "generated_at_unix": time.time(),
        "corrected_result_sources": [
            "results/tables/final_evaluation_seeded_results.csv",
            "results/tables/final_evaluation_summary.csv",
            "results/tables/final_statistical_significance.csv",
        ],
        "ranking": rank.to_dict(orient="records"),
        "stale_figure_audit": stale_out.as_posix(),
        "local_fp32_vs_int8_benchmark": local_benchmark_path.as_posix() if local_benchmark_path else "",
        "local_fp32_vs_int8_note": local_benchmark_note,
        "raspberry_pi_fp32_vs_int8_status": "not_executed: no running Raspberry Pi API/model-switching endpoint available in this session",
    }
    Path("results/tables/corrected_publication_artifact_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Generated corrected publication figures:")
    for row in manifest_rows:
        print(f"- {row['path']}")
    print(f"Stale figure audit: {stale_out}")
    print(f"Ranking verification: {rank_out}")
    print(local_benchmark_note)


if __name__ == "__main__":
    main()
