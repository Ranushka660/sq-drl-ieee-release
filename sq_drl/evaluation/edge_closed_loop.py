from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from sq_drl.deployment.onnx_inference import OnnxPolicy
from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.utils.config import load_config, save_config_snapshot


class EdgeApiPolicy:
    def __init__(self, url: str, timeout_s: float):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def predict_action(self, obs: np.ndarray) -> dict[str, Any]:
        response = requests.post(
            f"{self.url}/predict",
            json={"observation": np.asarray(obs, dtype=float).tolist()},
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        return response.json()


def run_edge_closed_loop(config: dict[str, Any], include_edge: bool = True) -> pd.DataFrame:
    results_dir = Path(config["project"]["results_dir"])
    edge_dir = results_dir / "edge_validation"
    rows: list[dict[str, Any]] = []
    policies: list[tuple[str, Any]] = [
        ("FP32_ONNX", OnnxPolicy(config["deployment"]["fp32_onnx"])),
        ("INT8_ONNX", OnnxPolicy(config["deployment"]["int8_onnx"])),
    ]
    if include_edge:
        policies.append(
            (
                "RaspberryPi_INT8_API",
                EdgeApiPolicy(config["deployment"]["edge_url"], float(config["deployment"]["request_timeout_s"])),
            )
        )

    for label, policy in policies:
        for window_idx, start in enumerate(config["evaluation"]["window_starts"]):
            env = MicrogridEnv(config=config)
            obs = env.set_window(start, initial_soc=float(config["battery"]["initial_soc"]))
            cumulative_cost = 0.0
            for step in range(int(config["evaluation"]["window_size"])):
                if isinstance(policy, EdgeApiPolicy):
                    t0 = time.perf_counter()
                    payload = policy.predict_action(obs)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    raw_action = int(payload["raw_action"])
                    safe_action = int(payload["safe_action"])
                    api_shield = bool(payload["shield_fired"])
                else:
                    raw_action, latency_ms = policy.predict_action(obs)
                    safe_action = raw_action
                    api_shield = False

                obs, reward, terminated, truncated, info = env.step(safe_action if isinstance(policy, EdgeApiPolicy) else raw_action)
                cumulative_cost += info["cost_rs"]
                rows.append(
                    {
                        "agent": label,
                        "window": window_idx,
                        "window_start": start,
                        "step": step,
                        "raw_action": raw_action,
                        "safe_action": info["safe_action"],
                        "api_shield_fired": int(api_shield),
                        "env_shield_fired": int(info["shield_fired"]),
                        "soc": info["soc"],
                        "cost_rs": info["cost_rs"],
                        "cumulative_cost_rs": cumulative_cost,
                        "latency_ms": latency_ms,
                        "violation": int(not (env.SOC_MIN <= info["soc"] <= env.SOC_MAX)),
                    }
                )

    df = pd.DataFrame(rows)
    edge_dir.mkdir(parents=True, exist_ok=True)
    out_csv = edge_dir / "edge_closed_loop.csv"
    df.to_csv(out_csv, index=False)
    save_config_snapshot(config, edge_dir / "edge_closed_loop.config.json")
    _plot_edge_results(df, results_dir)
    return df


def _plot_edge_results(df: pd.DataFrame, results_dir: Path) -> None:
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        ax = df.groupby(["agent", "step"])["soc"].mean().unstack(0).plot(figsize=(8, 4))
        ax.set_xlabel("Step")
        ax.set_ylabel("SoC")
        ax.set_ylim(0, 1)
        ax.figure.tight_layout()
        ax.figure.savefig(figures_dir / f"fig_edge_soc.{suffix}", dpi=300)
        plt.close(ax.figure)

        ax = df.groupby(["agent", "step"])["cumulative_cost_rs"].mean().unstack(0).plot(figsize=(8, 4))
        ax.set_xlabel("Step")
        ax.set_ylabel("Cumulative cost (Rs.)")
        ax.figure.tight_layout()
        ax.figure.savefig(figures_dir / f"fig_edge_cumulative_cost.{suffix}", dpi=300)
        plt.close(ax.figure)

        ax = df.boxplot(column="latency_ms", by="agent", rot=20, figsize=(8, 4))
        ax.set_title("")
        ax.figure.suptitle("")
        ax.set_ylabel("Latency (ms)")
        ax.figure.tight_layout()
        ax.figure.savefig(figures_dir / f"fig_edge_latency_distribution.{suffix}", dpi=300)
        plt.close(ax.figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--skip-edge-api", action="store_true", help="Run FP32/INT8 local ONNX only.")
    args = parser.parse_args()
    config = load_config(args.config)
    df = run_edge_closed_loop(config, include_edge=not args.skip_edge_api)
    summary = df.groupby("agent").agg(
        cost_rs=("cost_rs", "sum"),
        shield_fires=("env_shield_fired", "sum"),
        violations=("violation", "sum"),
        latency_mean_ms=("latency_ms", "mean"),
        latency_p95_ms=("latency_ms", lambda s: s.quantile(0.95)),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
