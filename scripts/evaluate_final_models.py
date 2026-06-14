from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_baselines import make_rule_controller
from sq_drl.baselines.mpc import MPCBaseline
from sq_drl.data.demand_profile import DEMAND_SCENARIOS
from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.utils.config import load_config, save_config_snapshot
from sq_drl.utils.currency import lkr_to_usd
from sq_drl.utils.seeding import set_global_seed


TRAINABLE_AGENTS = {
    "sq_drl_ppo": ("SQ-DRL PPO", PPO),
    "soft_ppo": ("Soft-PPO", PPO),
    "dqn": ("DQN", DQN),
}
DETERMINISTIC_SEED = -1
DEFAULT_HORIZONS = ["72h", "30d", "90d", "180d"]
OUTPUT_SCHEMA = [
    "agent",
    "seed",
    "demand_scenario",
    "evaluation_horizon",
    "window_start",
    "window_end",
    "cost_lkr",
    "cost_usd",
    "energy_cost_lkr",
    "degradation_cost_lkr",
    "terminal_penalty_lkr",
    "soc_violations",
    "shield_activations",
    "terminal_soc",
    "terminal_soc_deficit",
    "mean_latency_ms",
    "action_charge_count",
    "action_discharge_count",
    "action_idle_count",
]


def non_overlapping_window_starts(test_len: int, horizon: int, max_windows: int | None = None) -> list[int]:
    starts = list(range(0, test_len - horizon + 1, horizon))
    if not starts and test_len >= horizon:
        starts = [0]
    if max_windows is not None:
        starts = starts[:max_windows]
    return starts


def load_trainable_checkpoints(model_dir: Path, agents: list[str], seeds: list[int]) -> list[dict[str, Any]]:
    controllers: list[dict[str, Any]] = []
    for key in agents:
        label, cls = TRAINABLE_AGENTS[key]
        for seed in seeds:
            checkpoint = model_dir / f"{key}_seed_{seed}.zip"
            if not checkpoint.exists():
                print(f"WARNING: missing checkpoint skipped: {checkpoint}")
                continue
            controllers.append(
                {
                    "agent": label,
                    "seed": seed,
                    "controller": cls.load(str(checkpoint), device="cpu"),
                    "checkpoint": str(checkpoint),
                }
            )
    return controllers


def load_baselines() -> list[dict[str, Any]]:
    return [
        {"agent": "Rule-Based", "seed": DETERMINISTIC_SEED, "controller": make_rule_controller, "checkpoint": ""},
        {
            "agent": "MPC",
            "seed": DETERMINISTIC_SEED,
            "controller": MPCBaseline(horizon=12, soc_grid_step=0.05),
            "checkpoint": "",
        },
    ]


def predict_action(controller: Any, env: MicrogridEnv, obs: np.ndarray) -> int:
    if isinstance(controller, MPCBaseline):
        return int(controller.predict_with_env(env))
    if callable(controller) and not hasattr(controller, "predict"):
        return int(controller(obs, env))
    action, _ = controller.predict(obs, deterministic=True)
    return int(action)


def evaluate_window(
    agent: str,
    seed: int,
    controller: Any,
    config: dict[str, Any],
    scenario: str,
    horizon_key: str,
    start: int,
    horizon: int,
) -> dict[str, Any]:
    # Final evaluation uses long closed-loop windows (72h to 180d), while
    # training uses 168h episodes. Disable the environment's training-episode
    # terminal penalty here and apply the cyclic SoC penalty exactly once at the
    # end of the reported evaluation window.
    env = MicrogridEnv(
        config=config,
        split="test",
        seed=None if seed == DETERMINISTIC_SEED else seed,
        terminal_soc_constraint=False,
    )
    obs = env.set_window(start, initial_soc=float(config["battery"]["initial_soc"]))
    set_global_seed(seed) if seed != DETERMINISTIC_SEED else None

    total_cost_lkr = 0.0
    energy_cost_lkr = 0.0
    degradation_cost_lkr = 0.0
    soc_violations = 0
    shield_activations = 0
    action_counts = {0: 0, 1: 0, 2: 0}
    latencies_ms: list[float] = []

    for _ in range(horizon):
        t0 = time.perf_counter()
        raw_action = predict_action(controller, env, obs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        action_counts[raw_action] = action_counts.get(raw_action, 0) + 1
        obs, _, _, _, info = env.step(raw_action)
        total_cost_lkr += float(info["cost_rs"])
        energy_cost_lkr += float(info["energy_cost_rs"])
        degradation_cost_lkr += float(info["degradation_cost_rs"])
        soc_violations += int(bool(info["tier2_fired"]))
        shield_activations += int(bool(info["shield_fired"]))

    initial_soc = float(config["battery"]["initial_soc"])
    terminal_soc = float(env.soc)
    terminal_deficit = max(0.0, initial_soc - terminal_soc)
    terminal_penalty_lkr = 0.0
    if bool(config["environment"].get("terminal_soc_constraint", True)):
        terminal_penalty_lkr = terminal_deficit * float(config["environment"]["terminal_soc_penalty_rs_per_soc"])
        total_cost_lkr += terminal_penalty_lkr
    lkr_per_usd = float(config["currency"]["lkr_per_usd"])
    return {
        "agent": agent,
        "seed": seed,
        "demand_scenario": scenario,
        "evaluation_horizon": horizon_key,
        "window_start": int(start),
        "window_end": int(start + horizon - 1),
        "cost_lkr": float(total_cost_lkr),
        "cost_usd": lkr_to_usd(total_cost_lkr, lkr_per_usd),
        "energy_cost_lkr": float(energy_cost_lkr),
        "degradation_cost_lkr": float(degradation_cost_lkr),
        "terminal_penalty_lkr": float(terminal_penalty_lkr),
        "soc_violations": int(soc_violations),
        "shield_activations": int(shield_activations),
        "terminal_soc": terminal_soc,
        "terminal_soc_deficit": float(terminal_deficit),
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else math.nan,
        "action_charge_count": int(action_counts.get(0, 0)),
        "action_discharge_count": int(action_counts.get(1, 0)),
        "action_idle_count": int(action_counts.get(2, 0)),
    }


def summarize_by_seed(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["agent", "seed", "demand_scenario", "evaluation_horizon"], as_index=False)
        .agg(
            n_windows=("cost_lkr", "count"),
            mean_cost_lkr=("cost_lkr", "mean"),
            mean_cost_usd=("cost_usd", "mean"),
            std_cost_lkr=("cost_lkr", "std"),
            mean_energy_cost_lkr=("energy_cost_lkr", "mean"),
            mean_degradation_cost_lkr=("degradation_cost_lkr", "mean"),
            mean_terminal_penalty_lkr=("terminal_penalty_lkr", "mean"),
            total_soc_violations=("soc_violations", "sum"),
            total_shield_activations=("shield_activations", "sum"),
            mean_terminal_soc=("terminal_soc", "mean"),
            mean_terminal_soc_deficit=("terminal_soc_deficit", "mean"),
            mean_latency_ms=("mean_latency_ms", "mean"),
            action_charge_count=("action_charge_count", "sum"),
            action_discharge_count=("action_discharge_count", "sum"),
            action_idle_count=("action_idle_count", "sum"),
        )
        .fillna({"std_cost_lkr": 0.0})
    )


def summarize_final(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["agent", "demand_scenario", "evaluation_horizon"], as_index=False)
        .agg(
            n_observations=("cost_lkr", "count"),
            mean_cost_lkr=("cost_lkr", "mean"),
            mean_cost_usd=("cost_usd", "mean"),
            std_cost_lkr=("cost_lkr", "std"),
            mean_energy_cost_lkr=("energy_cost_lkr", "mean"),
            mean_degradation_cost_lkr=("degradation_cost_lkr", "mean"),
            mean_terminal_penalty_lkr=("terminal_penalty_lkr", "mean"),
            total_soc_violations=("soc_violations", "sum"),
            total_shield_activations=("shield_activations", "sum"),
            mean_terminal_soc=("terminal_soc", "mean"),
            mean_terminal_soc_deficit=("terminal_soc_deficit", "mean"),
            mean_latency_ms=("mean_latency_ms", "mean"),
            action_charge_count=("action_charge_count", "sum"),
            action_discharge_count=("action_discharge_count", "sum"),
            action_idle_count=("action_idle_count", "sum"),
        )
        .fillna({"std_cost_lkr": 0.0})
    )


def write_best_seed_table(model_dir: Path, output_path: Path) -> None:
    validation_path = model_dir / "selected_best_seeds.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not validation_path.exists():
        pd.DataFrame(
            columns=[
                "agent",
                "best_seed",
                "validation_cost_lkr",
                "validation_soc_violations",
                "selected_for_deployment",
            ]
        ).to_csv(output_path, index=False)
        return
    selected = pd.read_csv(validation_path)
    rows = []
    for _, row in selected.iterrows():
        agent = str(row["agent"])
        rows.append(
            {
                "agent": agent,
                "best_seed": int(row["seed"]),
                "validation_cost_lkr": float(row["validation_cost_mean_lkr"]),
                "validation_soc_violations": int(row["validation_soc_violations"]),
                "selected_for_deployment": bool(agent == "sq_drl_ppo"),
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--model-dir", default="models/final")
    parser.add_argument("--output", default="results/tables/final_evaluation_seeded_results.csv")
    parser.add_argument("--summary-output", default="results/tables/final_evaluation_summary_by_seed.csv")
    parser.add_argument("--aggregate-summary-output", default="results/tables/final_evaluation_summary.csv")
    parser.add_argument("--best-seed-output", default="results/tables/best_validation_seed_per_model.csv")
    parser.add_argument("--horizons", nargs="*", default=DEFAULT_HORIZONS)
    parser.add_argument("--scenarios", nargs="*", default=["low", "nominal", "high"], choices=sorted(DEMAND_SCENARIOS))
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 7, 21, 42, 99])
    parser.add_argument("--agents", nargs="*", default=list(TRAINABLE_AGENTS), choices=list(TRAINABLE_AGENTS))
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None, help="Smoke-test limit per horizon/scenario.")
    args = parser.parse_args()

    config = load_config(args.config)
    test_df = pd.read_csv(config["data"]["split_files"]["test"])
    test_len = len(test_df)
    model_dir = Path(args.model_dir)
    controllers: list[dict[str, Any]] = []
    if not args.baselines_only:
        controllers.extend(load_trainable_checkpoints(model_dir, args.agents, args.seeds))
    if not args.skip_baselines:
        controllers.extend(load_baselines())
    if not controllers:
        raise RuntimeError("No controllers available for evaluation.")

    rows: list[dict[str, Any]] = []
    for scenario in args.scenarios:
        scenario_config = copy.deepcopy(config)
        scenario_config.setdefault("demand", {})["scenario"] = scenario
        for horizon_key in args.horizons:
            horizon = int(scenario_config["evaluation"]["horizons_hours"][horizon_key])
            starts = non_overlapping_window_starts(test_len, horizon, args.max_windows)
            for spec in controllers:
                for start in starts:
                    rows.append(
                        evaluate_window(
                            spec["agent"],
                            int(spec["seed"]),
                            spec["controller"],
                            scenario_config,
                            scenario,
                            horizon_key,
                            start,
                            horizon,
                        )
                    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=OUTPUT_SCHEMA)
    df.to_csv(out, index=False)
    save_config_snapshot(config, out.with_suffix(".config.json"))

    summary = summarize_by_seed(df)
    summary_out = Path(args.summary_output)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_out, index=False)
    aggregate_summary = summarize_final(df)
    aggregate_summary_out = Path(args.aggregate_summary_output)
    aggregate_summary_out.parent.mkdir(parents=True, exist_ok=True)
    aggregate_summary.to_csv(aggregate_summary_out, index=False)
    write_best_seed_table(model_dir, Path(args.best_seed_output))
    print(f"Saved seeded evaluation rows: {out}")
    print(f"Saved per-seed summary: {summary_out}")
    print(f"Saved aggregate summary: {aggregate_summary_out}")
    print(f"Saved best validation seed table: {args.best_seed_output}")


if __name__ == "__main__":
    main()
