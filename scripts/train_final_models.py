from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.safety.shield import ACTION_CHARGE, ACTION_DISCHARGE
from sq_drl.utils.config import load_config, save_config_snapshot
from sq_drl.utils.seeding import set_global_seed


SEEDS = [0, 7, 21, 42, 99]
DEFAULT_TIMESTEPS = 250_000
VALIDATION_WINDOW_SIZE = 168
VALIDATION_WINDOW_STARTS = [0, 720, 1440, 2160, 2880, 3600, 4320, 5040, 5760, 6480, 7200, 7920]
VIOLATION_PENALTY = 0.5


class TrainingStatsCallback(BaseCallback):
    def __init__(self, agent: str, seed: int):
        super().__init__()
        self.agent = agent
        self.seed = seed
        self.rows: list[dict[str, Any]] = []
        self._episode_reward = 0.0
        self._shield_fires = 0
        self._violations = 0
        self._episode = 0

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        self._episode_reward += float(self.locals["rewards"][0])
        self._shield_fires += int(info.get("shield_fired", False))
        self._violations += int(info.get("soc_violation", False) or info.get("tier2_fired", False))
        if self.locals["dones"][0]:
            self.rows.append(
                {
                    "agent": self.agent,
                    "seed": self.seed,
                    "episode": self._episode,
                    "timesteps": self.num_timesteps,
                    "episode_reward": self._episode_reward,
                    "shield_fires": self._shield_fires,
                    "soc_violations": self._violations,
                }
            )
            self._episode += 1
            self._episode_reward = 0.0
            self._shield_fires = 0
            self._violations = 0
        return True


class SoftConstrainedMicrogridEnv(MicrogridEnv):
    """Soft-PPO ablation: no hard shield, reward penalty on SoC violations."""

    def step(self, action: int):
        raw_action = int(action)
        safe_action = raw_action
        (real_solar, real_load, real_price), _ = self._get_environmental_data(self.current_step)

        battery_power_used = 0.0
        throughput_kwh = 0.0
        if safe_action == ACTION_CHARGE:
            self.soc += self.safety_cfg.charge_delta_soc
            battery_power_used = -self.max_charge_rate
            throughput_kwh = self.max_charge_rate
        elif safe_action == ACTION_DISCHARGE:
            self.soc -= self.safety_cfg.discharge_delta_soc
            battery_power_used = self.max_charge_rate
            throughput_kwh = self.max_charge_rate

        soc_violation = bool(self.soc < self.SOC_MIN or self.soc > self.SOC_MAX)
        self.soc = float(np.clip(self.soc, 0.0, 1.0))

        net_load = real_load - real_solar - battery_power_used
        energy_from_grid = max(0.0, net_load)
        energy_exported = max(0.0, -net_load)
        energy_cost_rs = energy_from_grid * real_price
        degradation_cost_rs = throughput_kwh * self.cycle_cost_rs_per_kwh
        cost_rs = energy_cost_rs + degradation_cost_rs

        reward = -(cost_rs / self.reward_scale)
        if soc_violation:
            reward -= VIOLATION_PENALTY

        self.current_step += 1
        self.episode_step += 1
        terminated = self.episode_step >= self.episode_length
        terminal_penalty_rs = 0.0
        if terminated and self.terminal_soc_constraint:
            deficit = max(0.0, self.initial_soc - self.soc)
            terminal_penalty_rs = deficit * self.terminal_soc_penalty_rs_per_soc
            reward -= terminal_penalty_rs / self.reward_scale
            cost_rs += terminal_penalty_rs

        self.state = self._observation_at(self.current_step, self.soc)
        return self.state.copy(), float(reward), bool(terminated), False, {
            "raw_action": raw_action,
            "safe_action": safe_action,
            "shield_fired": False,
            "soc_violation": soc_violation,
            "tier2_fired": soc_violation,
            "cost_rs": float(cost_rs),
            "energy_cost_rs": float(energy_cost_rs),
            "degradation_cost_rs": float(degradation_cost_rs),
            "terminal_penalty_rs": float(terminal_penalty_rs),
            "soc": float(self.soc),
            "energy_from_grid_kwh": float(energy_from_grid),
            "energy_exported_kwh": float(energy_exported),
        }


def make_env(agent: str, config: dict[str, Any], split: str, seed: int):
    if agent == "soft_ppo":
        return Monitor(SoftConstrainedMicrogridEnv(config=config, split=split, seed=seed))
    return Monitor(MicrogridEnv(config=config, split=split, seed=seed))


def make_model(agent: str, env, seed: int, device: str):
    if agent in {"sq_drl_ppo", "soft_ppo"}:
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            seed=seed,
            device=device,
        )
    if agent == "dqn":
        return DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=100_000,
            exploration_fraction=0.50,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            target_update_interval=250,
            batch_size=64,
            gamma=0.99,
            verbose=1,
            seed=seed,
            device=device,
        )
    raise ValueError(f"Unknown agent: {agent}")


def evaluate_on_validation(model, config: dict[str, Any], agent: str, seed: int) -> dict[str, Any]:
    env = MicrogridEnv(config=config, split="validation", seed=seed)
    total_costs = []
    total_shields = []
    total_violations = []
    final_socs = []
    for start in VALIDATION_WINDOW_STARTS:
        if start + VALIDATION_WINDOW_SIZE > env.total_steps:
            continue
        obs = env.set_window(start, initial_soc=float(config["battery"]["initial_soc"]))
        total_cost = 0.0
        shield_fires = 0
        violations = 0
        for _ in range(VALIDATION_WINDOW_SIZE):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = env.step(int(action))
            total_cost += float(info["cost_rs"])
            shield_fires += int(info.get("shield_fired", False))
            violations += int(info.get("tier2_fired", False))
        total_costs.append(total_cost)
        total_shields.append(shield_fires)
        total_violations.append(violations)
        final_socs.append(float(env.soc))
    return {
        "agent": agent,
        "seed": seed,
        "validation_split": "2019",
        "n_validation_windows": len(total_costs),
        "validation_cost_mean_lkr": float(np.mean(total_costs)),
        "validation_cost_std_lkr": float(np.std(total_costs, ddof=1)) if len(total_costs) > 1 else 0.0,
        "validation_shield_mean": float(np.mean(total_shields)),
        "validation_soc_violations": int(np.sum(total_violations)),
        "validation_final_soc_mean": float(np.mean(final_socs)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(output_dir: Path, config_path: str, timesteps: int, validation_rows: list[dict[str, Any]], best_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Final Training Report",
        "",
        "## Status",
        "",
        "Training script prepared for IEEE Access final model training.",
        "",
        "## Data Discipline",
        "",
        "- Training split: `data/splits/train.csv` (2016-2018).",
        "- Validation split: `data/splits/validation.csv` (2019).",
        "- Test split: `data/splits/test.csv` (2020), not used by this script.",
        "",
        "## Configuration",
        "",
        f"- Config: `{config_path}`",
        f"- Timesteps per seed: {timesteps}",
        f"- Seeds: {', '.join(map(str, SEEDS))}",
        "",
        "## Model Selection",
        "",
    ]
    if best_rows:
        for row in best_rows:
            lines.append(f"- {row['agent']}: selected seed {row['seed']} with validation mean cost {row['validation_cost_mean_lkr']:.4f} LKR.")
    else:
        lines.append("- Pending execution.")
    lines += [
        "",
        "## Output Files",
        "",
        f"- Checkpoints/configs/logs: `{output_dir.as_posix()}`",
        f"- Validation metrics: `{(output_dir / 'validation_metrics.csv').as_posix()}`",
        f"- Best seed table: `{(output_dir / 'selected_best_seeds.csv').as_posix()}`",
        "",
    ]
    Path("reports").mkdir(exist_ok=True)
    Path("reports/final_training_report.md").write_text("\n".join(lines), encoding="utf-8")


def train_agent(agent: str, config: dict[str, Any], config_path: str, timesteps: int, output_dir: Path, device: str) -> tuple[list[dict], list[dict]]:
    validation_rows = []
    training_rows = []
    for seed in SEEDS:
        print(f"\n=== Training {agent} seed={seed} on train split only ===")
        set_global_seed(seed)
        env = make_env(agent, config, split="train", seed=seed)
        model = make_model(agent, env, seed=seed, device=device)
        callback = TrainingStatsCallback(agent, seed)
        start = time.time()
        model.learn(total_timesteps=timesteps, callback=callback)
        elapsed_min = (time.time() - start) / 60.0
        model_path = output_dir / f"{agent}_seed_{seed}"
        model.save(str(model_path))
        save_config_snapshot(config, model_path.with_suffix(".config.json"))
        validation = evaluate_on_validation(model, config, agent, seed)
        validation["train_minutes"] = round(elapsed_min, 4)
        validation["checkpoint"] = f"{model_path.as_posix()}.zip"
        validation_rows.append(validation)
        for row in callback.rows:
            row["checkpoint"] = f"{model_path.as_posix()}.zip"
            training_rows.append(row)
        print(f"Saved {model_path}.zip; validation mean cost={validation['validation_cost_mean_lkr']:.4f} LKR")
    return validation_rows, training_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--output-dir", default="models/final")
    parser.add_argument("--agents", nargs="*", default=["sq_drl_ppo", "soft_ppo", "dqn"], choices=["sq_drl_ppo", "soft_ppo", "dqn"])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    assert config["data"]["split_files"]["train"].endswith("train.csv")
    assert config["data"]["split_files"]["validation"].endswith("validation.csv")
    assert config["data"]["split_files"]["test"].endswith("test.csv")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    all_validation_rows: list[dict[str, Any]] = []
    all_training_rows: list[dict[str, Any]] = []

    for agent in args.agents:
        validation_rows, training_rows = train_agent(agent, config, args.config, args.timesteps, output_dir, device)
        all_validation_rows.extend(validation_rows)
        all_training_rows.extend(training_rows)

    write_csv(output_dir / "validation_metrics.csv", all_validation_rows)
    write_csv(output_dir / "training_log.csv", all_training_rows)
    best_rows = []
    for agent in args.agents:
        rows = [r for r in all_validation_rows if r["agent"] == agent]
        if rows:
            best = min(rows, key=lambda r: (r["validation_cost_mean_lkr"], r["validation_soc_violations"]))
            best_rows.append(best)
            selected_path = output_dir / f"{agent}_best_seed.json"
            selected_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
    write_csv(output_dir / "selected_best_seeds.csv", best_rows)
    write_report(output_dir, args.config, args.timesteps, all_validation_rows, best_rows)
    save_config_snapshot(config, output_dir / "final_training_config.json")
    print("\nFinal training completed. Test split was not used.")
    print(f"Validation metrics: {output_dir / 'validation_metrics.csv'}")
    print(f"Selected seeds: {output_dir / 'selected_best_seeds.csv'}")


if __name__ == "__main__":
    main()

