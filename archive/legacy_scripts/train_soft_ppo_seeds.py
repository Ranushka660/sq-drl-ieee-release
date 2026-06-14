"""
Stage 2, Fix #6 — Train soft-constrained PPO baseline across 5 random seeds.

The soft-constrained agent receives the same reward signal as SQ-DRL but has
NO hard safety shield.  SoC violations below SOC_MIN or above SOC_MAX trigger
a -0.5 reward penalty (same magnitude as the SQ-DRL shield penalty) so the
reward signal is comparable, but violations are NOT blocked.

This isolates the contribution of the architectural safety shield from the
reward-shaping contribution.  Models saved to models/soft_ppo_seed_<seed>.zip.
"""
import os
import time
import csv
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from microgrid_env import MicrogridEnv

SEEDS       = [0, 7, 21, 42, 99]
TOTAL_STEPS = 250_000
DATA_FILE   = 'processed-dataset/data.csv'
MODEL_DIR   = 'models'
LOG_CSV     = os.path.join(MODEL_DIR, 'soft_ppo_training_log.csv')

os.makedirs(MODEL_DIR, exist_ok=True)

VIOLATION_PENALTY = 0.5   # same magnitude as SQ-DRL shield penalty


class SoftConstrainedEnv(MicrogridEnv):
    """
    Soft-constrained ablation: no safety shield, reward penalty for violations.

    Tier 1 is bypassed (all actions allowed).  Tier 2 clips to physical limits
    [0, 1] only.  Violations of [SOC_MIN, SOC_MAX] incur a -0.5 penalty so the
    reward signal is comparable to SQ-DRL in terms of penalty magnitude.
    """

    def _apply_safety_shield(self, action: int, soc: float) -> tuple:
        return action, False   # Shield disabled

    def step(self, action: int):
        safe_action, _ = self._apply_safety_shield(action, self.soc)

        (real_solar, real_load, real_price), _ = \
            self._get_environmental_data(self.current_step)

        battery_power_used = 0.0
        if safe_action == 0:    # Charge (efficiency applied)
            self.soc += self._delta_soc * self.eta_charge
            battery_power_used = -self.max_charge_rate
        elif safe_action == 1:  # Discharge
            self.soc -= self._delta_soc / self.eta_discharge
            battery_power_used = self.max_charge_rate

        # Physical clip only — allow SoC to breach [SOC_MIN, SOC_MAX]
        soc_violation = (self.soc < self.SOC_MIN or self.soc > self.SOC_MAX)
        self.soc = float(np.clip(self.soc, 0.0, 1.0))

        net_load         = real_load - real_solar - battery_power_used
        energy_from_grid = max(0.0, net_load)
        cost_rs          = energy_from_grid * real_price

        reward = -(cost_rs / 100.0)
        if soc_violation:
            reward -= VIOLATION_PENALTY   # soft penalty

        self.current_step += 1
        _, (ns, nl, np_) = self._get_environmental_data(self.current_step)
        self.state = np.array([ns, nl, self.soc, np_], dtype=np.float32)

        terminated = (self.current_step % 168 == 0)

        return self.state, reward, terminated, False, {
            "safe_action":   safe_action,
            "shield_fired":  False,
            "soc_violation": soc_violation,
            "cost_rs":       cost_rs,
            "soc":           self.soc,
        }


class SoftStatsCallback(BaseCallback):
    def __init__(self, seed: int):
        super().__init__()
        self.seed            = seed
        self.episode_rewards: list[float] = []
        self.violation_counts: list[int]  = []
        self._ep_reward      = 0.0
        self._ep_violations  = 0

    def _on_step(self) -> bool:
        info = self.locals['infos'][0]
        self._ep_reward     += self.locals['rewards'][0]
        self._ep_violations += int(info.get('soc_violation', False))

        if self.locals['dones'][0]:
            self.episode_rewards.append(self._ep_reward)
            self.violation_counts.append(self._ep_violations)
            self._ep_reward     = 0.0
            self._ep_violations = 0
        return True


def train_seed(seed: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Soft-PPO] seed={seed}  device={device}")

    env = Monitor(SoftConstrainedEnv(DATA_FILE))
    model = PPO(
        "MlpPolicy", env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=0,
        seed=seed,
        device=device,
    )

    cb = SoftStatsCallback(seed)
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_STEPS, callback=cb)
    elapsed = time.time() - t0

    save_path = os.path.join(MODEL_DIR, f'soft_ppo_seed_{seed}')
    model.save(save_path)

    avg_r = sum(cb.episode_rewards)  / max(len(cb.episode_rewards), 1)
    avg_v = sum(cb.violation_counts) / max(len(cb.violation_counts), 1)
    print(f"  Saved: {save_path}.zip  |  "
          f"episodes={len(cb.episode_rewards)}  "
          f"avg_reward={avg_r:.4f}  "
          f"avg_violations/ep={avg_v:.1f}  "
          f"time={elapsed/60:.1f} min")
    return {
        'agent':          'Soft-PPO',
        'seed':           seed,
        'episodes':       len(cb.episode_rewards),
        'avg_reward':     round(avg_r, 6),
        'avg_violations': round(avg_v, 2),
        'train_min':      round(elapsed / 60, 2),
    }


def main():
    print("=" * 60)
    print("Stage 2 Fix #6 — Soft-constrained PPO multi-seed training")
    print(f"Seeds: {SEEDS}  |  Steps/seed: {TOTAL_STEPS:,}")
    print(f"Violation penalty: -{VIOLATION_PENALTY}")
    print("=" * 60)

    rows = []
    for seed in SEEDS:
        rows.append(train_seed(seed))

    with open(LOG_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nTraining log saved to {LOG_CSV}")


if __name__ == '__main__':
    main()
