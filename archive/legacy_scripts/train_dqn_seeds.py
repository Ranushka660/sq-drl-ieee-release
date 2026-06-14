"""
Stage 2, Fix #7 — Retrain DQN baseline across 5 random seeds.

Key change from original train_dqn_comparison.py:
  exploration_fraction raised from 0.10 -> 0.50 so DQN explores the
  full action space for the first 125,000 steps before exploiting.
  Reviewers noted that 10% exploration fraction caused premature convergence.

Models saved to models/dqn_seed_<seed>.zip.
Stats logged to models/dqn_training_log.csv.
"""
import os
import time
import csv
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from microgrid_env import MicrogridEnv

SEEDS       = [0, 7, 21, 42, 99]
TOTAL_STEPS = 250_000
DATA_FILE   = 'processed-dataset/data.csv'
MODEL_DIR   = 'models'
LOG_CSV     = os.path.join(MODEL_DIR, 'dqn_training_log.csv')

os.makedirs(MODEL_DIR, exist_ok=True)


class EpisodeStatsCallback(BaseCallback):
    def __init__(self, seed: int):
        super().__init__()
        self.seed            = seed
        self.episode_rewards: list[float] = []
        self.shield_counts: list[int]     = []
        self._ep_reward  = 0.0
        self._ep_shields = 0

    def _on_step(self) -> bool:
        info = self.locals['infos'][0]
        self._ep_reward  += self.locals['rewards'][0]
        self._ep_shields += int(info.get('shield_fired', False))

        if self.locals['dones'][0]:
            self.episode_rewards.append(self._ep_reward)
            self.shield_counts.append(self._ep_shields)
            self._ep_reward  = 0.0
            self._ep_shields = 0
        return True


def train_seed(seed: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[DQN] seed={seed}  device={device}")

    env = Monitor(MicrogridEnv(DATA_FILE))
    model = DQN(
        "MlpPolicy", env,
        learning_rate=1e-4,
        buffer_size=100_000,
        exploration_fraction=0.50,    # Fix #7: raised from 0.10
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        target_update_interval=250,
        batch_size=64,
        gamma=0.99,
        verbose=0,
        seed=seed,
        device=device,
    )

    cb = EpisodeStatsCallback(seed)
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_STEPS, callback=cb)
    elapsed = time.time() - t0

    save_path = os.path.join(MODEL_DIR, f'dqn_seed_{seed}')
    model.save(save_path)

    avg_r = sum(cb.episode_rewards) / max(len(cb.episode_rewards), 1)
    avg_s = sum(cb.shield_counts)   / max(len(cb.shield_counts), 1)
    print(f"  Saved: {save_path}.zip  |  "
          f"episodes={len(cb.episode_rewards)}  "
          f"avg_reward={avg_r:.4f}  "
          f"avg_shield_fires/ep={avg_s:.1f}  "
          f"time={elapsed/60:.1f} min")
    return {
        'agent':       'DQN',
        'seed':        seed,
        'episodes':    len(cb.episode_rewards),
        'avg_reward':  round(avg_r, 6),
        'avg_shields': round(avg_s, 2),
        'train_min':   round(elapsed / 60, 2),
    }


def main():
    print("=" * 60)
    print("Stage 2 Fix #7 — DQN multi-seed training")
    print(f"Seeds: {SEEDS}  |  Steps/seed: {TOTAL_STEPS:,}")
    print("exploration_fraction=0.50  (fix from original 0.10)")
    print("=" * 60)

    rows = []
    for seed in SEEDS:
        rows.append(train_seed(seed))

    # Copy best seed as the default DQN comparison model
    best = min(rows, key=lambda r: abs(r['avg_reward']))
    import shutil
    src = os.path.join(MODEL_DIR, f"dqn_seed_{best['seed']}.zip")
    shutil.copy(src, "dqn_microgrid_baseline.zip")
    print(f"\nBest seed={best['seed']} copied to dqn_microgrid_baseline.zip")

    with open(LOG_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Training log saved to {LOG_CSV}")


if __name__ == '__main__':
    main()
