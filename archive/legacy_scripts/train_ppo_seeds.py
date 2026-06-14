"""
Stage 2, Fix #5 — Retrain SQ-DRL PPO across 5 random seeds.

Trains PPO with the corrected two-tier safety architecture (next-state
feasibility shield) on seeds [0, 7, 21, 42, 99].  Each model is saved
to models/ppo_seed_<seed>.zip and training stats are logged to
models/ppo_training_log.csv.
"""
import os
import time
import csv
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from microgrid_env import MicrogridEnv

SEEDS          = [0, 7, 21, 42, 99]
TOTAL_STEPS    = 250_000
DATA_FILE      = 'processed-dataset/data.csv'
MODEL_DIR      = 'models'
LOG_CSV        = os.path.join(MODEL_DIR, 'ppo_training_log.csv')

os.makedirs(MODEL_DIR, exist_ok=True)


class EpisodeStatsCallback(BaseCallback):
    """Accumulates per-episode reward and shield-fire rate for CSV logging."""

    def __init__(self, seed: int):
        super().__init__()
        self.seed         = seed
        self.episode_rewards: list[float] = []
        self.shield_counts: list[int]     = []
        self._ep_reward   = 0.0
        self._ep_shields  = 0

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
    print(f"\n[PPO] seed={seed}  device={device}")

    env = Monitor(MicrogridEnv(DATA_FILE))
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

    cb = EpisodeStatsCallback(seed)
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_STEPS, callback=cb)
    elapsed = time.time() - t0

    save_path = os.path.join(MODEL_DIR, f'ppo_seed_{seed}')
    model.save(save_path)

    avg_r = sum(cb.episode_rewards) / max(len(cb.episode_rewards), 1)
    avg_s = sum(cb.shield_counts)   / max(len(cb.shield_counts), 1)
    print(f"  Saved: {save_path}.zip  |  "
          f"episodes={len(cb.episode_rewards)}  "
          f"avg_reward={avg_r:.4f}  "
          f"avg_shield_fires/ep={avg_s:.1f}  "
          f"time={elapsed/60:.1f} min")
    return {
        'agent':        'PPO',
        'seed':         seed,
        'episodes':     len(cb.episode_rewards),
        'avg_reward':   round(avg_r, 6),
        'avg_shields':  round(avg_s, 2),
        'train_min':    round(elapsed / 60, 2),
    }


def main():
    print("=" * 60)
    print("Stage 2 Fix #5 — SQ-DRL PPO multi-seed training")
    print(f"Seeds: {SEEDS}  |  Steps/seed: {TOTAL_STEPS:,}")
    print("=" * 60)

    rows = []
    for seed in SEEDS:
        rows.append(train_seed(seed))

    # Also copy best seed (lowest avg_reward magnitude) as the default model
    best = min(rows, key=lambda r: abs(r['avg_reward']))
    import shutil
    src = os.path.join(MODEL_DIR, f"ppo_seed_{best['seed']}.zip")
    shutil.copy(src, "ppo_microgrid_real_data.zip")
    print(f"\nBest seed={best['seed']} copied to ppo_microgrid_real_data.zip")

    with open(LOG_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Training log saved to {LOG_CSV}")


if __name__ == '__main__':
    main()
