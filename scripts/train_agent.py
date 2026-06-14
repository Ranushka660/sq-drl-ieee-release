import argparse
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.utils.config import load_config, save_config_snapshot
from sq_drl.utils.seeding import set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--timesteps", type=int, default=250000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default="models/ppo_sqdrl")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config["project"]["seed"])
    set_global_seed(seed)
    env = MicrogridEnv(config=config, split="train", seed=seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PPO("MlpPolicy", env, learning_rate=0.0003, verbose=1, device=device, seed=seed)
    model.learn(total_timesteps=args.timesteps)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    save_config_snapshot(config, out.with_suffix(".config.json"))
    print(f"Model saved to {out}.zip")


if __name__ == "__main__":
    main()
