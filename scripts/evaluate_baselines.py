from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.baselines.mpc import MPCBaseline
from sq_drl.baselines.rule_based import rule_based_action
from sq_drl.evaluation.common import evaluate_controller, save_evaluation_rows, summarize_step_rows
from sq_drl.utils.config import load_config
from sq_drl.utils.currency import lkr_to_usd


def make_rule_controller(obs, env):
    row = env.df.iloc[env.current_step % env.total_steps]
    return rule_based_action(env.soc, float(row["price_per_kwh"]), env.SOC_MIN, env.SOC_MAX)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--include-models", action="store_true", help="Deprecated; available checkpoints are included by default.")
    parser.add_argument("--baselines-only", action="store_true", help="Evaluate only Rule-Based and MPC.")
    parser.add_argument("--horizon", default=None, help="Evaluation horizon key from config, e.g. 72h, 30d, 90d, 180d, full_year.")
    parser.add_argument("--max-windows", type=int, default=None, help="Optional smoke-test limit on evaluation windows.")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.horizon:
        horizons = config["evaluation"].get("horizons_hours", {})
        if args.horizon not in horizons:
            raise ValueError(f"Unknown horizon {args.horizon}; available: {sorted(horizons)}")
        config["evaluation"]["window_size"] = int(horizons[args.horizon])
        test_len = 8760
        try:
            import pandas as pd

            test_len = len(pd.read_csv(config["data"].get("split_files", {}).get("test", config["data"]["processed_csv"])))
        except Exception:
            pass
        step = int(horizons[args.horizon])
        config["evaluation"]["window_starts"] = list(range(0, max(1, test_len - step + 1), step)) or [0]
    if args.max_windows is not None:
        config["evaluation"]["window_starts"] = config["evaluation"]["window_starts"][: args.max_windows]
    rows = []

    controllers = [("Rule-Based", make_rule_controller), ("MPC", MPCBaseline(horizon=12, soc_grid_step=0.05))]
    if not args.baselines_only:
        model_dir = Path(config["project"]["models_dir"])
        model_specs = [
            ("SQ-DRL PPO", PPO, model_dir / "ppo_seed_99.zip"),
            ("Soft-PPO", PPO, model_dir / "soft_ppo_seed_99.zip"),
            ("DQN", DQN, model_dir / "dqn_seed_99.zip"),
        ]
        for label, cls, path in model_specs:
            if path.exists():
                controllers.append((label, cls.load(str(path.with_suffix("")), device="cpu")))

    for label, controller in controllers:
        rows.extend(evaluate_controller(label, controller, config))

    raw_path = Path(config["project"]["results_dir"]) / "statistics" / "eval_all_agents_raw.csv"
    df = save_evaluation_rows(rows, raw_path, config)
    summary = summarize_step_rows(df)
    lkr_per_usd = float(config["currency"]["lkr_per_usd"])
    summary["cost_mean_usd"] = summary["cost_mean"].apply(lambda x: lkr_to_usd(x, lkr_per_usd))
    summary["lkr_per_usd"] = lkr_per_usd
    summary_path = Path(config["project"]["results_dir"]) / "tables" / "table_baseline_comparison.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
