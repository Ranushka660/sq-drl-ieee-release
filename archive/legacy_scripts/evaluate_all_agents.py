"""
Stage 3, Fix #8 + Fix #38 — Evaluate all agents across 15 non-overlapping 72h windows.

Covers:
  - Fix #8  : 15-window evaluation with mean ± std across seeds
  - Fix #38 : Attempted unsafe action counts (shield_fired per agent type)

Agent types evaluated:
  PPO      (models/ppo_seed_*.zip)       — SQ-DRL with two-tier safety shield
  Soft-PPO (models/soft_ppo_seed_*.zip)  — Reward-penalty baseline, no hard shield
  DQN      (models/dqn_seed_*.zip)       — Algorithmic baseline

All agents evaluated using the SHIELDED MicrogridEnv so shield_fired counts are
directly comparable: SQ-DRL learns to avoid triggering the shield; Soft-PPO and
DQN trigger it more because they never trained with it.

15 windows: starts at steps {0, 576, 1152, ..., 8064}
  576 = 8 x 72h, spacing ~24 days so windows span all four seasons.

Outputs:
  results/eval_all_agents_raw.csv   — one row per (agent, seed, window)
  results/eval_all_agents_summary.csv — mean +/- std per agent type
"""
import os
import csv
import numpy as np
from stable_baselines3 import PPO, DQN
from microgrid_env import MicrogridEnv

SEEDS        = [0, 7, 21, 42, 99]
MODEL_DIR    = 'models'
RESULTS_DIR  = 'results'
DATA_FILE    = 'processed-dataset/data.csv'
WINDOW_SIZE  = 72
N_WINDOWS    = 15
WINDOW_STARTS = [i * 576 for i in range(N_WINDOWS)]   # 0, 576, ..., 8064

os.makedirs(RESULTS_DIR, exist_ok=True)


def make_env() -> MicrogridEnv:
    return MicrogridEnv(DATA_FILE)


def set_env_window(env: MicrogridEnv, start_step: int):
    """Force env to a deterministic starting position without random reset."""
    env.current_step = start_step
    env.soc = 0.5
    _, (ns, nl, np_) = env._get_environmental_data(start_step)
    env.state = np.array([ns, nl, env.soc, np_], dtype=np.float32)
    return env.state.copy()


def run_window(model, env: MicrogridEnv, start_step: int) -> dict:
    obs = set_env_window(env, start_step)

    total_cost       = 0.0
    shield_fires     = 0
    tier2_fires      = 0
    unsafe_attempts  = 0   # alias for shield_fires — actions that needed overriding

    for _ in range(WINDOW_SIZE):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(int(action))

        total_cost      += info['cost_rs']
        shield_fires    += int(info.get('shield_fired', False))
        tier2_fires     += int(info.get('tier2_fired', False))
        unsafe_attempts += int(info.get('shield_fired', False))

    return {
        'total_cost_rs':  round(total_cost, 4),
        'shield_fires':   shield_fires,
        'tier2_fires':    tier2_fires,
        'unsafe_attempts': unsafe_attempts,
    }


def evaluate_agent(agent_label: str, model_prefix: str, model_class) -> list[dict]:
    env = make_env()
    rows = []

    for seed in SEEDS:
        path = os.path.join(MODEL_DIR, f'{model_prefix}_seed_{seed}')
        model = model_class.load(path, device='cpu')
        print(f"  [{agent_label}] seed={seed}", end='', flush=True)

        for w_idx, w_start in enumerate(WINDOW_STARTS):
            metrics = run_window(model, env, w_start)
            rows.append({
                'agent':        agent_label,
                'seed':         seed,
                'window':       w_idx,
                'window_start': w_start,
                **metrics,
            })
            print('.', end='', flush=True)
        print()

    return rows


def summarise(rows: list[dict], agent_label: str) -> dict:
    agent_rows = [r for r in rows if r['agent'] == agent_label]
    costs      = [r['total_cost_rs']  for r in agent_rows]
    shields    = [r['shield_fires']   for r in agent_rows]
    unsafe     = [r['unsafe_attempts'] for r in agent_rows]

    return {
        'agent':             agent_label,
        'n':                 len(agent_rows),
        'cost_mean':         round(float(np.mean(costs)),   4),
        'cost_std':          round(float(np.std(costs)),    4),
        'shield_mean':       round(float(np.mean(shields)), 4),
        'shield_std':        round(float(np.std(shields)),  4),
        'unsafe_mean':       round(float(np.mean(unsafe)),  4),
        'unsafe_std':        round(float(np.std(unsafe)),   4),
    }


def main():
    print("=" * 65)
    print("Stage 3 Fix #8 + #38 — 15-Window Evaluation")
    print(f"Windows: {WINDOW_STARTS}")
    print("=" * 65)

    all_rows = []

    print("\nEvaluating SQ-DRL PPO (shielded)...")
    all_rows += evaluate_agent('SQ-DRL PPO', 'ppo', PPO)

    print("\nEvaluating Soft-constrained PPO (shielded evaluation)...")
    all_rows += evaluate_agent('Soft-PPO', 'soft_ppo', PPO)

    print("\nEvaluating DQN (shielded)...")
    all_rows += evaluate_agent('DQN', 'dqn', DQN)

    # Save raw
    raw_path = os.path.join(RESULTS_DIR, 'eval_all_agents_raw.csv')
    with open(raw_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    # Summarise
    summaries = [summarise(all_rows, label)
                 for label in ['SQ-DRL PPO', 'Soft-PPO', 'DQN']]

    summary_path = os.path.join(RESULTS_DIR, 'eval_all_agents_summary.csv')
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)

    print("\n" + "=" * 65)
    print(f"{'Agent':<20} {'Cost (Rs.) mean±std':>24} {'Shield fires mean±std':>24}")
    print("-" * 65)
    for s in summaries:
        cost_str   = f"{s['cost_mean']:.2f} +/- {s['cost_std']:.2f}"
        shield_str = f"{s['shield_mean']:.1f} +/- {s['shield_std']:.1f}"
        print(f"{s['agent']:<20} {cost_str:>24} {shield_str:>24}")
    print("=" * 65)
    print(f"\nRaw results: {raw_path}")
    print(f"Summary:     {summary_path}")


if __name__ == '__main__':
    main()
