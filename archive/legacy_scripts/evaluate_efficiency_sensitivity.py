"""
Stage 3, Fix #9 — Battery efficiency sensitivity analysis.

Evaluates the best PPO seed (seed=99) across 15 non-overlapping 72h windows
under three efficiency levels:
  eta = 1.00  (ideal battery, baseline used during training)
  eta = 0.95  (5% round-trip loss)
  eta = 0.90  (10% round-trip loss, low-quality Li-ion)

Same efficiency is applied symmetrically to both charge and discharge
(eta_charge = eta_discharge = eta) to isolate the effect.

This addresses reviewers' concern that the paper assumes ideal battery
efficiency and should show robustness to real-world efficiency degradation.

Outputs: results/efficiency_sensitivity.csv
"""
import os
import csv
import numpy as np
from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv

BEST_SEED     = 99
MODEL_PATH    = f'models/ppo_seed_{BEST_SEED}'
DATA_FILE     = 'processed-dataset/data.csv'
RESULTS_DIR   = 'results'
WINDOW_SIZE   = 72
WINDOW_STARTS = [i * 576 for i in range(15)]
ETA_LEVELS    = [1.00, 0.95, 0.90]

os.makedirs(RESULTS_DIR, exist_ok=True)


def set_env_window(env: MicrogridEnv, start_step: int) -> np.ndarray:
    env.current_step = start_step
    env.soc = 0.5
    _, (ns, nl, np_) = env._get_environmental_data(start_step)
    env.state = np.array([ns, nl, env.soc, np_], dtype=np.float32)
    return env.state.copy()


def run_window(model, env: MicrogridEnv, start_step: int) -> dict:
    obs = set_env_window(env, start_step)
    total_cost   = 0.0
    shield_fires = 0

    for _ in range(WINDOW_SIZE):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(int(action))
        total_cost   += info['cost_rs']
        shield_fires += int(info.get('shield_fired', False))

    return {'total_cost_rs': round(total_cost, 4), 'shield_fires': shield_fires}


def main():
    print("=" * 60)
    print("Stage 3 Fix #9 — Efficiency Sensitivity Analysis")
    print(f"Model: {MODEL_PATH}.zip  |  Seed: {BEST_SEED}")
    print(f"Eta levels: {ETA_LEVELS}")
    print("=" * 60)

    model = PPO.load(MODEL_PATH, device='cpu')
    rows  = []

    for eta in ETA_LEVELS:
        env = MicrogridEnv(DATA_FILE, eta_charge=eta, eta_discharge=eta)
        print(f"\n  eta={eta:.2f}", end='', flush=True)

        window_costs  = []
        window_shields = []

        for w_idx, w_start in enumerate(WINDOW_STARTS):
            metrics = run_window(model, env, w_start)
            window_costs.append(metrics['total_cost_rs'])
            window_shields.append(metrics['shield_fires'])
            rows.append({
                'eta':          eta,
                'window':       w_idx,
                'window_start': w_start,
                'total_cost_rs': metrics['total_cost_rs'],
                'shield_fires':  metrics['shield_fires'],
            })
            print('.', end='', flush=True)

        mean_cost   = np.mean(window_costs)
        std_cost    = np.std(window_costs)
        mean_shield = np.mean(window_shields)
        print(f"  cost={mean_cost:.2f}+/-{std_cost:.2f}  shields={mean_shield:.1f}")

    # Save detailed rows
    out_path = os.path.join(RESULTS_DIR, 'efficiency_sensitivity.csv')
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Print summary table
    print("\n" + "=" * 60)
    print(f"{'eta':>6}  {'Cost mean (Rs.)':>18}  {'Cost std':>10}  {'Shield mean':>12}")
    print("-" * 60)
    for eta in ETA_LEVELS:
        eta_rows = [r for r in rows if r['eta'] == eta]
        costs    = [r['total_cost_rs'] for r in eta_rows]
        shields  = [r['shield_fires']  for r in eta_rows]
        print(f"{eta:>6.2f}  {np.mean(costs):>18.4f}  {np.std(costs):>10.4f}  {np.mean(shields):>12.2f}")
    print("=" * 60)
    print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
