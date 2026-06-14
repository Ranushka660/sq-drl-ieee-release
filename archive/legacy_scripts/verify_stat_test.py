"""
End-to-end verification: loads real trained models, runs against real NREL dataset,
then computes statistical tests. No hardcoded results.
"""
import sys
sys.path.insert(0, r'D:\IIT\Final Project\Implementation\msc-project')

import numpy as np
from scipy import stats
from microgrid_env import MicrogridEnv
from stable_baselines3 import PPO, DQN

DATA      = r'D:\IIT\Final Project\Implementation\msc-project\processed-dataset\data.csv'
PPO_MODEL = r'D:\IIT\Final Project\Implementation\msc-project\ppo_microgrid_real_data'
DQN_MODEL = r'D:\IIT\Final Project\Implementation\msc-project\dqn_microgrid_baseline'

OFFSETS = [720, 2160, 4200, 6240, 7920]
SEASONS = ['Winter', 'Spring', 'Summer', 'Autumn', 'Late Autumn']

# ── Rule-based ────────────────────────────────────────────────────────────────
def rule_based_action(soc, price):
    if price <= 13.5 and soc < 0.95:  return 0
    elif price >= 53.5 and soc > 0.05: return 1
    else:                               return 2

def eval_rule_based(offset):
    env = MicrogridEnv(DATA)
    env.current_step = offset
    env.soc = 0.5
    df = env.df
    total_cost = 0.0
    for step in range(72):
        row    = df.iloc[(offset + step) % env.total_steps]
        action = rule_based_action(env.soc, row['price_per_kwh'])
        if action == 0 and env.soc >= 0.95: action = 2
        if action == 1 and env.soc <= 0.05: action = 2
        if   action == 0: env.soc = min(1.0, env.soc + 0.2)
        elif action == 1: env.soc = max(0.0, env.soc - 0.2)
        env.soc   = float(np.clip(env.soc, 0.05, 0.95))
        batt_pwr  = -2.0 if action == 0 else (2.0 if action == 1 else 0.0)
        net_load  = row['load_kw'] - row['solar_kw'] - batt_pwr
        total_cost += max(0, net_load) * row['price_per_kwh']
    return total_cost

# ── Agent (PPO / DQN) ─────────────────────────────────────────────────────────
def eval_agent(model, offset):
    env = MicrogridEnv(DATA)
    env.current_step = offset
    env.soc = 0.5
    df  = env.df
    obs = np.array([
        df.iloc[offset]['solar_kw']      / 5.0,
        df.iloc[offset]['load_kw']       / 5.0,
        0.5,
        df.iloc[offset]['price_per_kwh'] / 54.0,
    ], dtype=np.float32)
    total_cost = 0.0
    for _ in range(72):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(int(action))
        total_cost += info['cost_rs']
    return total_cost

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading trained models from disk...")
ppo = PPO.load(PPO_MODEL)
dqn = DQN.load(DQN_MODEL)
print(f"  PPO model: {PPO_MODEL}.zip")
print(f"  DQN model: {DQN_MODEL}.zip")
print(f"  Dataset:   {DATA}")
print()

# ── Run evaluations ───────────────────────────────────────────────────────────
print("Running evaluations on real NREL dataset...")
sqdrl_costs      = []
rule_based_costs = []
dqn_costs        = []

print(f"\n{'Window':<22} {'Season':<14} {'SQ-DRL':>10} {'Rule-Based':>12} {'DQN':>10}")
print("-" * 72)

for offset, season in zip(OFFSETS, SEASONS):
    rb  = eval_rule_based(offset)
    ppo_cost = eval_agent(ppo, offset)
    dqn_cost = eval_agent(dqn, offset)

    sqdrl_costs.append(ppo_cost)
    rule_based_costs.append(rb)
    dqn_costs.append(dqn_cost)

    print(f"Offset {offset:<16} {season:<14} {ppo_cost:>10.2f} {rb:>12.2f} {dqn_cost:>10.2f}")

sqdrl      = np.array(sqdrl_costs)
rule_based = np.array(rule_based_costs)
dqn        = np.array(dqn_costs)

# ── Statistics ────────────────────────────────────────────────────────────────
print()
print("=" * 72)
print("DESCRIPTIVE STATISTICS")
print("=" * 72)
print(f"SQ-DRL     mean={np.mean(sqdrl):.2f}  std={np.std(sqdrl, ddof=1):.2f}  "
      f"min={np.min(sqdrl):.2f}  max={np.max(sqdrl):.2f}")
print(f"Rule-Based mean={np.mean(rule_based):.2f}  std={np.std(rule_based, ddof=1):.2f}  "
      f"min={np.min(rule_based):.2f}  max={np.max(rule_based):.2f}")
print(f"DQN        mean={np.mean(dqn):.2f}  std={np.std(dqn, ddof=1):.2f}  "
      f"min={np.min(dqn):.2f}  max={np.max(dqn):.2f}")

print()
print(f"SQ-DRL vs Rule-Based reduction: {(1 - np.mean(sqdrl)/np.mean(rule_based))*100:.2f}%")
print(f"SQ-DRL vs DQN        reduction: {(1 - np.mean(sqdrl)/np.mean(dqn))*100:.2f}%")

print()
print("=" * 72)
print("STATISTICAL SIGNIFICANCE TESTS")
print("=" * 72)

W_rb,  p_rb  = stats.wilcoxon(rule_based, sqdrl, alternative='greater')
W_dqn, p_dqn = stats.wilcoxon(dqn,        sqdrl, alternative='greater')
t_rb,  pt_rb  = stats.ttest_rel(rule_based, sqdrl, alternative='greater')
t_dqn, pt_dqn = stats.ttest_rel(dqn,        sqdrl, alternative='greater')

def cohens_d(a, b):
    d = a - b
    return np.mean(d) / np.std(d, ddof=1)

d_rb  = cohens_d(rule_based, sqdrl)
d_dqn = cohens_d(dqn, sqdrl)

print()
print("Wilcoxon Signed-Rank Test (one-sided: baseline cost > SQ-DRL cost)")
print(f"  vs Rule-Based:  W={W_rb:.0f},  p={p_rb:.4f}  "
      f"{'*** p<0.05 SIGNIFICANT' if p_rb < 0.05 else 'not significant'}")
print(f"  vs DQN:         W={W_dqn:.0f},  p={p_dqn:.4f}  "
      f"{'*** p<0.05 SIGNIFICANT' if p_dqn < 0.05 else 'not significant'}")

print()
print("Paired t-Test (one-sided)")
print(f"  vs Rule-Based:  t={t_rb:.3f},  p={pt_rb:.4f}  "
      f"{'*** p<0.05 SIGNIFICANT' if pt_rb < 0.05 else 'not significant'}")
print(f"  vs DQN:         t={t_dqn:.3f},  p={pt_dqn:.4f}  "
      f"{'*** p<0.05 SIGNIFICANT' if pt_dqn < 0.05 else 'not significant'}")

print()
print("Effect Size (Cohen's d, paired)")
print(f"  vs Rule-Based:  d={d_rb:.3f}  ({'large' if abs(d_rb)>=0.8 else 'medium' if abs(d_rb)>=0.5 else 'small'})")
print(f"  vs DQN:         d={d_dqn:.3f}  ({'large' if abs(d_dqn)>=0.8 else 'medium' if abs(d_dqn)>=0.5 else 'small'})")

print()
print("Consistency check (SQ-DRL cheaper in every window?):")
print(f"  vs Rule-Based: {all(sqdrl < rule_based)}  "
      f"({sum(sqdrl < rule_based)}/5 windows)")
print(f"  vs DQN:        {all(sqdrl < dqn)}  "
      f"({sum(sqdrl < dqn)}/5 windows)")
print()
print("NOTE: All costs computed live from trained model files + real NREL CSV.")
print("      No values were hardcoded in this script.")
