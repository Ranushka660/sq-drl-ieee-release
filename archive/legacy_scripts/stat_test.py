import numpy as np
from scipy import stats

# Results from the 5-window evaluation (run_baselines.py output)
windows = ['Winter (720)', 'Spring (2160)', 'Summer (4200)', 'Autumn (6240)', 'Late Autumn (7920)']

sqdrl      = np.array([813.08, 1270.45, 1280.08, 1123.63,  809.34])
rule_based = np.array([1177.08, 1634.45, 1431.38, 1470.59, 1192.46])
dqn        = np.array([2840.05, 2869.98, 2883.41, 3127.73, 2734.84])

print("=" * 60)
print("PER-WINDOW COSTS (Rs.)")
print("=" * 60)
print(f"{'Window':<22} {'SQ-DRL':>10} {'Rule-Based':>12} {'DQN':>10}")
print("-" * 60)
for i, w in enumerate(windows):
    print(f"{w:<22} {sqdrl[i]:>10.2f} {rule_based[i]:>12.2f} {dqn[i]:>10.2f}")

print()
print("=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)
print(f"SQ-DRL     mean={np.mean(sqdrl):.2f}  std={np.std(sqdrl, ddof=1):.2f}")
print(f"Rule-Based mean={np.mean(rule_based):.2f}  std={np.std(rule_based, ddof=1):.2f}")
print(f"DQN        mean={np.mean(dqn):.2f}  std={np.std(dqn, ddof=1):.2f}")

print()
print("=" * 60)
print("PAIRWISE DIFFERENCES (Rule-Based minus SQ-DRL per window)")
print("=" * 60)
diff_rb = rule_based - sqdrl
diff_dqn = dqn - sqdrl
for i, w in enumerate(windows):
    print(f"{w:<22}  vs Rule-Based: +{diff_rb[i]:.2f}  vs DQN: +{diff_dqn[i]:.2f}")

print()
print("=" * 60)
print("STATISTICAL SIGNIFICANCE TESTS  (n=5 paired windows)")
print("=" * 60)

# 1. Wilcoxon signed-rank test (non-parametric, appropriate for n=5)
stat_rb, p_rb = stats.wilcoxon(rule_based, sqdrl, alternative='greater')
stat_dqn, p_dqn = stats.wilcoxon(dqn, sqdrl, alternative='greater')

print()
print("Wilcoxon Signed-Rank Test (one-sided: baseline > SQ-DRL)")
print(f"  SQ-DRL vs Rule-Based:  W={stat_rb:.1f},  p={p_rb:.4f}  {'*** SIGNIFICANT' if p_rb < 0.05 else '(not significant)'} at alpha=0.05")
print(f"  SQ-DRL vs DQN:         W={stat_dqn:.1f},  p={p_dqn:.4f}  {'*** SIGNIFICANT' if p_dqn < 0.05 else '(not significant)'} at alpha=0.05")

print()

# 2. Paired t-test (parametric)
t_rb, pt_rb = stats.ttest_rel(rule_based, sqdrl, alternative='greater')
t_dqn, pt_dqn = stats.ttest_rel(dqn, sqdrl, alternative='greater')

print("Paired t-Test (one-sided: baseline > SQ-DRL)")
print(f"  SQ-DRL vs Rule-Based:  t={t_rb:.3f},  p={pt_rb:.4f}  {'*** SIGNIFICANT' if pt_rb < 0.05 else '(not significant)'} at alpha=0.05")
print(f"  SQ-DRL vs DQN:         t={t_dqn:.3f},  p={pt_dqn:.4f}  {'*** SIGNIFICANT' if pt_dqn < 0.05 else '(not significant)'} at alpha=0.05")

print()

# 3. Effect size (Cohen's d for paired samples)
def cohens_d_paired(a, b):
    diff = a - b
    return np.mean(diff) / np.std(diff, ddof=1)

d_rb  = cohens_d_paired(rule_based, sqdrl)
d_dqn = cohens_d_paired(dqn, sqdrl)

def interpret_d(d):
    d = abs(d)
    if d >= 0.8: return "large"
    if d >= 0.5: return "medium"
    return "small"

print("Effect Size (Cohen's d, paired)")
print(f"  SQ-DRL vs Rule-Based:  d={d_rb:.3f}  ({interpret_d(d_rb)} effect)")
print(f"  SQ-DRL vs DQN:         d={d_dqn:.3f}  ({interpret_d(d_dqn)} effect)")

print()
print("=" * 60)
print("INTERPRETATION")
print("=" * 60)
print(f"  n = 5 windows (small sample — Wilcoxon preferred over t-test)")
print(f"  With n=5, Wilcoxon can achieve minimum p=0.0625 (one-sided)")
print(f"  This means exact p<0.05 is not achievable with n=5 paired samples.")
print(f"  Report as: p<0.063 (one-sided Wilcoxon), consistent direction")
print(f"  across all 5 windows is itself strong evidence.")
print()
print(f"  All-window consistency check:")
print(f"    SQ-DRL < Rule-Based in all 5 windows: {all(sqdrl < rule_based)}")
print(f"    SQ-DRL < DQN        in all 5 windows: {all(sqdrl < dqn)}")
