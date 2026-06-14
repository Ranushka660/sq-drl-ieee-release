"""
chapter6_comparison.py
Results & Evaluation — Chapter 6 comparison study.

Three-way evaluation: Safe PPO (SQ-DRL proposed) vs DQN baseline vs Unsafe PPO (ablation).
All agents start from the same dataset offset for a fair, reproducible comparison.

Outputs (saved to results/ directory):
  fig6_1_safe_ppo_72h.png/pdf        — SQ-DRL 72-hour timeline
  fig6_2_dqn_72h.png/pdf             — DQN baseline 72-hour timeline
  fig6_3_unsafe_ppo_ablation.png/pdf — Safety ablation: unsafe PPO SoC trace
  fig6_4_soc_comparison.png/pdf      — 3-way SoC overlay
  fig6_5_cost_bar.png/pdf            — PPO vs DQN total-cost bar chart
  fig6_6_cumulative_cost.png/pdf     — Cumulative cost over time
  fig6_7_action_dist.png/pdf         — Action distribution grouped bar
  metrics_summary.json               — All numeric results for thesis tables

Usage: python chapter6_comparison.py
"""

import os
import json
import time
import numpy as np

import matplotlib
matplotlib.use('Agg')   # save without opening a GUI window
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from stable_baselines3 import PPO, DQN
from microgrid_env import MicrogridEnv   # existing file — not modified

# ─── Configuration ────────────────────────────────────────────────────────────
HOURS       = 72          # 3-day evaluation window
START_STEP  = 4200        # fixed dataset offset (reproducible across all three agents)
INITIAL_SOC = 0.5         # 50 % battery at episode start
FIG_DPI     = 200
RESULTS_DIR = "results"

# Consistent colour palette
C_PPO    = "#1976D2"   # blue  — Safe PPO / SQ-DRL
C_DQN    = "#F57C00"   # amber — DQN baseline
C_UNSAFE = "#D32F2F"   # red   — Unsafe PPO (ablation)
C_SOLAR  = "#FDD835"   # yellow
C_LOAD   = "#43A047"   # green
C_SAFETY = "#B71C1C"   # dark red for safety bound lines

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": FIG_DPI,
})

os.makedirs(RESULTS_DIR, exist_ok=True)
HOURS_X = list(range(HOURS))


# ─── Unsafe environment (subclassed here — original microgrid_env.py untouched) ─
class UnsafeMicrogridEnv(MicrogridEnv):
    """
    Ablation variant: both the pre-action safety shield AND the hard physics
    clamp (5 %–95 %) are removed.  The battery can reach the absolute
    destruction limits of 0 % and 100 % SoC.
    """

    def _apply_safety_shield(self, action, soc):
        return action   # no override

    def step(self, action):
        safe_action = action
        (real_solar, real_load, real_price), _ = self._get_environmental_data(
            self.current_step)

        battery_power_used = 0.0
        if safe_action == 0:   # charge
            self.soc = min(1.0, self.soc + self.max_charge_rate / self.max_battery_cap)
            battery_power_used = -self.max_charge_rate
        elif safe_action == 1:  # discharge
            self.soc = max(0.0, self.soc - self.max_charge_rate / self.max_battery_cap)
            battery_power_used = self.max_charge_rate

        # Only physical hard limits (0 and 1) — 5 %/95 % guardrails removed
        self.soc = float(np.clip(self.soc, 0.0, 1.0))

        net_load = real_load - real_solar - battery_power_used
        energy_bought = max(0.0, net_load)
        cost_rs = energy_bought * real_price
        reward = -(cost_rs / 100.0)

        self.current_step += 1
        _, (ns, nl, np_) = self._get_environmental_data(self.current_step)
        self.state = np.array([ns, nl, self.soc, np_], dtype=np.float32)
        terminated = (self.current_step % 168 == 0)

        return self.state, reward, terminated, False, {
            "safe_action": safe_action,
            "cost_rs": cost_rs,
        }


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _deterministic_start(env, start_step=START_STEP, soc=INITIAL_SOC):
    """
    Force the environment to a fixed, reproducible starting state without
    relying on the random seed inside env.reset().
    Does not modify microgrid_env.py.
    """
    env.reset()                          # initialises internals (SoC, data, etc.)
    env.current_step = start_step % env.total_steps
    env.soc = soc
    _, (norm_solar, norm_load, norm_price) = env._get_environmental_data(
        env.current_step)
    obs = np.array(
        [norm_solar, norm_load, env.soc, norm_price], dtype=np.float32)
    env.state = obs
    return obs


def run_evaluation(model, env, label="agent"):
    """
    Run `model` in `env` for HOURS steps from the fixed starting point.
    Returns a metrics dict with per-step arrays and summary scalars.
    """
    print(f"  Running {label} ...")
    obs = _deterministic_start(env)

    soc_hist, solar_hist, load_hist, price_hist = [], [], [], []
    cost_hist, action_hist = [], []
    shield_hits, violations = 0, 0

    for _ in range(HOURS):
        raw_action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(raw_action)

        soc_hist.append(obs[2])
        solar_hist.append(obs[0] * env.max_solar)
        load_hist.append(obs[1] * env.max_load)
        price_hist.append(obs[3] * env.max_price)
        cost_hist.append(info["cost_rs"])
        action_hist.append(int(raw_action))

        safe = info.get("safe_action", raw_action)
        if safe != raw_action:
            shield_hits += 1
        if obs[2] < 0.05 or obs[2] > 0.95:
            violations += 1

    return {
        "label":        label,
        "soc":          soc_hist,
        "solar_kw":     solar_hist,
        "load_kw":      load_hist,
        "price":        price_hist,
        "cost_rs":      cost_hist,
        "actions":      action_hist,
        "total_cost":   round(sum(cost_hist), 2),
        "avg_hourly":   round(sum(cost_hist) / HOURS, 2),
        "shield_hits":  shield_hits,
        "violations":   violations,
    }


def _save(name):
    for ext in ("png", "pdf"):
        path = os.path.join(RESULTS_DIR, f"{name}.{ext}")
        plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"    Saved → results/{name}.png / .pdf")


def _price_shading(ax, price_hist):
    """Shade CEB tariff periods (off-peak / day / peak)."""
    i = 0
    while i < len(price_hist):
        p = price_hist[i]
        j = i + 1
        while j < len(price_hist) and price_hist[j] == p:
            j += 1
        colour = "#FFE8E8" if p >= 50 else ("#FFFDE8" if p >= 24 else "#E8F4FF")
        ax.axvspan(i, j, alpha=0.45, color=colour, zorder=0)
        i = j


# ─── Figure 6.1 — Safe PPO (SQ-DRL) 72-hour timeline ─────────────────────────

def fig1_safe_ppo(m):
    print("\n[Fig 6.1] Safe PPO 72-hour timeline")
    fig, ax1 = plt.subplots(figsize=(13, 5))
    _price_shading(ax1, m["price"])

    ax1.plot(HOURS_X, m["soc"],
             color=C_PPO, linewidth=2.5, label="Battery SoC (SQ-DRL PPO)", zorder=3)
    ax1.plot(HOURS_X, [s / 5.0 for s in m["solar_kw"]],
             color=C_SOLAR, linestyle="--", alpha=0.85, label="Solar Output (norm.)")
    ax1.plot(HOURS_X, [l / 5.0 for l in m["load_kw"]],
             color=C_LOAD, linestyle=":", alpha=0.85, label="House Load (norm.)")

    ax1.axhline(0.05, color=C_SAFETY, linestyle="--", linewidth=1.2,
                label="5 % Safety Bound")
    ax1.axhline(0.95, color=C_SAFETY, linestyle="--", linewidth=1.2,
                label="95 % Safety Bound")
    ax1.set_ylim(-0.05, 1.12)
    ax1.set_xlabel("Hour (3-day window)")
    ax1.set_ylabel("Normalised Value  (0 – 1)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", framealpha=0.9)

    ax2 = ax1.twinx()
    ax2.fill_between(HOURS_X, m["price"], alpha=0.12, color="#7B1FA2")
    ax2.set_ylabel("CEB Price  (Rs./kWh)", color="#7B1FA2")
    ax2.tick_params(axis="y", labelcolor="#7B1FA2")
    ax2.set_ylim(0, 80)

    # Legend patches for tariff zones
    patches = [
        mpatches.Patch(color="#E8F4FF", alpha=0.8, label="Off-peak  Rs.13"),
        mpatches.Patch(color="#FFFDE8", alpha=0.8, label="Day  Rs.25"),
        mpatches.Patch(color="#FFE8E8", alpha=0.8, label="Peak  Rs.54"),
    ]
    ax1.legend(
        ax1.get_legend_handles_labels()[0] + patches,
        ax1.get_legend_handles_labels()[1] + [p.get_label() for p in patches],
        loc="upper left", framealpha=0.9, ncol=2, fontsize=8,
    )

    plt.title(
        f"SQ-DRL (Safe PPO): 72-Hour Load Balancing\n"
        f"Grid Cost: Rs. {m['total_cost']:.2f}  |  "
        f"SoC Violations: {m['violations']}  |  "
        f"Shield Activations: {m['shield_hits']}",
        fontweight="bold",
    )
    plt.tight_layout()
    _save("fig6_1_safe_ppo_72h")


# ─── Figure 6.2 — DQN baseline 72-hour timeline ───────────────────────────────

def fig2_dqn(m):
    print("\n[Fig 6.2] DQN baseline 72-hour timeline")
    fig, ax1 = plt.subplots(figsize=(13, 5))
    _price_shading(ax1, m["price"])

    ax1.plot(HOURS_X, m["soc"],
             color=C_DQN, linewidth=2.5, label="Battery SoC (DQN)", zorder=3)
    ax1.plot(HOURS_X, [s / 5.0 for s in m["solar_kw"]],
             color=C_SOLAR, linestyle="--", alpha=0.85, label="Solar Output (norm.)")
    ax1.plot(HOURS_X, [l / 5.0 for l in m["load_kw"]],
             color=C_LOAD, linestyle=":", alpha=0.85, label="House Load (norm.)")

    ax1.axhline(0.05, color=C_SAFETY, linestyle="--", linewidth=1.2,
                label="5 % Safety Bound")
    ax1.axhline(0.95, color=C_SAFETY, linestyle="--", linewidth=1.2,
                label="95 % Safety Bound")
    ax1.set_ylim(-0.05, 1.12)
    ax1.set_xlabel("Hour (3-day window)")
    ax1.set_ylabel("Normalised Value  (0 – 1)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", framealpha=0.9)

    ax2 = ax1.twinx()
    ax2.fill_between(HOURS_X, m["price"], alpha=0.12, color="#7B1FA2")
    ax2.set_ylabel("CEB Price  (Rs./kWh)", color="#7B1FA2")
    ax2.tick_params(axis="y", labelcolor="#7B1FA2")
    ax2.set_ylim(0, 80)

    plt.title(
        f"DQN Baseline: 72-Hour Load Balancing\n"
        f"Grid Cost: Rs. {m['total_cost']:.2f}  |  "
        f"SoC Violations: {m['violations']}  |  "
        f"Shield Activations: {m['shield_hits']}",
        fontweight="bold",
    )
    plt.tight_layout()
    _save("fig6_2_dqn_72h")


# ─── Figure 6.3 — Unsafe PPO ablation ─────────────────────────────────────────

def fig3_unsafe_ablation(m):
    print("\n[Fig 6.3] Unsafe PPO ablation")
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(HOURS_X, m["soc"],
            color=C_UNSAFE, linewidth=2.5, label="Battery SoC (Unsafe PPO)", zorder=3)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1.2,
               label="5 % Damage Threshold")
    ax.axhline(0.95, color="black", linestyle="--", linewidth=1.2,
               label="95 % Damage Threshold")
    ax.fill_between(HOURS_X, -0.05, 0.05, alpha=0.12, color="red",
                    label="Battery Damage Zone")
    ax.fill_between(HOURS_X, 0.95, 1.05, alpha=0.12, color="red")

    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel("Hour (3-day window)")
    ax.set_ylabel("Battery SoC  (0.0 – 1.0)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)

    plt.title(
        f"Safety Ablation: PPO Without Hard Constraints (RQ1)\n"
        f"SoC Violations: {m['violations']} / {HOURS} hours  |  "
        f"Grid Cost: Rs. {m['total_cost']:.2f}",
        fontweight="bold",
    )
    plt.tight_layout()
    _save("fig6_3_unsafe_ppo_ablation")


# ─── Figure 6.4 — 3-way SoC comparison ───────────────────────────────────────

def fig4_soc_comparison(safe_m, dqn_m, unsafe_m):
    print("\n[Fig 6.4] 3-way SoC comparison")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

    configs = [
        (axes[0], safe_m,   C_PPO,    "SQ-DRL (Safe PPO)\n[Proposed]"),
        (axes[1], dqn_m,    C_DQN,    "DQN Baseline"),
        (axes[2], unsafe_m, C_UNSAFE, "Unsafe PPO\n[Ablation — no shield]"),
    ]

    for ax, m, colour, title in configs:
        ax.plot(HOURS_X, m["soc"], color=colour, linewidth=2.2, label="SoC")
        ax.axhline(0.05, color=C_SAFETY, linestyle="--", linewidth=1.1)
        ax.axhline(0.95, color=C_SAFETY, linestyle="--", linewidth=1.1)
        ax.fill_between(HOURS_X, -0.05, 0.05, alpha=0.08, color="red")
        ax.fill_between(HOURS_X, 0.95, 1.05, alpha=0.08, color="red")
        ax.set_ylim(-0.05, 1.12)
        ax.set_xlabel("Hour")
        ax.grid(True, alpha=0.2)
        ax.set_title(
            f"{title}\n"
            f"Cost: Rs. {m['total_cost']:.2f}  |  Violations: {m['violations']}",
            fontweight="bold", fontsize=10,
        )

    axes[0].set_ylabel("Battery SoC  (0.0 – 1.0)")

    # Shared legend
    bound_line = plt.Line2D([0], [0], color=C_SAFETY, linestyle="--",
                            linewidth=1.1, label="5 %/95 % Safety Bound")
    fig.legend(handles=[bound_line], loc="lower center",
               ncol=1, framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    plt.suptitle(
        "Battery SoC Comparison: SQ-DRL vs DQN vs Unsafe PPO  (72-Hour Window)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    _save("fig6_4_soc_comparison")


# ─── Figure 6.5 — Total cost bar chart ────────────────────────────────────────

def fig5_cost_bar(safe_m, dqn_m):
    print("\n[Fig 6.5] Cost comparison bar chart")
    labels = ["SQ-DRL (PPO)\n[Proposed]", "DQN Baseline\n[Comparison]"]
    costs  = [safe_m["total_cost"], dqn_m["total_cost"]]
    colours = [C_PPO, C_DQN]
    reduction = (dqn_m["total_cost"] - safe_m["total_cost"]) / dqn_m["total_cost"] * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, costs, color=colours, width=0.42,
                  edgecolor="white", linewidth=1.5)

    for bar, cost in zip(bars, costs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 25,
            f"Rs. {cost:.2f}",
            ha="center", va="bottom", fontweight="bold", fontsize=12,
        )

    # Improvement bracket
    x0, x1 = bars[0].get_x() + bars[0].get_width() / 2, \
              bars[1].get_x() + bars[1].get_width() / 2
    mid_x = (x0 + x1) / 2
    mid_y = (safe_m["total_cost"] + dqn_m["total_cost"]) / 2
    ax.annotate(
        "", xy=(x0, dqn_m["total_cost"] * 0.92),
        xytext=(x0, safe_m["total_cost"] * 1.08),
        arrowprops=dict(arrowstyle="<->", color="black", lw=1.5),
    )
    ax.text(x0 + 0.08, mid_y, f"−{reduction:.1f}%",
            fontsize=12, color="#2E7D32", fontweight="bold")

    ax.set_ylabel("Total Grid Cost over 72 Hours  (Rs.)")
    ax.set_ylim(0, max(costs) * 1.25)
    ax.set_title(
        f"RQ4: Algorithmic Comparison — Grid Cost (72 Hours)\n"
        f"SQ-DRL achieves {reduction:.1f}% cost reduction over DQN baseline",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save("fig6_5_cost_bar")


# ─── Figure 6.6 — Cumulative cost over time ───────────────────────────────────

def fig6_cumulative_cost(safe_m, dqn_m):
    print("\n[Fig 6.6] Cumulative cost over time")
    cum_ppo = np.cumsum(safe_m["cost_rs"])
    cum_dqn = np.cumsum(dqn_m["cost_rs"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(HOURS_X, cum_ppo, color=C_PPO, linewidth=2.5,
            label=f"SQ-DRL PPO  (Rs. {safe_m['total_cost']:.2f} total)")
    ax.plot(HOURS_X, cum_dqn, color=C_DQN, linewidth=2.5,
            label=f"DQN Baseline  (Rs. {dqn_m['total_cost']:.2f} total)")
    ax.fill_between(HOURS_X, cum_ppo, cum_dqn, alpha=0.12, color="green",
                    label="Cost saving area")

    # Day markers
    for day in [24, 48]:
        ax.axvline(day, color="grey", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.text(day + 0.5, ax.get_ylim()[1] * 0.02,
                f"Day {day // 24 + 1}", fontsize=8, color="grey")

    ax.set_xlabel("Hour (3-day window)")
    ax.set_ylabel("Cumulative Grid Cost  (Rs.)")
    ax.set_title("Cumulative Grid Cost: SQ-DRL vs DQN  (72 Hours)",
                 fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save("fig6_6_cumulative_cost")


# ─── Figure 6.7 — Action distribution ────────────────────────────────────────

def fig7_action_dist(safe_m, dqn_m):
    print("\n[Fig 6.7] Action distribution")
    action_labels = ["Charge  (0)", "Discharge  (1)", "Idle  (2)"]
    bar_colours   = [C_PPO, C_DQN]

    def counts(actions):
        return [actions.count(i) / HOURS * 100 for i in range(3)]

    ppo_pct = counts(safe_m["actions"])
    dqn_pct = counts(dqn_m["actions"])

    x = np.arange(3)
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w / 2, ppo_pct, w, label="SQ-DRL (PPO)",
                color=C_PPO, edgecolor="white", linewidth=1.2)
    b2 = ax.bar(x + w / 2, dqn_pct, w, label="DQN Baseline",
                color=C_DQN, edgecolor="white", linewidth=1.2)

    for bar, val in zip(b1, ppo_pct):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=9)
    for bar, val in zip(b2, dqn_pct):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(action_labels)
    ax.set_ylabel("Percentage of Steps  (%)")
    ax.set_title("Action Distribution: SQ-DRL vs DQN  (72-Hour Window)",
                 fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save("fig6_7_action_dist")


# ─── Metrics summary ──────────────────────────────────────────────────────────

def save_and_print_metrics(safe_m, dqn_m, unsafe_m):
    reduction = (
        (dqn_m["total_cost"] - safe_m["total_cost"]) / dqn_m["total_cost"] * 100
    )

    # ONNX model sizes
    sizes = {}
    for tag, path in [("fp32_kb", "sq_drl_agent.onnx"),
                      ("int8_kb", "sq_drl_agent_quantized.onnx")]:
        sizes[tag] = round(os.path.getsize(path) / 1024, 1) if os.path.exists(path) else None

    if sizes["fp32_kb"] and sizes["int8_kb"]:
        sizes["size_reduction_pct"] = round(
            (sizes["fp32_kb"] - sizes["int8_kb"]) / sizes["fp32_kb"] * 100, 1)

    summary = {
        "evaluation_hours": HOURS,
        "dataset_start_step": START_STEP,
        "safe_ppo_sqdrl": {
            "total_cost_rs":      safe_m["total_cost"],
            "avg_hourly_cost_rs": safe_m["avg_hourly"],
            "soc_violations":     safe_m["violations"],
            "shield_activations": safe_m["shield_hits"],
            "action_counts": {
                "charge":    safe_m["actions"].count(0),
                "discharge": safe_m["actions"].count(1),
                "idle":      safe_m["actions"].count(2),
            },
        },
        "dqn_baseline": {
            "total_cost_rs":      dqn_m["total_cost"],
            "avg_hourly_cost_rs": dqn_m["avg_hourly"],
            "soc_violations":     dqn_m["violations"],
            "shield_activations": dqn_m["shield_hits"],
            "action_counts": {
                "charge":    dqn_m["actions"].count(0),
                "discharge": dqn_m["actions"].count(1),
                "idle":      dqn_m["actions"].count(2),
            },
        },
        "cost_reduction_pct": round(reduction, 2),
        "ablation_unsafe_ppo": {
            "total_cost_rs":  unsafe_m["total_cost"],
            "soc_violations": unsafe_m["violations"],
        },
        "model_sizes_kb": sizes,
    }

    json_path = os.path.join(RESULTS_DIR, "metrics_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Metrics JSON → {json_path}")

    # Console table
    print("\n" + "=" * 65)
    print("   CHAPTER 6 — RESULTS SUMMARY TABLE")
    print("=" * 65)
    print(f"   Evaluation window : {HOURS} hours  |  Dataset offset: step {START_STEP}")
    print()
    W = 38
    print(f"   {'Metric':<{W}} {'SQ-DRL (PPO)':>11} {'DQN':>11}")
    print(f"   {'-' * (W + 24)}")
    print(f"   {'Total Grid Cost (Rs.)':<{W}} {safe_m['total_cost']:>11.2f} {dqn_m['total_cost']:>11.2f}")
    print(f"   {'Avg Hourly Cost (Rs./hr)':<{W}} {safe_m['avg_hourly']:>11.2f} {dqn_m['avg_hourly']:>11.2f}")
    print(f"   {'SoC Violations':<{W}} {safe_m['violations']:>11} {dqn_m['violations']:>11}")
    print(f"   {'Shield Activations':<{W}} {safe_m['shield_hits']:>11} {dqn_m['shield_hits']:>11}")
    print(f"   {'Action — Charge':<{W}} {safe_m['actions'].count(0):>11} {dqn_m['actions'].count(0):>11}")
    print(f"   {'Action — Discharge':<{W}} {safe_m['actions'].count(1):>11} {dqn_m['actions'].count(1):>11}")
    print(f"   {'Action — Idle':<{W}} {safe_m['actions'].count(2):>11} {dqn_m['actions'].count(2):>11}")
    print()
    print(f"   Cost Reduction (SQ-DRL vs DQN) : {reduction:.2f}%")
    print()
    print(f"   {'Ablation — Unsafe PPO:'}")
    print(f"   {'  SoC Violations':<{W}} {unsafe_m['violations']:>11} / {HOURS} hours")
    print(f"   {'  Total Cost (Rs.)':<{W}} {unsafe_m['total_cost']:>11.2f}")

    if sizes.get("fp32_kb"):
        print()
        print(f"   {'ONNX FP32 Model Size (KB)':<{W}} {sizes['fp32_kb']:>11}")
        print(f"   {'ONNX INT8 Model Size (KB)':<{W}} {sizes['int8_kb']:>11}")
        print(f"   {'Size Reduction':<{W}} {sizes['size_reduction_pct']:>10.1f}%")

    print("=" * 65)


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    t0 = time.time()
    print("=" * 65)
    print("   SQ-DRL — Chapter 6 Comparison Study")
    print(f"   Safe PPO  vs  DQN  vs  Unsafe PPO")
    print(f"   72-hour window  |  Dataset start: step {START_STEP}")
    print("=" * 65)

    # Load models
    print("\nLoading models ...")
    ppo_model = PPO.load("ppo_microgrid_real_data", device="cpu")
    dqn_model = DQN.load("dqn_microgrid_baseline",  device="cpu")
    print("  Models loaded.")

    # Create separate env instances so steps don't interfere
    print("\nRunning evaluations ...")
    safe_env   = MicrogridEnv("processed-dataset/data.csv")
    dqn_env    = MicrogridEnv("processed-dataset/data.csv")
    unsafe_env = UnsafeMicrogridEnv("processed-dataset/data.csv")

    safe_m   = run_evaluation(ppo_model, safe_env,   "Safe PPO (SQ-DRL)")
    dqn_m    = run_evaluation(dqn_model, dqn_env,    "DQN Baseline")
    unsafe_m = run_evaluation(ppo_model, unsafe_env, "Unsafe PPO (Ablation)")

    # Generate all figures
    print("\nGenerating figures ...")
    fig1_safe_ppo(safe_m)
    fig2_dqn(dqn_m)
    fig3_unsafe_ablation(unsafe_m)
    fig4_soc_comparison(safe_m, dqn_m, unsafe_m)
    fig5_cost_bar(safe_m, dqn_m)
    fig6_cumulative_cost(safe_m, dqn_m)
    fig7_action_dist(safe_m, dqn_m)

    save_and_print_metrics(safe_m, dqn_m, unsafe_m)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s  —  all outputs in: {RESULTS_DIR}/")
