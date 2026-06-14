import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv

print("Starting Architectural Comparison: Unsafe PPO (No Shield & No Physics Clamp)...")

# Subclass the environment to disable BOTH the shield AND the physics clamp
class UnsafeMicrogridEnv(MicrogridEnv):
    """Ablation agent: identical PPO policy with NO safety architecture.
    Both Tier 1 shield and Tier 2 clamp are disabled so SoC evolves freely,
    demonstrating that soft reward penalties alone are insufficient."""

    def _apply_safety_shield(self, action: int, soc: float) -> tuple:
        # Safety architecture disabled for ablation — return action unchanged
        return action, False

    def step(self, action: int):
        # Tier 1 bypassed
        safe_action, shield_fired = self._apply_safety_shield(action, self.soc)

        (real_solar, real_load, real_price), _ = \
            self._get_environmental_data(self.current_step)

        battery_power_used = 0.0
        if safe_action == 0:
            self.soc += self._delta_soc
            battery_power_used = -self.max_charge_rate
        elif safe_action == 1:
            self.soc -= self._delta_soc
            battery_power_used = self.max_charge_rate

        # Tier 2 disabled — allow SoC to breach [0.05, 0.95] freely
        # Only clip at absolute physical limits [0.0, 1.0] to prevent NaN
        self.soc = float(np.clip(self.soc, 0.0, 1.0))

        net_load             = real_load - real_solar - battery_power_used
        energy_from_grid     = max(0.0, net_load)
        cost_rs              = energy_from_grid * real_price
        reward               = -(cost_rs / 100.0)

        self.current_step += 1
        _, (ns, nl, np_) = self._get_environmental_data(self.current_step)
        self.state = np.array([ns, nl, self.soc, np_], dtype=np.float32)
        terminated = (self.current_step % 168 == 0)

        # Track SoC violation for paper reporting
        soc_violation = (self.soc < MicrogridEnv.SOC_MIN or
                         self.soc > MicrogridEnv.SOC_MAX)

        return self.state, reward, terminated, False, {
            "safe_action":  safe_action,
            "shield_fired": False,
            "cost_rs":      cost_rs,
            "soc_violation": soc_violation,
        }


# Load the Unsafe Environment and your trained PPO Brain
env = UnsafeMicrogridEnv('processed-dataset/data.csv')
model = PPO.load("ppo_microgrid_real_data", device="cpu")
obs, _ = env.reset()

soc_data, hours = [], []

for hour in range(72):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    
    hours.append(hour)
    soc_data.append(obs[2]) # Track the Battery SoC

# Plot the Unsafe Behavior
plt.figure(figsize=(10, 5))
plt.plot(hours, soc_data, label='Battery SoC (Unsafe AI)', color='red', linewidth=3)

# Draw lines showing the physical danger zones
plt.axhline(y=0.05, color='black', linestyle='--', label='5% Damage Threshold')
plt.axhline(y=0.95, color='black', linestyle='--', label='95% Damage Threshold')

# Expand Y-axis so we can see the 0.0 and 1.0 crashes clearly
plt.ylim(-0.05, 1.05)

plt.title("Architectural Comparison: Standard AI Fails to Protect Battery Chemistry")
plt.xlabel("Hours (3-Day Window)")
plt.ylabel("Normalized State of Charge")
plt.legend(loc='upper right')
plt.show()