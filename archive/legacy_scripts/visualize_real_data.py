import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from microgrid_env import MicrogridEnv

print("Loading Environment and Model...")
env = MicrogridEnv('processed-dataset/data.csv')
model = DQN.load("dqn_microgrid_baseline")

obs, _ = env.reset()

# Data arrays for plotting
soc_history = []
solar_history = []
load_history = []
price_history = []
cost_history = []

# Simulate 3 Days (72 hours)
hours_to_simulate = 72
print(f"Simulating {hours_to_simulate} hours...")

for _ in range(hours_to_simulate):
    # deterministic=True means the AI uses its absolute best guess (no exploration)
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    
    # Store the actual NORMALIZED values the AI sees for the plot
    solar_history.append(obs[0])
    load_history.append(obs[1])
    soc_history.append(obs[2])
    price_history.append(obs[3])
    cost_history.append(info['cost_rs'])

# Plotting the results
fig, ax1 = plt.subplots(figsize=(14, 7))

# Plot normalized values on the primary Y-axis
ax1.plot(soc_history, label='Battery SoC (0-1)', color='green', linewidth=3)
ax1.plot(solar_history, label='Solar Power', color='orange', linestyle='--', alpha=0.8)
ax1.plot(load_history, label='House Load', color='blue', linestyle=':', alpha=0.6)

# --- ADDED: THE DASHED SAFETY THRESHOLD LINES ---
ax1.axhline(y=0.05, color='black', linestyle='--', alpha=0.8, label='5% Safety Lower Bound')
ax1.axhline(y=0.95, color='black', linestyle='--', alpha=0.8, label='95% Safety Upper Bound')

# --- ADDED: EXPAND THE Y-AXIS TO REVEAL THE GAP ---
ax1.set_ylim(-0.05, 1.05) 

ax1.set_xlabel("Hours (3-Day Window)", fontsize=12)
ax1.set_ylabel("Normalized State (0.0 to 1.0)", fontsize=12)
ax1.grid(True, alpha=0.3)

# Create a secondary Y-axis for the CEB Price
ax2 = ax1.twinx()
ax2.plot(price_history, label='CEB Price Scale', color='red', alpha=0.3, linewidth=20)
ax2.set_ylabel("Price Level (Rs. 13 -> Rs. 54)", color='red', fontsize=12)

# Combine legends
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

# Updated the title to reflect the safety bounds
plt.title("SQ-DRL Agent: 72-Hour Real-World Load Balancing (With Safety Bounds)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print(f"Total CEB Grid Cost over 3 days: Rs. {sum(cost_history):.2f}")