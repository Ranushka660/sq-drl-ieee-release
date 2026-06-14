import requests
import matplotlib.pyplot as plt
import numpy as np
import time
from microgrid_env import MicrogridEnv

# The IP address of your Raspberry Pi
PI_URL = "http://192.168.1.36:5000/predict"

print("Connecting to Edge Device...")
env = MicrogridEnv('processed-dataset/data.csv')
obs, _ = env.reset()

# Setup Live Plotting
plt.ion()
fig, ax1 = plt.subplots(figsize=(12, 6))
fig.canvas.manager.set_window_title('Hardware-in-the-Loop (HIL) Simulation')

soc_data, solar_data, load_data = [], [], []
hours = []

print("Starting Live HIL Simulation...")

for hour in range(72): # Simulate 3 days live
    # 1. Send the state over Wi-Fi to the Raspberry Pi
    payload = {"observation": obs.tolist()}
    
    try:
        response = requests.post(PI_URL, json=payload).json()
        action = response["action"]
        pi_latency = response["latency_ms"]
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the Raspberry Pi. Is the server running?")
        break

    # 2. Step the PC Environment based on the Pi's decision
    obs, reward, done, truncated, info = env.step(action)
    
    # 3. Store data for live plotting
    hours.append(hour)
    solar_data.append(obs[0])
    load_data.append(obs[1])
    soc_data.append(obs[2])
    
    # 4. Live Terminal Output
    action_text = ["CHARGE", "DISCHARGE", "IDLE"][action]
    price_level = obs[3] * 54 # Un-normalize price for display
    print(f"Hour {hour:02d} | Pi Latency: {pi_latency:0.4f}ms | Price: Rs.{price_level:0.0f} | Action: {action_text}")
    
    # 5. Update the Graph
    ax1.clear()
    ax1.plot(hours, soc_data, label='Battery SoC', color='green', linewidth=3)
    ax1.plot(hours, solar_data, label='Solar', color='orange', linestyle='--')
    ax1.plot(hours, load_data, label='Load', color='blue', linestyle=':')
    ax1.set_xlim(0, 72)
    ax1.set_ylim(0, 1.1)
    ax1.set_title("Live Edge Inference Dashboard")
    ax1.legend(loc='upper left')
    
    plt.pause(0.5) # Pause to make the simulation watchable

plt.ioff()
print("Simulation Complete. Close the graph window to exit.")
plt.show()