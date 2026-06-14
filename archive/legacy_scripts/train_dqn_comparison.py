from stable_baselines3 import DQN
from microgrid_env import MicrogridEnv
import time

print("Starting Algorithmic Comparison: Training DQN Agent...")
env = MicrogridEnv('processed-dataset/data.csv')

# Initialize the Deep Q-Network
model = DQN(
    "MlpPolicy", 
    env, 
    verbose=1,
    learning_rate=0.0001,
    buffer_size=100000,
    exploration_fraction=0.1, # DQN needs to explore randomly at first
    target_update_interval=250
)

start_time = time.time()
# Train for the exact same amount of steps as your PPO model
model.learn(total_timesteps=250000)
end_time = time.time()

print(f"DQN Training Complete in {round((end_time - start_time)/60, 2)} minutes.")
model.save("dqn_microgrid_baseline")
print("Saved as dqn_microgrid_baseline.zip")