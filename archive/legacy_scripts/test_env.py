from microgrid_env import MicrogridEnv

env = MicrogridEnv()
obs, _ = env.reset()

for _ in range(5):
    action = env.action_space.sample() # Random AI action
    obs, reward, done, _, info = env.step(action)
    print(f"Action: {action} | Safe Action: {info['safe_action']} | SoC: {obs[2]:.2f} | Reward: {reward:.2f}")