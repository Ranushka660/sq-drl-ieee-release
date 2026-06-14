import numpy as np

from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.utils.config import load_config


def test_soc_stays_within_bounds_for_repeated_unsafe_actions():
    config = load_config()
    env = MicrogridEnv(config=config, ideal_battery=True, terminal_soc_constraint=False)
    env.set_window(0, initial_soc=0.94)
    for _ in range(20):
        _, _, _, _, info = env.step(0)
        assert env.SOC_MIN <= info["soc"] <= env.SOC_MAX
    env.set_window(0, initial_soc=0.06)
    for _ in range(20):
        _, _, _, _, info = env.step(1)
        assert env.SOC_MIN <= info["soc"] <= env.SOC_MAX


def test_terminal_soc_penalty_applies_when_final_soc_below_initial():
    config = load_config()
    config["environment"]["episode_length"] = 1
    env = MicrogridEnv(config=config, ideal_battery=True, terminal_soc_constraint=True)
    env.set_window(0, initial_soc=0.5)
    _, reward, terminated, _, info = env.step(1)
    assert terminated
    assert info["terminal_penalty_rs"] > 0
    assert reward < 0


def test_battery_efficiency_changes_soc_delta():
    config = load_config()
    env = MicrogridEnv(config=config, terminal_soc_constraint=False)
    env.set_window(0, initial_soc=0.5)
    _, _, _, _, info = env.step(0)
    assert np.isclose(info["soc"], 0.5 + 0.2 * config["battery"]["charge_efficiency"])

