from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.utils.config import load_config


def test_reset_reproducibility_with_seed():
    config = load_config()
    env1 = MicrogridEnv(config=config)
    env2 = MicrogridEnv(config=config)
    obs1, _ = env1.reset(seed=123)
    obs2, _ = env2.reset(seed=123)
    assert obs1.tolist() == obs2.tolist()
