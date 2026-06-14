from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sq_drl.deployment.onnx_inference import OnnxPolicy
from sq_drl.env.microgrid_env import MicrogridEnv
from sq_drl.safety.shield import apply_soc_shield
from sq_drl.utils.config import load_config, save_config_snapshot


def build_test_observations(env: MicrogridEnv, boundary_socs: bool = True) -> np.ndarray:
    observations = []
    soc_values = [float(env.config["battery"]["initial_soc"])]
    if boundary_socs:
        soc_values.extend([env.SOC_MIN, env.SOC_MIN + 0.01, env.SOC_MAX - 0.01, env.SOC_MAX])
    for idx in range(env.total_steps):
        _, (solar, load, price) = env._get_environmental_data(idx)
        for soc in soc_values:
            observations.append([solar, load, soc, price])
    return np.asarray(observations, dtype=np.float32)


def analyze_quantization_safety(config: dict) -> pd.DataFrame:
    env = MicrogridEnv(config=config, split="test")
    fp32 = OnnxPolicy(config["deployment"]["fp32_onnx"])
    int8 = OnnxPolicy(config["deployment"]["int8_onnx"])
    observations = build_test_observations(env, boundary_socs=True)
    rows = []
    for idx, obs in enumerate(observations):
        fp_action, _ = fp32.predict_action(obs)
        int_action, _ = int8.predict_action(obs)
        fp_shield = apply_soc_shield(fp_action, float(obs[2]), env.safety_cfg)
        int_shield = apply_soc_shield(int_action, float(obs[2]), env.safety_cfg)
        disagreement = fp_action != int_action
        boundary_disagreement = disagreement and (fp_shield.shield_fired or int_shield.shield_fired)
        post_shield_violation = not (
            env.SOC_MIN <= fp_shield.projected_soc <= env.SOC_MAX
            and env.SOC_MIN <= int_shield.projected_soc <= env.SOC_MAX
        )
        rows.append(
            {
                "state_idx": idx,
                "soc": float(obs[2]),
                "fp32_action": fp_action,
                "int8_action": int_action,
                "fp32_safe_action": fp_shield.safe_action,
                "int8_safe_action": int_shield.safe_action,
                "fp32_shield_fired": int(fp_shield.shield_fired),
                "int8_shield_fired": int(int_shield.shield_fired),
                "disagreement": int(disagreement),
                "boundary_disagreement": int(boundary_disagreement),
                "post_shield_violation": int(post_shield_violation),
            }
        )

    df = pd.DataFrame(rows)
    results_dir = Path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    statistics_dir = results_dir / "statistics"
    tables_dir = results_dir / "tables"
    statistics_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(statistics_dir / "quantization_safety.csv", index=False)
    summary = pd.DataFrame(
        [
            {
                "n_states": len(df),
                "disagreement_count": int(df["disagreement"].sum()),
                "disagreement_pct": float(df["disagreement"].mean() * 100.0),
                "boundary_disagreement_count": int(df["boundary_disagreement"].sum()),
                "boundary_disagreement_pct": float(df["boundary_disagreement"].mean() * 100.0),
                "post_shield_violation_count": int(df["post_shield_violation"].sum()),
                "post_shield_violation_pct": float(df["post_shield_violation"].mean() * 100.0),
            }
        ]
    )
    summary.to_csv(tables_dir / "table_quantization_safety.csv", index=False)
    save_config_snapshot(config, statistics_dir / "quantization_safety.config.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    summary = analyze_quantization_safety(load_config(args.config))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
