"""
Stage 3, Fix #10 — FP32 vs INT8 ONNX action agreement test.

Steps:
  1. Export best PPO policy (seed=99) to FP32 ONNX  (sq_drl_agent.onnx)
  2. Quantize to dynamic INT8/UINT8                  (sq_drl_agent_quantized.onnx)
  3. Run both models on all 8,784 dataset observations
  4. Compare greedy action (argmax of action logits) agreement

Metric reported in paper: "FP32–INT8 action agreement across N states"

Exports only the deterministic actor (feature extractor + MLP + action head)
so argmax(logits) gives a well-defined, varied, deterministic action.

Output: results/fp32_vs_int8.csv  +  console summary
"""
import os
import csv
import numpy as np
import torch
import pandas as pd
from stable_baselines3 import PPO
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

BEST_SEED     = 99
MODEL_PATH    = f'models/ppo_seed_{BEST_SEED}'
DATA_FILE     = 'processed-dataset/data.csv'
FP32_PATH     = 'sq_drl_agent.onnx'
INT8_PATH     = 'sq_drl_agent_quantized.onnx'
RESULTS_DIR   = 'results'

os.makedirs(RESULTS_DIR, exist_ok=True)


class DeterministicActor(torch.nn.Module):
    """Exports only the actor logits — argmax gives the deterministic action."""
    def __init__(self, policy):
        super().__init__()
        self.features_extractor = policy.features_extractor
        self.mlp_extractor      = policy.mlp_extractor
        self.action_net         = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features     = self.features_extractor(obs)
        latent_pi, _ = self.mlp_extractor(features)
        return self.action_net(latent_pi)   # shape [batch, n_actions=3]


# ---------------------------------------------------------------------------
# Step 1: Export FP32 ONNX (deterministic actor only)
# ---------------------------------------------------------------------------
def export_fp32(model_path: str, out_path: str):
    print(f"Exporting FP32 ONNX: {out_path} ...")
    model = PPO.load(model_path, device='cpu')
    actor = DeterministicActor(model.policy)
    actor.eval()
    dummy = torch.randn(1, 4)
    torch.onnx.export(
        actor,
        dummy,
        out_path,
        opset_version=11,
        input_names=['observation'],
        output_names=['action_logits'],
        dynamic_axes={'observation': {0: 'batch'}, 'action_logits': {0: 'batch'}},
    )
    size_kb = os.path.getsize(out_path) / 1024
    print(f"  FP32 model size: {size_kb:.2f} KB")


# ---------------------------------------------------------------------------
# Step 2: Quantize to INT8
# ---------------------------------------------------------------------------
def quantize_int8(fp32_path: str, int8_path: str):
    print(f"Quantizing to INT8: {int8_path} ...")
    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        weight_type=QuantType.QUInt8,
    )
    size_fp32 = os.path.getsize(fp32_path) / 1024
    size_int8 = os.path.getsize(int8_path) / 1024
    ratio = (1 - size_int8 / size_fp32) * 100
    print(f"  FP32: {size_fp32:.2f} KB  |  INT8: {size_int8:.2f} KB  "
          f"|  Reduction: {ratio:.1f}%")
    return size_fp32, size_int8


# ---------------------------------------------------------------------------
# Step 3: Build observation matrix from dataset
# ---------------------------------------------------------------------------
def build_observations(data_file: str) -> np.ndarray:
    df = pd.read_csv(data_file)
    max_solar = 5.0
    max_load  = 5.0
    max_price = 54.0

    norm_solar = np.clip(df['solar_kw'].values / max_solar, 0.0, 1.0)
    norm_load  = np.clip(df['load_kw'].values / max_load,  0.0, 1.0)
    norm_price = df['price_per_kwh'].values / max_price
    soc_col    = np.full(len(df), 0.5)   # neutral SoC for coverage test

    obs = np.stack([norm_solar, norm_load, soc_col, norm_price], axis=1)
    return obs.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 4: Run both sessions and compare
# ---------------------------------------------------------------------------
def compare_sessions(fp32_path: str, int8_path: str,
                     observations: np.ndarray) -> dict:
    fp32_sess = ort.InferenceSession(fp32_path,
                    providers=['CPUExecutionProvider'])
    int8_sess = ort.InferenceSession(int8_path,
                    providers=['CPUExecutionProvider'])

    input_name = fp32_sess.get_inputs()[0].name

    n_states  = len(observations)
    fp32_acts = np.zeros(n_states, dtype=np.int64)
    int8_acts = np.zeros(n_states, dtype=np.int64)

    print(f"Running inference on {n_states:,} states ...", end='', flush=True)
    for i, obs in enumerate(observations):
        inp = obs.reshape(1, 4)
        fp32_out = fp32_sess.run(None, {input_name: inp})[0]   # first output
        int8_out = int8_sess.run(None, {input_name: inp})[0]

        fp32_acts[i] = int(np.argmax(fp32_out))
        int8_acts[i] = int(np.argmax(int8_out))

        if (i + 1) % 1000 == 0:
            print('.', end='', flush=True)
    print()

    agreements    = int(np.sum(fp32_acts == int8_acts))
    agreement_pct = agreements / n_states * 100
    print(f"  Agreement: {agreements}/{n_states} ({agreement_pct:.4f}%)")

    # Per-action breakdown
    breakdown = {}
    for a in range(3):
        label = {0: 'Charge', 1: 'Discharge', 2: 'Idle'}[a]
        mask  = fp32_acts == a
        if mask.sum() > 0:
            agree_a = int(np.sum(fp32_acts[mask] == int8_acts[mask]))
            breakdown[label] = {'fp32_count': int(mask.sum()),
                                'agree': agree_a,
                                'pct': agree_a / mask.sum() * 100}
        else:
            breakdown[label] = {'fp32_count': 0, 'agree': 0, 'pct': 100.0}

    return {
        'n_states':       n_states,
        'agreements':     agreements,
        'agreement_pct':  round(agreement_pct, 6),
        'breakdown':      breakdown,
    }


def main():
    print("=" * 60)
    print("Stage 3 Fix #10 — FP32 vs INT8 ONNX Agreement Test")
    print(f"Model: {MODEL_PATH}.zip  |  Seed: {BEST_SEED}")
    print("=" * 60)

    export_fp32(MODEL_PATH, FP32_PATH)
    size_fp32, size_int8 = quantize_int8(FP32_PATH, INT8_PATH)

    observations = build_observations(DATA_FILE)
    result = compare_sessions(FP32_PATH, INT8_PATH, observations)

    # Save CSV
    out_path = os.path.join(RESULTS_DIR, 'fp32_vs_int8.csv')
    rows = [
        {'metric': 'n_states',       'value': result['n_states']},
        {'metric': 'agreements',     'value': result['agreements']},
        {'metric': 'agreement_pct',  'value': result['agreement_pct']},
        {'metric': 'fp32_size_kb',   'value': round(size_fp32, 2)},
        {'metric': 'int8_size_kb',   'value': round(size_int8, 2)},
        {'metric': 'size_reduction_pct',
         'value': round((1 - size_int8 / size_fp32) * 100, 2)},
    ]
    for label, d in result['breakdown'].items():
        rows.append({
            'metric': f'{label}_agree_pct',
            'value': round(d['pct'], 4),
        })

    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['metric', 'value'])
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 60)
    print(f"FP32 size:        {size_fp32:.2f} KB")
    print(f"INT8 size:        {size_int8:.2f} KB")
    print(f"Action agreement: {result['agreement_pct']:.4f}%  "
          f"({result['agreements']:,} / {result['n_states']:,})")
    print("\nPer-action agreement:")
    for label, d in result['breakdown'].items():
        print(f"  {label:<12}: {d['agree']}/{d['fp32_count']} "
              f"({d['pct']:.2f}%)")
    print("=" * 60)
    print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
