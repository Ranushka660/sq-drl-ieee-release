"""
Export SQ-DRL PPO policy to FP32 ONNX.

The key fix vs. the naive export: we export only the deterministic actor
network (feature extractor + MLP + action head → logits), NOT the full
stochastic policy.forward() which bakes a sampled action into the ONNX graph
during tracing and returns the same action for every observation.

Inference: action = argmax(onnx_session.run(None, {"observation": obs})[0])
"""
import torch
from stable_baselines3 import PPO


class DeterministicActor(torch.nn.Module):
    """Wraps the PPO actor to output action logits deterministically."""

    def __init__(self, policy):
        super().__init__()
        self.features_extractor = policy.features_extractor
        self.mlp_extractor      = policy.mlp_extractor
        self.action_net         = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features   = self.features_extractor(obs)
        latent_pi, _ = self.mlp_extractor(features)
        return self.action_net(latent_pi)   # shape [batch, n_actions]


MODEL_SRC = "ppo_microgrid_real_data"
ONNX_OUT  = "sq_drl_agent.onnx"

print(f"Loading PPO model: {MODEL_SRC} ...")
model = PPO.load(MODEL_SRC, device="cpu")
actor = DeterministicActor(model.policy)
actor.eval()

dummy = torch.randn(1, 4)

print(f"Exporting deterministic actor to {ONNX_OUT} ...")
torch.onnx.export(
    actor,
    dummy,
    ONNX_OUT,
    opset_version=11,
    input_names=["observation"],
    output_names=["action_logits"],
    dynamic_axes={"observation": {0: "batch"}, "action_logits": {0: "batch"}},
)

import os
size_kb = os.path.getsize(ONNX_OUT) / 1024
print(f"Exported: {ONNX_OUT}  ({size_kb:.2f} KB)")

# Quick sanity check — verify varied actions across a range of observations
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession(ONNX_OUT, providers=["CPUExecutionProvider"])
rng  = np.random.default_rng(0)
test_obs = rng.uniform(0, 1, (20, 4)).astype(np.float32)
actions  = [int(np.argmax(sess.run(None, {"observation": o.reshape(1,4)})[0]))
            for o in test_obs]
unique   = sorted(set(actions))
print(f"Sanity check — actions over 20 random obs: {actions}")
print(f"Unique actions seen: {unique}  (expect 0, 1, and/or 2 — not all same)")
