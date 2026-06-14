from __future__ import annotations

import time
from pathlib import Path

import numpy as np


class OnnxPolicy:
    """Small ONNX Runtime wrapper returning deterministic argmax actions."""

    def __init__(self, model_path: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        self.model_path = str(model_path)
        self.session = ort.InferenceSession(self.model_path, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_logits(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32).reshape(1, 4)
        return self.session.run(None, {self.input_name: obs})[0]

    def predict_action(self, observation: np.ndarray) -> tuple[int, float]:
        start = time.perf_counter()
        logits = self.predict_logits(observation)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return int(np.argmax(logits)), latency_ms


class ConstantPolicy:
    """Test helper and deterministic fallback for API unit tests."""

    def __init__(self, action: int):
        self.action = int(action)

    def predict_action(self, observation: np.ndarray) -> tuple[int, float]:
        return self.action, 0.0

