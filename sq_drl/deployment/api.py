from __future__ import annotations

import time
from typing import Any

import numpy as np
import psutil
from flask import Flask, jsonify, request

from sq_drl.deployment.onnx_inference import OnnxPolicy
from sq_drl.safety.shield import ACTION_LABELS, BatterySafetyConfig, apply_soc_shield
from sq_drl.utils.config import load_config


def create_app(config: dict[str, Any] | None = None, policy=None) -> Flask:
    cfg = config or load_config()
    battery_cfg = BatterySafetyConfig.from_dict(cfg["battery"])
    if policy is None:
        policy = OnnxPolicy(cfg["deployment"].get("active_onnx", cfg["deployment"]["int8_onnx"]))

    app = Flask(__name__)
    app.config["SQ_DRL_CONFIG"] = cfg
    app.config["SQ_DRL_POLICY"] = policy
    app.config["SQ_DRL_SAFETY"] = battery_cfg

    @app.route("/predict", methods=["POST"])
    def predict():
        payload = request.get_json(force=True)
        obs = np.asarray(payload["observation"], dtype=np.float32).reshape(4)
        soc = float(payload.get("soc", obs[2]))

        start = time.perf_counter()
        raw_action, model_latency_ms = app.config["SQ_DRL_POLICY"].predict_action(obs)
        shield = apply_soc_shield(raw_action, soc, app.config["SQ_DRL_SAFETY"])
        total_latency_ms = (time.perf_counter() - start) * 1000.0

        return jsonify(
            {
                "raw_action": int(shield.raw_action),
                "raw_action_label": ACTION_LABELS[int(shield.raw_action)],
                "safe_action": int(shield.safe_action),
                "safe_action_label": ACTION_LABELS[int(shield.safe_action)],
                "shield_fired": bool(shield.shield_fired),
                "projected_soc": round(float(shield.projected_soc), 6),
                "raw_projected_soc": round(float(shield.raw_projected_soc), 6),
                "latency_ms": round(float(total_latency_ms), 4),
                "model_latency_ms": round(float(model_latency_ms), 4),
            }
        )

    @app.route("/stats", methods=["GET"])
    def stats():
        ram = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=0.1)
        model_path = getattr(app.config["SQ_DRL_POLICY"], "model_path", "injected-policy")
        return jsonify(
            {
                "ram_used_mb": round(ram.used / 1024 / 1024, 1),
                "ram_total_mb": round(ram.total / 1024 / 1024, 1),
                "ram_pct": round(ram.percent, 1),
                "cpu_pct": round(cpu, 1),
                "model": model_path,
                "model_type": app.config["SQ_DRL_CONFIG"].get("deployment", {}).get("active_model_type", "INT8"),
                "quantization": "INT8 dynamic when int8_onnx is used",
                "safety": "Tier-1 SoC next-state feasibility shield applied after ONNX inference",
            }
        )

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"})

    return app

