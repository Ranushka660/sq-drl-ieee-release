"""Raspberry Pi edge inference server for SQ-DRL.

The API never returns a raw neural-network action as the deployable command.
POST /predict returns raw_action plus the shielded safe_action after applying
the same SoC next-state feasibility shield used in simulation.
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.deployment.api import create_app
from sq_drl.utils.config import load_config


def build_config():
    parser = argparse.ArgumentParser(description="SQ-DRL Raspberry Pi edge inference API")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--model-type", choices=["fp32", "int8"], default="int8")
    parser.add_argument("--model-path", default=None, help="Optional ONNX model path override.")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    deployment = config.setdefault("deployment", {})
    if args.model_path:
        selected_model = args.model_path
    elif args.model_type == "fp32":
        selected_model = deployment["fp32_onnx"]
    else:
        selected_model = deployment["int8_onnx"]
    deployment["active_onnx"] = selected_model
    deployment["active_model_type"] = args.model_type.upper()
    if args.host is not None:
        deployment["host"] = args.host
    if args.port is not None:
        deployment["port"] = args.port
    return config


config = build_config()
app = create_app(config)


if __name__ == "__main__":
    deployment = config["deployment"]
    print(f"Starting SQ-DRL Pi server with {deployment['active_model_type']} model: {deployment['active_onnx']}")
    app.run(host=deployment["host"], port=int(deployment["port"]), threaded=False)
