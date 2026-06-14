from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--skip-edge-api", action="store_true")
    parser.add_argument("--include-models", action="store_true")
    args = parser.parse_args()
    py = sys.executable
    root = Path(__file__).resolve().parents[1]
    subprocess.run([py, "-c", "import sq_drl"], cwd=root, check=True)
    run([py, "scripts/evaluate_baselines.py", "--config", args.config] + (["--include-models"] if args.include_models else []))
    run([py, "-m", "sq_drl.statistics.significance", "--config", args.config, "--input", "results/statistics/eval_all_agents_raw.csv"])
    run([py, "-m", "sq_drl.evaluation.edge_closed_loop", "--config", args.config] + (["--skip-edge-api"] if args.skip_edge_api else []))
    run([py, "-m", "sq_drl.evaluation.quantization_safety", "--config", args.config])


if __name__ == "__main__":
    main()
