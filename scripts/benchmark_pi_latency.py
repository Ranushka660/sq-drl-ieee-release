import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--calls", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()
    config = load_config(args.config)
    pi_base = config["deployment"]["edge_url"].rstrip("/")
    results_dir = config["project"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    rng = np.random.default_rng(config["project"]["seed"])
    observations = [rng.uniform(0.0, 1.0, size=4).astype(np.float32).tolist() for _ in range(args.warmup + args.calls)]

    try:
        health = requests.get(f"{pi_base}/health", timeout=5).json()
        if health.get("status") != "ok":
            raise RuntimeError(health)
    except Exception as exc:
        print(f"Pi server not reachable at {pi_base}: {exc}")
        return

    def run_single(obs):
        t0 = time.perf_counter()
        resp = requests.post(f"{pi_base}/predict", json={"observation": obs}, timeout=10).json()
        round_trip_ms = (time.perf_counter() - t0) * 1000.0
        return round_trip_ms, float(resp.get("latency_ms", 0.0)), int(resp.get("safe_action", -1)), int(resp.get("shield_fired", 0))

    for obs in observations[: args.warmup]:
        run_single(obs)

    round_trip_ms, server_ms, shield_fires = [], [], 0
    action_counts = {0: 0, 1: 0, 2: 0}
    for obs in observations[args.warmup :]:
        rt, sv, action, shield = run_single(obs)
        round_trip_ms.append(rt)
        server_ms.append(sv)
        shield_fires += shield
        if action in action_counts:
            action_counts[action] += 1

    stats = requests.get(f"{pi_base}/stats", timeout=5).json()
    rt = np.array(round_trip_ms)
    sv = np.array(server_ms)
    summary = {
        "n_calls": args.calls,
        "server_mean_ms": round(float(sv.mean()), 4),
        "server_p95_ms": round(float(np.percentile(sv, 95)), 4),
        "rtt_mean_ms": round(float(rt.mean()), 4),
        "rtt_p95_ms": round(float(np.percentile(rt, 95)), 4),
        "shield_fires": shield_fires,
        "ram_used_mb": stats.get("ram_used_mb", ""),
        "ram_pct": stats.get("ram_pct", ""),
        "cpu_pct_during": stats.get("cpu_pct", ""),
        "action_charge_n": action_counts[0],
        "action_discharge_n": action_counts[1],
        "action_idle_n": action_counts[2],
    }
    out_path = os.path.join(results_dir, "pi_latency_benchmark.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)
    print(summary)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
