from __future__ import annotations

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


FIELDNAMES = [
    "model_type",
    "model",
    "n_calls",
    "server_mean_ms",
    "server_std_ms",
    "server_p50_ms",
    "server_p95_ms",
    "server_p99_ms",
    "server_min_ms",
    "server_max_ms",
    "throughput_inf_per_s",
    "rtt_mean_ms",
    "rtt_std_ms",
    "rtt_p50_ms",
    "rtt_p95_ms",
    "rtt_p99_ms",
    "ram_used_mb",
    "ram_total_mb",
    "ram_pct",
    "cpu_pct_during",
    "action_charge_n",
    "action_discharge_n",
    "action_idle_n",
]


def percentile(values: np.ndarray, q: float) -> float:
    return round(float(np.percentile(values, q)), 4)


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def print_comparison(path: Path) -> None:
    if not path.exists():
        return
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    latest = {}
    for row in rows:
        latest[row["model_type"].upper()] = row
    if "FP32" not in latest or "INT8" not in latest:
        print("Comparison pending: run both --model-type FP32 and --model-type INT8.")
        return
    fp32 = latest["FP32"]
    int8 = latest["INT8"]
    fp32_mean = float(fp32["server_mean_ms"])
    int8_mean = float(int8["server_mean_ms"])
    change = ((fp32_mean - int8_mean) / fp32_mean) * 100.0 if fp32_mean > 0 else float("nan")
    print(f"FP32 mean server latency: {fp32_mean:.4f} ms")
    print(f"INT8 mean server latency: {int8_mean:.4f} ms")
    print(f"INT8 latency reduction vs FP32: {change:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the running SQ-DRL Raspberry Pi API.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--edge-url", default=None, help="Example: http://192.168.1.50:5000")
    parser.add_argument("--model-type", required=True, choices=["FP32", "INT8", "fp32", "int8"])
    parser.add_argument("--calls", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--output", default="results/tables/pi_fp32_vs_int8.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    edge_url = (args.edge_url or config["deployment"]["edge_url"]).rstrip("/")
    model_type = args.model_type.upper()

    try:
        health = requests.get(f"{edge_url}/health", timeout=5)
        health.raise_for_status()
        if health.json().get("status") != "ok":
            raise RuntimeError(health.text)
    except Exception as exc:
        raise RuntimeError(f"Pi server not reachable at {edge_url}: {exc}") from exc

    rng = np.random.default_rng(config["project"]["seed"])
    observations = [rng.uniform(0.0, 1.0, size=4).astype(np.float32).tolist() for _ in range(args.warmup + args.calls)]

    def run_single(obs):
        t0 = time.perf_counter()
        resp = requests.post(f"{edge_url}/predict", json={"observation": obs}, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        round_trip_ms = (time.perf_counter() - t0) * 1000.0
        return (
            round_trip_ms,
            float(payload.get("latency_ms", 0.0)),
            int(payload.get("safe_action", -1)),
        )

    for obs in observations[: args.warmup]:
        run_single(obs)

    rtt_ms = []
    server_ms = []
    action_counts = {0: 0, 1: 0, 2: 0}
    for obs in observations[args.warmup :]:
        rtt, server, action = run_single(obs)
        rtt_ms.append(rtt)
        server_ms.append(server)
        if action in action_counts:
            action_counts[action] += 1

    stats = requests.get(f"{edge_url}/stats", timeout=5).json()
    sv = np.asarray(server_ms, dtype=float)
    rt = np.asarray(rtt_ms, dtype=float)
    row = {
        "model_type": model_type,
        "model": stats.get("model", ""),
        "n_calls": args.calls,
        "server_mean_ms": round(float(sv.mean()), 4),
        "server_std_ms": round(float(sv.std(ddof=1)), 4) if len(sv) > 1 else 0.0,
        "server_p50_ms": percentile(sv, 50),
        "server_p95_ms": percentile(sv, 95),
        "server_p99_ms": percentile(sv, 99),
        "server_min_ms": round(float(sv.min()), 4),
        "server_max_ms": round(float(sv.max()), 4),
        "throughput_inf_per_s": round(float(1000.0 / sv.mean()), 4) if sv.mean() > 0 else "",
        "rtt_mean_ms": round(float(rt.mean()), 4),
        "rtt_std_ms": round(float(rt.std(ddof=1)), 4) if len(rt) > 1 else 0.0,
        "rtt_p50_ms": percentile(rt, 50),
        "rtt_p95_ms": percentile(rt, 95),
        "rtt_p99_ms": percentile(rt, 99),
        "ram_used_mb": stats.get("ram_used_mb", ""),
        "ram_total_mb": stats.get("ram_total_mb", ""),
        "ram_pct": stats.get("ram_pct", ""),
        "cpu_pct_during": stats.get("cpu_pct", ""),
        "action_charge_n": action_counts[0],
        "action_discharge_n": action_counts[1],
        "action_idle_n": action_counts[2],
    }
    out = Path(args.output)
    append_row(out, row)
    print(row)
    print(f"Saved/appended {out}")
    print_comparison(out)


if __name__ == "__main__":
    main()
