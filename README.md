# SQ-DRL: Safe and Quantized DRL for Edge Microgrid Energy Management

This repository contains a research pipeline for safe, quantized reinforcement
learning in residential microgrid energy management.

## Setup

```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## Data

```bash
python scripts/prepare_dataset.py --config configs/default.json
```

For the real five-year NREL NSRDB pipeline, set credentials and run:

```bash
set NREL_API_KEY=<your_nrel_api_key>
set NREL_EMAIL=<your_email>
python scripts/download_nrel_5year_dataset.py
```

This downloads 2019-2023 NSRDB data for Colombo, generates PV output, validates
the data, builds year-disjoint train/validation/test splits, and writes reports
and figures.

To use real household demand:

```bash
python scripts/prepare_dataset.py --real-load-csv data/household_load.csv
```

## Training

```bash
python scripts/train_agent.py --config configs/default.json --timesteps 250000 --output models/checkpoints/ppo_sqdrl
```

## Baseline Evaluation

```bash
python scripts/evaluate_baselines.py --config configs/default.json --include-models
```

This evaluates Rule-Based, MPC, and available PPO/Soft-PPO/DQN models on the
same one-week sequential test windows.

## Raspberry Pi Edge API

On the Pi:

```bash
python scripts/pi_brain_server.py
```

`POST /predict` returns:

```json
{
  "raw_action": 0,
  "safe_action": 2,
  "shield_fired": true,
  "projected_soc": 0.94,
  "latency_ms": 0.42
}
```

The deployable command is `safe_action`; raw ONNX output is never returned as
the final control action.

## Edge Closed-Loop Validation

Local ONNX only:

```bash
python -m sq_drl.evaluation.edge_closed_loop --config configs/default.json --skip-edge-api
```

With Raspberry Pi API:

```bash
python -m sq_drl.evaluation.edge_closed_loop --config configs/default.json
```

Outputs are written to `results/edge_closed_loop.csv` plus publication plots.

## Paper Tables

```bash
python -m sq_drl.statistics.significance --config configs/default.json --input results/statistics/eval_all_agents_raw.csv
python -m sq_drl.evaluation.quantization_safety --config configs/default.json
```

One-command reproduction:

```bash
python scripts/reproduce_main_results.py --config configs/default.json --include-models --skip-edge-api
```

Remove `--skip-edge-api` when the Raspberry Pi server is reachable.

## Tests

```bash
python -m pytest tests -q
```

## Current Limitations

Results are not regenerated automatically in this commit. Any paper result table
must be regenerated on the target machine with installed dependencies and, for
edge claims, a reachable Raspberry Pi. Synthetic load is still a limitation
unless a real household demand CSV is supplied.
