# Repository Structure

## Folders

- `sq_drl/`: importable research package.
- `sq_drl/env/`: Gymnasium microgrid environment.
- `sq_drl/safety/`: SoC feasibility shield and safety configuration.
- `sq_drl/baselines/`: rule-based and MPC baselines.
- `sq_drl/deployment/`: ONNX wrapper and shielded Flask edge API.
- `sq_drl/evaluation/`: closed-loop evaluation and quantization-safety analysis.
- `sq_drl/statistics/`: publication statistical tests and tables.
- `sq_drl/utils/`: config, currency, and seeding helpers.
- `configs/`: reproducible experiment and deployment configuration.
- `data/raw/`: raw source datasets.
- `data/processed/`: processed model-ready datasets.
- `data/splits/`: reserved for explicit split index files.
- `models/fp32/`: FP32 ONNX exports.
- `models/int8/`: INT8 ONNX exports.
- `models/checkpoints/`: SB3 checkpoints and training logs.
- `results/figures/`: paper and evaluation figures.
- `results/tables/`: publication-ready tables.
- `results/statistics/`: raw statistical/evaluation CSV and JSON outputs.
- `results/edge_validation/`: Raspberry Pi and local ONNX closed-loop results.
- `tests/`: unit and integration tests.
- `scripts/`: executable workflows run from project root.
- `docs/`: audit, methodology, papers, reports, reviews, and structure docs.
- `notebooks/`: reserved for exploratory notebooks.
- `archive/`: preserved legacy, experimental, log, backup, and temporary files.

## Key Scripts

- `scripts/prepare_dataset.py`: build processed data from the raw NASA POWER CSV.
- `scripts/create_multiyear_dataset.py`: create explicitly labeled augmented 3/5-year training data.
- `scripts/train_agent.py`: train SQ-DRL PPO on configured split.
- `scripts/evaluate_baselines.py`: evaluate Rule-Based, MPC, and available model checkpoints.
- `scripts/pi_brain_server.py`: start shielded Raspberry Pi inference API.
- `scripts/benchmark_pi_latency.py`: benchmark edge API latency and resources.
- `scripts/reproduce_main_results.py`: run the main reproducibility pipeline.

## Training Workflow

```bash
python scripts/prepare_dataset.py --config configs/default.json
python scripts/train_agent.py --config configs/default.json --timesteps 250000 --output models/checkpoints/ppo_sqdrl
```

For augmented multi-year training:

```bash
python scripts/create_multiyear_dataset.py --years 5
python scripts/train_agent.py --config configs/5y_augmented.json --timesteps 250000 --output models/checkpoints/ppo_sqdrl_5y
```

## Evaluation Workflow

```bash
python scripts/evaluate_baselines.py --config configs/default.json --include-models
python -m sq_drl.statistics.significance --config configs/default.json --input results/statistics/eval_all_agents_raw.csv
python -m sq_drl.evaluation.quantization_safety --config configs/default.json
```

## Deployment Workflow

```bash
python scripts/pi_brain_server.py
python -m sq_drl.evaluation.edge_closed_loop --config configs/default.json
```

For local ONNX validation without Raspberry Pi:

```bash
python -m sq_drl.evaluation.edge_closed_loop --config configs/default.json --skip-edge-api
```

