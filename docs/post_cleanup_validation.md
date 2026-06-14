# Post-Cleanup Validation

Validation was run from the project root after repository reorganization.

## Test Suite

Command:

```bash
python -m pytest tests -q
```

Result: blocked by missing local dependency.

```text
No module named pytest
```

`pytest` is listed in `requirements.txt`; install dependencies and rerun:

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

## Import Verification

Command:

```bash
python -c "import sq_drl; from sq_drl.env.microgrid_env import MicrogridEnv; from sq_drl.safety.shield import apply_soc_shield; from sq_drl.baselines.mpc import MPCBaseline; print('imports_ok')"
```

Result: passed.

## Training Script Startup

Command:

```bash
python scripts/train_agent.py --help
```

Result: passed. CLI help displayed successfully.

## Evaluation Script And MPC Baseline

Command:

```bash
python scripts/evaluate_baselines.py --config configs/default.json
```

Result: passed. Rule-Based, MPC, DQN, SQ-DRL PPO, and Soft-PPO were evaluated from organized paths. MPC baseline ran successfully.

## Statistical Table

Command:

```bash
python -m sq_drl.statistics.significance --config configs/default.json --input results/statistics/eval_all_agents_raw.csv
```

Result: passed. Output written to `results/tables/table_statistical_significance.csv`.

## Edge API Startup

Command:

```bash
python -c "from sq_drl.deployment.api import create_app; from sq_drl.deployment.onnx_inference import ConstantPolicy; from sq_drl.utils.config import load_config; app=create_app(load_config(), ConstantPolicy(2)); print(app.test_client().get('/health').get_json())"
```

Result: passed.

## Edge Closed-Loop Validation

Command:

```bash
python -m sq_drl.evaluation.edge_closed_loop --config configs/default.json --skip-edge-api
```

Result: passed for local FP32/INT8 ONNX validation. Raspberry Pi API validation remains pending until a Pi endpoint is configured in `configs/default.json`.

## Quantized Model Loading

Command:

```bash
python -c "from sq_drl.deployment.onnx_inference import OnnxPolicy; p=OnnxPolicy('models/int8/sq_drl_agent_quantized.onnx'); print(p.predict_action([0,0,0.5,0.5])[0])"
```

Result: passed.

## Quantization Safety

Command:

```bash
python -m sq_drl.evaluation.quantization_safety --config configs/default.json
```

Result: passed. Summary table written to `results/tables/table_quantization_safety.csv`.

## Path Hygiene

Active `sq_drl/`, `scripts/`, `configs/`, `README.md`, and active docs were scanned for hardcoded Windows paths and old dataset paths. No active hardcoded Windows project paths remain.

