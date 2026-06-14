# Raspberry Pi Deployment Manifest

Purpose: deploy and benchmark the SQ-DRL ONNX edge inference API on Raspberry Pi using both FP32 and INT8 models.

## Required Files

Copy these files/directories from the Windows project root to the Raspberry Pi project directory.

| Item | Local path | Pi path | Purpose |
|---|---|---|---|
| FP32 ONNX model | `models/fp32/sq_drl_agent.onnx` | `models/fp32/sq_drl_agent.onnx` | FP32 inference benchmark |
| INT8 ONNX model | `models/int8/sq_drl_agent_quantized.onnx` | `models/int8/sq_drl_agent_quantized.onnx` | INT8 inference benchmark |
| Edge API server | `scripts/pi_brain_server.py` | `scripts/pi_brain_server.py` | Flask API serving safe actions |
| Benchmark client | `scripts/benchmark_pi_fp32_vs_int8.py` | `scripts/benchmark_pi_fp32_vs_int8.py` | Measures FP32 and INT8 API latency |
| Config | `configs/default.json` | `configs/default.json` | Battery, deployment, model paths |
| Deployment API code | `sq_drl/deployment/` | `sq_drl/deployment/` | ONNX wrapper and Flask API |
| Safety shield | `sq_drl/safety/` | `sq_drl/safety/` | SoC next-state feasibility shield |
| Config utilities | `sq_drl/utils/` | `sq_drl/utils/` | Config loading |
| Package init | `sq_drl/__init__.py` | `sq_drl/__init__.py` | Python package import |
| Pi dependencies | `deployment/requirements_pi.txt` | `deployment/requirements_pi.txt` | Minimal runtime dependencies |

## Windows To Raspberry Pi Copy Commands

Set these variables in PowerShell:

```powershell
$PI_USER = "pi"
$PI_HOST = "192.168.1.50"
$PI_DIR = "/home/pi/sq-drl-edge"
```

Create the target directories:

```powershell
ssh "$PI_USER@$PI_HOST" "mkdir -p $PI_DIR/models $PI_DIR/scripts $PI_DIR/configs $PI_DIR/deployment"
```

Copy deployment files:

```powershell
scp -r models/fp32 "$PI_USER@$PI_HOST:$PI_DIR/models/"
scp -r models/int8 "$PI_USER@$PI_HOST:$PI_DIR/models/"
scp -r configs "$PI_USER@$PI_HOST:$PI_DIR/"
scp -r sq_drl "$PI_USER@$PI_HOST:$PI_DIR/"
scp -r deployment "$PI_USER@$PI_HOST:$PI_DIR/"
scp scripts/pi_brain_server.py "$PI_USER@$PI_HOST:$PI_DIR/scripts/"
scp scripts/benchmark_pi_fp32_vs_int8.py "$PI_USER@$PI_HOST:$PI_DIR/scripts/"
```

## Raspberry Pi Setup

SSH into the Pi:

```bash
ssh pi@192.168.1.50
cd /home/pi/sq-drl-edge
```

Install system packages:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

Install runtime dependencies:

```bash
pip install -r deployment/requirements_pi.txt
```

If `onnxruntime` installation fails, verify that the Raspberry Pi is running a 64-bit OS:

```bash
uname -m
python -c "import platform; print(platform.machine())"
```

For Raspberry Pi OS 64-bit, `pip install onnxruntime` should normally install an ARM64 wheel. For 32-bit OS images, ONNX Runtime support is often problematic; use a 64-bit image for publication benchmarking.

Verify files:

```bash
ls -lh models/fp32/sq_drl_agent.onnx
ls -lh models/int8/sq_drl_agent_quantized.onnx
python -c "from sq_drl.deployment.onnx_inference import OnnxPolicy; print('imports ok')"
```

## Start FP32 Server

On the Raspberry Pi:

```bash
cd /home/pi/sq-drl-edge
source venv/bin/activate
python scripts/pi_brain_server.py --model-type fp32 --host 0.0.0.0 --port 5000
```

From Windows, verify:

```powershell
curl http://192.168.1.50:5000/health
curl http://192.168.1.50:5000/stats
```

Test inference:

```powershell
curl -X POST http://192.168.1.50:5000/predict -H "Content-Type: application/json" -d "{\"observation\":[0.5,0.4,0.5,0.3]}"
```

The response must include:

- `raw_action`
- `safe_action`
- `shield_fired`
- `projected_soc`
- `latency_ms`

## Benchmark FP32

Run from Windows project root:

```powershell
python scripts/benchmark_pi_fp32_vs_int8.py --edge-url http://192.168.1.50:5000 --model-type FP32 --calls 10000 --warmup 100
```

This appends an FP32 row to:

`results/tables/pi_fp32_vs_int8.csv`

## Start INT8 Server

Stop the FP32 server on the Pi with `Ctrl+C`, then start INT8:

```bash
cd /home/pi/sq-drl-edge
source venv/bin/activate
python scripts/pi_brain_server.py --model-type int8 --host 0.0.0.0 --port 5000
```

Verify:

```powershell
curl http://192.168.1.50:5000/health
curl http://192.168.1.50:5000/stats
```

## Benchmark INT8

Run from Windows project root:

```powershell
python scripts/benchmark_pi_fp32_vs_int8.py --edge-url http://192.168.1.50:5000 --model-type INT8 --calls 10000 --warmup 100
```

This appends an INT8 row to:

`results/tables/pi_fp32_vs_int8.csv`

After both rows are present, the benchmark script prints the FP32 vs INT8 latency comparison.

## Notes

- Do not claim Raspberry Pi INT8 speedup until both FP32 and INT8 rows are measured on the same Raspberry Pi.
- Keep the server response as the safety-validated action output. The API must never expose only the raw ONNX action as the deployable command.
