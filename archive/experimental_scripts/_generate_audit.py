from pathlib import Path
import re
import subprocess


def classify(path: str):
    p = path.replace("\\", "/")
    if p.startswith("sq_drl/"):
        return "Active source files", "Package source code", "KEEP"
    if p.startswith("configs/"):
        return "Active source files", "Experiment/runtime configuration", "KEEP"
    if p.startswith("tests/"):
        return "Active source files", "Automated tests", "KEEP"
    if p.startswith("scripts/"):
        return "Active source files", "Project scripts", "KEEP"
    if re.search(r"^(train_agent|prepare_dataset|pi_brain_server|benchmark_pi_latency|run_baselines)\.py$", p):
        return "Active source files", "Active wrapper/script should live in scripts/", "MOVE"
    if p in {"requirements.txt", "README.md", ".gitignore"}:
        return "Active source files", "Root project metadata", "KEEP"
    if p.startswith("dataset/"):
        return "Generated artifacts", "Raw data; move to data/raw/", "MOVE"
    if p.startswith("processed-dataset/"):
        return "Generated artifacts", "Processed data; move to data/processed/", "MOVE"
    if p.startswith("models/"):
        return "Generated artifacts", "Training checkpoints/logs; move under models/checkpoints/", "MOVE"
    if p.endswith(".onnx"):
        return "Generated artifacts", "ONNX model; move under models/fp32 or models/int8", "MOVE"
    if re.search(r"_(baseline|real_data)\.zip$|microgrid_.*\.zip$", p):
        return "Generated artifacts", "Legacy trained model checkpoint; move under models/checkpoints/", "MOVE"
    if p.startswith("results/"):
        return "Generated artifacts", "Generated results; organize into results subfolders", "MOVE"
    if re.search(r"IEEE|Access-Template|Hardware-in-the-Loop|Figure_1|72-hours|VIDEO_SCRIPT|paper_.*dump|format\.txt", p):
        return "Paper documents", "Paper/report material; move under docs/", "MOVE"
    if re.search(r"^2026-.*\.txt$", p):
        return "Logs", "Conversation/session log", "ARCHIVE"
    if re.search(r"__pycache__|\.pytest_cache|\.ipynb_checkpoints", p):
        return "Cached files", "Disposable cache", "DELETE"
    if re.search(r"fix_|update_paper|build_ieee|check_template|generate_lesp", p):
        return "Experimental files", "One-off paper/editing utility", "ARCHIVE"
    if re.search(r"evaluate_|train_.*seeds|train_dqn_comparison|stat_test|verify_stat_test|quantize_model|export_model|visualize_|demo_video|hil_|termina-test|test_env|all_results", p):
        return "Legacy files", "Superseded by package modules or current scripts", "ARCHIVE"
    if p == "SoC_initial":
        return "Temporary files", "Empty temporary marker", "ARCHIVE"
    if p.endswith(".zip"):
        return "Backup files", "Repository/archive zip", "ARCHIVE"
    return "Unused source files", "Unclassified; preserve until manually reviewed", "ARCHIVE"


files = subprocess.check_output(
    ["rg", "--files", "-g", "!venv/**", "-g", "!.git/**"], text=True
).splitlines()
lines = [
    "# Repository Audit",
    "",
    "Generated before cleanup. Recommendation meanings: KEEP = retain in place, MOVE = move to clean structure, ARCHIVE = preserve under archive/, DELETE = remove only if disposable cache/temp.",
    "",
    "| Category | Current location | Purpose | Recommendation |",
    "|---|---|---|---|",
]
for file in sorted(files):
    category, purpose, recommendation = classify(file)
    normalized = file.replace("\\", "/")
    lines.append(f"| {category} | `{normalized}` | {purpose} | {recommendation} |")

Path("docs").mkdir(exist_ok=True)
Path("docs/repository_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
