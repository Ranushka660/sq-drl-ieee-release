from pathlib import Path
import shutil


MOVED = []
ARCHIVED = []
DELETED = []


def ensure(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def move_file(src: str, dst: str, bucket: list[str] = MOVED) -> None:
    s = Path(src)
    if not s.exists():
        return
    d = Path(dst)
    ensure(d.parent)
    if d.exists():
        d = d.with_name(f"{d.stem}__moved{d.suffix}")
    shutil.move(str(s), str(d))
    bucket.append(f"{s.as_posix()} -> {d.as_posix()}")


def move_matching(src_dir: str, predicate, dst_dir: str, bucket: list[str] = MOVED) -> None:
    root = Path(src_dir)
    if not root.exists():
        return
    for path in list(root.iterdir()):
        if path.is_file() and predicate(path):
            move_file(str(path), str(Path(dst_dir) / path.name), bucket)


move_matching("results", lambda p: p.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg"}, "results/figures")
move_matching("results", lambda p: p.name.startswith("table_"), "results/tables")
move_matching("results", lambda p: p.name.startswith("edge_closed_loop") or p.name.startswith("pi_latency_benchmark"), "results/edge_validation")
move_matching(
    "results",
    lambda p: (
        "stat" in p.name
        or "quantization" in p.name
        or p.name.startswith("eval_all_agents")
        or p.name.startswith("fp32_vs_int8")
        or p.name.startswith("efficiency_sensitivity")
        or p.name.startswith("metrics_summary")
    ),
    "results/statistics",
)

for name in [
    "2026-05-10-235018-this-session-is-being-continued-from-a-previous-c.txt",
    "2026-05-13-223248-this-session-is-being-continued-from-a-previous-c.txt",
    "2026-05-19-003858-this-session-is-being-continued-from-a-previous-c.txt",
    "2026-05-20-114706-this-session-is-being-continued-from-a-previous-c.txt",
    "2026-05-25-000036-this-session-is-being-continued-from-a-previous-c.txt",
    "2026-05-25-235653-this-session-is-being-continued-from-a-previous-c.txt",
    "2026-05-26-231800-this-session-is-being-continued-from-a-previous-c.txt",
    "2026-05-28-004420-this-session-is-being-continued-from-a-previous-c.txt",
]:
    move_file(name, f"archive/logs/{name}", ARCHIVED)

for name in [
    "all_results_comparison.py",
    "demo_video.py",
    "evaluate_all_agents.py",
    "evaluate_efficiency_sensitivity.py",
    "evaluate_fp32_vs_int8.py",
    "evaluate_unsafe_baseline.py",
    "export_model.py",
    "hil_simulation_ui_edge.py",
    "quantize_model.py",
    "stat_test.py",
    "termina-test.py",
    "test_env.py",
    "train_dqn_comparison.py",
    "train_dqn_seeds.py",
    "train_ppo_seeds.py",
    "train_soft_ppo_seeds.py",
    "verify_stat_test.py",
    "visualize_real_data.py",
    "visualize_real_data_ploting_illusion.py",
]:
    move_file(name, f"archive/legacy_scripts/{name}", ARCHIVED)

for name in [
    "build_ieee_paper.py",
    "check_template.py",
    "fix_formatting.py",
    "fix_format_issues.py",
    "fix_reviewer_gaps.py",
    "fix_technical.py",
    "generate_lesp.py",
    "update_paper.py",
]:
    move_file(name, f"archive/experimental_scripts/{name}", ARCHIVED)

for name in ["SoC_initial"]:
    move_file(name, f"archive/temp/{name}", ARCHIVED)

move_file("sq-drl.zip", "archive/backups/sq-drl.zip", ARCHIVED)

for src, dst in [
    ("train_agent.py", "scripts/train_agent.py"),
    ("prepare_dataset.py", "scripts/prepare_dataset.py"),
    ("pi_brain_server.py", "scripts/pi_brain_server.py"),
    ("benchmark_pi_latency.py", "scripts/benchmark_pi_latency.py"),
    ("run_baselines.py", "scripts/run_baselines.py"),
]:
    move_file(src, dst, MOVED)

for cache in Path(".").rglob("__pycache__"):
    if "venv" not in cache.parts:
        shutil.rmtree(cache)
        DELETED.append(cache.as_posix())

summary = ["# Cleanup Move Log", "", "## Files Moved"]
summary += [f"- {item}" for item in MOVED] or ["- None"]
summary += ["", "## Files Archived"]
summary += [f"- {item}" for item in ARCHIVED] or ["- None"]
summary += ["", "## Files Deleted"]
summary += [f"- {item}" for item in DELETED] or ["- None"]
Path("docs/cleanup_move_log.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
