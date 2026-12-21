"""Verify a formal SFT run and save selection, validation, and training curves."""

import argparse
import ast
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chartqa.data.chart_records import file_hash
from score_chartqa_phase1 import write_report


EXPERIMENTS = {"E1": 4000, "E2": 8000, "E3": 8000}
STEPS = 1000
EVALUATION_STEPS = [250, 500, 750, 1000]
CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json",
                    "optimizer.pt", "scheduler.pt", "rng_state_0.pth", "rng_state_1.pth")


def training_curves(metrics, training, validation, experiment):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18,
                         "pdf.fonttype": 42, "savefig.dpi": 300})
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.4), layout="constrained")
    color = {"E1": "#0072B2", "E2": "#009E73", "E3": "#D55E00"}[experiment]
    for ax, rows, key, label in (
        (axes[0, 0], training, "loss", "Training loss"),
        (axes[0, 1], validation, "eval_loss", "Validation loss"),
        (axes[1, 0], training, "learning_rate", "Learning rate"),
        (axes[1, 1], training, "grad_norm", "Gradient norm"),
    ):
        ax.plot([item["step"] for item in rows], [item[key] for item in rows], color=color,
                marker="o" if key == "eval_loss" else None, linewidth=1.2 if len(rows) < 10 else 0.8)
        ax.set_ylabel(label)
        ax.set_xlim(0, STEPS + 20)
        ax.set_xticks([0, *EVALUATION_STEPS])
    for ax in axes[1]:
        ax.set_xlabel("Optimizer step")
    fig.suptitle(f"{experiment} · LoRA SFT", x=0.02, ha="left", fontweight="bold")
    for suffix in ("pdf", "png"):
        path = metrics / f"training-curves.{suffix}"
        if not path.exists():
            fig.savefig(path)
    plt.close(fig)


def timing(dest, epochs):
    attempt_times, step_times = [], {}
    for attempt in sorted((dest / "logs").glob("sft-*")):
        timing_path = attempt / "timing.tsv"
        if timing_path.exists():
            start, end, status = timing_path.read_text().strip().split("\t")
            attempt_times.append({"log_dir": str(attempt), "wall_seconds": float(end) - float(start), "exit": int(status)})
        log_path = attempt / "console.tsv"
        if not log_path.exists():
            continue
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stamp, _, payload = line.partition("\t")
            if payload.startswith("{'loss':") and "'global_step/max_steps'" in payload:
                record = ast.literal_eval(payload)
                step = int(record["global_step/max_steps"].split("/")[0])
                step_times[step] = int(stamp)
    if not attempt_times or attempt_times[-1]["exit"] != 0:
        raise ValueError("Missing successful training exit")

    epoch_seconds = []
    if len(attempt_times) == 1:
        first = step_times[1]
        for epoch in range(1, epochs + 1):
            end = step_times[epoch * STEPS // epochs]
            epoch_seconds.append(end - first)
            first = end
    return {"attempts": attempt_times, "optimizer_epoch_seconds_from_step_log": epoch_seconds}


def verify(dest, experiment):
    finals = list(dest.glob(f"checkpoints*/checkpoint-{STEPS}/trainer_state.json"))
    if len(finals) != 1:
        raise ValueError(f"Expected exactly one completed checkpoint at step {STEPS}")
    final = finals[0].parent
    state = json.loads(finals[0].read_bytes())
    rows = EXPERIMENTS[experiment]
    epochs = (STEPS * 8) // rows
    if state["global_step"] != STEPS or not math.isclose(state["epoch"], epochs):
        raise ValueError("Budget or data coverage does not match the formal protocol")
    history = state["log_history"]
    training = [row for row in history if "loss" in row]
    validation = [row for row in history if "eval_loss" in row]
    if [row["step"] for row in training] != list(range(1, STEPS + 1)):
        raise ValueError("Missing SFT step logs")
    if [row["step"] for row in validation] != EVALUATION_STEPS:
        raise ValueError("Missing scheduled validation results")
    if any(not math.isfinite(row[key]) for row in training for key in ("loss", "learning_rate", "grad_norm")):
        raise ValueError("Non-finite training metric")
    if any(not math.isfinite(row["eval_loss"]) for row in validation):
        raise ValueError("Non-finite validation loss")

    best = Path(state["best_model_checkpoint"]).resolve()
    best_eval = min(validation, key=lambda row: row["eval_loss"])
    if best.name != f"checkpoint-{best_eval['step']}" or not best.is_relative_to(dest.resolve()):
        raise ValueError("Best checkpoint does not match the minimum frozen validation loss")
    for step in EVALUATION_STEPS:
        candidates = [path for path in dest.glob(f"checkpoints*/checkpoint-{step}")
                      if all((path / file).is_file() and (path / file).stat().st_size for file in CHECKPOINT_FILES)]
        if not candidates:
            raise ValueError(f"Incomplete recoverable checkpoint at step {step}")

    config_file = final / "args.json"
    if not config_file.is_file():
        config_file = final.parent / "args.json"
    config = json.loads(config_file.read_bytes())
    provenance = json.loads((final / "chartqa_training_source.json").read_bytes())
    if provenance["experiment"] != experiment:
        raise ValueError("Checkpoint provenance names a different experiment")
    result = {
        "status": "completed", "experiment": experiment, "train_rows": rows, "optimizer_steps": STEPS,
        "effective_batch_size": 8, "sample_exposures": STEPS * 8, "epochs": epochs,
        "num_input_tokens_seen": state.get("num_input_tokens_seen"),
        "best_step": best_eval["step"], "best_validation_loss": best_eval["eval_loss"],
        "best_checkpoint": str(best), "final_checkpoint": str(final),
        "best_adapter_sha256": file_hash(best / "adapter_model.safetensors"),
        "final_adapter_sha256": file_hash(final / "adapter_model.safetensors"),
        "config_path": str(config_file), "config_sha256": file_hash(config_file),
        "data_provenance": provenance, "timing": timing(dest, epochs),
    }
    metrics = dest / "metrics"
    training_curves(metrics, training, validation, experiment)
    write_report(metrics / "validation.json", {"rows": 600, "selection": "min_eval_loss", "steps": validation})
    write_report(metrics / "training-history.json", history)
    write_report(metrics / "training-config.json", config)
    write_report(metrics / "training-summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("experiment_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.experiment_directory.resolve(), args.experiment), indent=2))
