"""Frozen-teacher capability evaluation for the ChartQA V4 GKD conditions.

The five conditions are evaluated on the same gold-free shared dev prefix.
Teacher-only context (when specified by a condition) is inserted after the
original question and before the original format instruction, matching the
GKD worker's teacher prompt builder.  Gold labels are read only after
predictions have been written, and scoring uses grade_row.

Launch creates a unique output directory and a detached process group on one
of the explicitly allowed GPUs (1, 4, or 7) after checking live free VRAM and
utilization.  The worker logs generation, timings, VRAM, denominator sizes,
component accuracies, and paired counterfactual metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from chartqa.data.chart_records import PROMPT
from chartqa.infrastructure.artifacts import read_json, require, sha, write_json, write_jsonl
from chartqa.infrastructure.runtime import ROOT, environment
from chartqa.rewards.reward_v2 import components, grade_row


SHARED_DEV = ROOT / "experiments/v4/shared/dev.jsonl"
FALLBACK_DEV = ROOT / "data/chartqa-cf-v2/dev_inputs.jsonl"
DATA_ROOT = ROOT / "data/chartqa-cf-v2/data"
MASTER = DATA_ROOT / "dev_master.jsonl"
OUTPUT_ROOT = ROOT / "experiments/v4/teacher_eval"
H3_ADAPTER = ROOT / "experiments/v3/sft_h3-a515c516aff0/checkpoints/checkpoint-750"
ALLOWED_GPUS = (1, 4, 7)
FORBIDDEN_GPUS = (2, 5)
DEFAULT_LIMIT = 128
SEED = 42
MAX_TOKENS = 192
MAX_LENGTH = 2560
TEMPLATE = "chartqa_qwen2_5_vl"
VALIDATION_VISION = {"max_pixels": 401408, "visual_tokens": 512}
COMPONENT_KEYS = ("answer", "evidence", "calculation", "format")

CONDITIONS: dict[str, dict[str, Any]] = {
    "7b_plain": {
        "base": "/data/models/Qwen/Qwen2.5-VL-7B-Instruct",
        "adapter": None,
        "context_fields": (),
        "batch_size": 8,
        "min_free_mib": 28000,
        "label": "7B ordinary (image + question + original format only)",
    },
    "7b_full_table": {
        "base": "/data/models/Qwen/Qwen2.5-VL-7B-Instruct",
        "adapter": None,
        "context_fields": ("table",),
        "batch_size": 8,
        "min_free_mib": 28000,
        "label": "7B + complete active table",
    },
    "h3_full_table": {
        "base": "/data/models/Qwen/Qwen2.5-VL-3B-Instruct",
        "adapter": H3_ADAPTER,
        "context_fields": ("table",),
        "batch_size": 8,
        "min_free_mib": 18000,
        "label": "3B H3 step 750 + complete active table",
    },
    "h3_evidence": {
        "base": "/data/models/Qwen/Qwen2.5-VL-3B-Instruct",
        "adapter": H3_ADAPTER,
        "context_fields": ("evidence",),
        "batch_size": 8,
        "min_free_mib": 18000,
        "label": "3B H3 step 750 + grounded evidence",
    },
    "h3_evidence_expression": {
        "base": "/data/models/Qwen/Qwen2.5-VL-3B-Instruct",
        "adapter": H3_ADAPTER,
        "context_fields": ("evidence", "expression"),
        "batch_size": 8,
        "min_free_mib": 18000,
        "label": "3B H3 step 750 + grounded evidence + correct unevaluated expression",
    },
}
CONDITION_ORDER = tuple(CONDITIONS)


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_jsonl_with_hash(path: Path) -> tuple[list[dict[str, Any]], str]:
    path = Path(path)
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
        require(isinstance(row, dict), f"{path}:{line_number}: row is not an object")
        rows.append(row)
    return rows, _sha256_bytes(raw)


def select_dev_file(condition: str) -> tuple[Path, str]:
    """Use the shared V4 dev prefix; only 7b_plain may use the legacy fallback."""
    if SHARED_DEV.is_file():
        return SHARED_DEV.resolve(), "shared_v4_dev"
    if condition == "7b_plain" and FALLBACK_DEV.is_file():
        return FALLBACK_DEV.resolve(), "fallback_dev_inputs"
    raise FileNotFoundError(
        f"Shared dev file is unavailable: {SHARED_DEV}; only 7b_plain may fall back to {FALLBACK_DEV}"
    )


def context_for(condition: str, row: dict[str, Any]) -> str:
    """Return the teacher suffix inserted before the preserved original format prompt.

    This mirrors chartqa.training.gkd.worker.build_teacher_content.  An empty
    expression is never fabricated or replaced: it simply contributes no block.
    """
    fields = CONDITIONS[condition]["context_fields"]
    if not fields:
        return ""
    blocks: list[str] = []
    if "table" in fields:
        table = str(row["table"]).strip()
        require(bool(table), "Teacher table is empty")
        blocks.append("Full table:\n" + table)
    if "evidence" in fields:
        evidence = str(row["evidence"]).strip()
        require(bool(evidence), "Teacher evidence is empty")
        blocks.append("Relevant evidence:\n" + evidence)
    if "expression" in fields:
        expression = str(row["expression"]).strip()
        if expression:
            blocks.append("Correct unevaluated expression:\n" + expression)
    require(bool(blocks), "Teacher condition has no context")
    return "\n\n" + "\n\n".join(blocks) + "\n\n" + PROMPT


def _image_path(image: str) -> tuple[Path | None, str | None]:
    data_root = DATA_ROOT.resolve()
    candidate = Path(image)
    if not candidate.is_absolute():
        candidate = data_root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        return None, "image_missing"
    if not resolved.is_relative_to(data_root):
        return None, "image_outside_data_root"
    if not resolved.is_file():
        return None, "image_not_a_file"
    return resolved, None


def prepare_inputs(rows: list[dict[str, Any]], condition: str, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate the gold-free dev rows and select the condition's available denominator."""
    require(condition in CONDITIONS, f"Unknown condition: {condition}")
    require(limit > 0, "limit must be positive")
    all_ids = [row.get("sample_id") for row in rows]
    require(all(isinstance(sample_id, str) and bool(sample_id) for sample_id in all_ids), "Invalid sample_id in dev rows")
    require(len(set(all_ids)) == len(all_ids), "Duplicate sample_id in dev rows")
    selected = rows[:limit]
    declared_fields = CONDITIONS[condition]["context_fields"]
    required_fields = tuple(field for field in declared_fields if field != "expression")
    field_counts = Counter()
    excluded: list[dict[str, str]] = []
    prepared: list[dict[str, Any]] = []
    for row in selected:
        sample_id = row["sample_id"]
        for field in ("table", "evidence", "expression"):
            if isinstance(row.get(field), str) and bool(row[field].strip()):
                field_counts[field] += 1
        missing = [field for field in required_fields
                   if not isinstance(row.get(field), str) or not bool(row[field].strip())]
        if missing:
            excluded.append({"sample_id": sample_id, "reason": "required_context_missing:" + ",".join(missing)})
            continue
        messages = row.get("messages")
        images = row.get("images")
        if not (isinstance(messages, list) and len(messages) == 1
                and isinstance(messages[0], dict) and set(messages[0]) == {"role", "content"}
                and messages[0].get("role") == "user" and isinstance(messages[0].get("content"), str)):
            excluded.append({"sample_id": sample_id, "reason": "invalid_messages_shape"})
            continue
        if not (isinstance(images, list) and len(images) == 1 and isinstance(images[0], str) and images[0]):
            excluded.append({"sample_id": sample_id, "reason": "invalid_images_shape"})
            continue
        image_path, image_error = _image_path(images[0])
        if image_error is not None:
            excluded.append({"sample_id": sample_id, "reason": image_error})
            continue
        content = messages[0]["content"]
        if declared_fields:
            require(content.endswith(PROMPT), "Original user prompt does not end with the original format constraint")
            content = content[:-len(PROMPT)].rstrip() + context_for(condition, row)
        prepared.append({
            "sample_id": sample_id,
            "messages": [{"role": "user", "content": content}],
            "images": [str(image_path)],
            "expression_available": bool(isinstance(row.get("expression"), str) and row["expression"].strip()),
            "context_chars": len(content) - len(messages[0]["content"]),
        })
    selected_count = len(selected)
    excluded_counts = Counter(item["reason"] for item in excluded)
    denominator = {
        "declared_context_fields": list(declared_fields),
        "required_context_fields": list(required_fields),
        "available_rows": len(rows),
        "selected_rows": selected_count,
        "field_nonempty_rows_in_selected": {field: field_counts[field] for field in ("table", "evidence", "expression")},
        "expression_context_applied_rows": sum(int(row["expression_available"]) for row in prepared)
        if "expression" in declared_fields else 0,
        "eligible_rows": len(prepared),
        "excluded_rows": len(excluded),
        "excluded_reasons": dict(sorted(excluded_counts.items())),
        "excluded_sample_ids": excluded,
        "eligible_coverage_of_selected": len(prepared) / selected_count if selected_count else None,
    }
    return prepared, denominator


def gpu_snapshot() -> list[dict[str, Any]]:
    fields = "index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu"
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True
    )
    result = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        require(len(parts) == 7, f"Unexpected nvidia-smi row: {line}")
        result.append({
            "index": int(parts[0]), "uuid": parts[1], "name": parts[2],
            "memory_total_mib": int(float(parts[3])), "memory_used_mib": int(float(parts[4])),
            "memory_free_mib": int(float(parts[5])), "utilization_gpu_pct": int(float(parts[6])),
        })
    return result


def choose_gpu(snapshot: list[dict[str, Any]], minimum_free_mib: int, requested: int | None = None) -> dict[str, Any]:
    by_index = {gpu["index"]: gpu for gpu in snapshot}
    if requested is not None:
        require(requested in ALLOWED_GPUS and requested not in FORBIDDEN_GPUS,
                f"GPU {requested} is outside the allowed set {ALLOWED_GPUS}")
        chosen = by_index.get(requested)
        require(chosen is not None, f"GPU {requested} is not visible")
        require(chosen["memory_free_mib"] >= minimum_free_mib,
                f"GPU {requested} has {chosen['memory_free_mib']} MiB free, need {minimum_free_mib}")
        return chosen
    candidates = [gpu for gpu in snapshot if gpu["index"] in ALLOWED_GPUS
                  and gpu["index"] not in FORBIDDEN_GPUS and gpu["memory_free_mib"] >= minimum_free_mib]
    require(bool(candidates),
            f"No allowed GPU ({ALLOWED_GPUS}) has {minimum_free_mib} MiB free; snapshot={snapshot}")
    return min(candidates, key=lambda gpu: (gpu["utilization_gpu_pct"] // 20, -gpu["memory_free_mib"], gpu["index"]))


def _checkpoint_metadata(condition: str) -> dict[str, Any]:
    spec = CONDITIONS[condition]
    base = Path(spec["base"])
    adapter = Path(spec["adapter"]) if spec["adapter"] is not None else None
    require(base.is_dir(), f"Base model directory missing: {base}")
    adapter_sha = None
    if adapter is not None:
        weights = adapter / "adapter_model.safetensors"
        require(weights.is_file(), f"H3 adapter weights missing: {weights}")
        adapter_sha = sha(weights)
    return {"base": str(base), "adapter": str(adapter) if adapter else None, "adapter_sha256": adapter_sha}


def launch(condition: str, limit: int, requested_gpu: int | None, min_free_mib: int | None) -> dict[str, Any]:
    require(condition in CONDITIONS, f"Unknown condition: {condition}")
    spec = CONDITIONS[condition]
    minimum = spec["min_free_mib"] if min_free_mib is None else min_free_mib
    for path in (ROOT, DATA_ROOT, OUTPUT_ROOT.parent):
        require(path.is_dir(), f"Required directory missing: {path}")
    free_disk = shutil.disk_usage(ROOT).free
    require(free_disk > 256 * 2**20, "Insufficient free storage for teacher evaluation artifacts")
    dev_file, dev_source = select_dev_file(condition)
    rows, input_sha = _read_jsonl_with_hash(dev_file)
    prepared, denominator = prepare_inputs(rows, condition, limit)
    require(bool(prepared), "No eligible samples for this condition")
    checkpoints = _checkpoint_metadata(condition)
    snapshot = gpu_snapshot()
    chosen = choose_gpu(snapshot, minimum, requested_gpu)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = f"{condition}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    run_dir = OUTPUT_ROOT / run_name
    run_dir.mkdir(parents=False, exist_ok=False)
    source_path = Path(__file__).resolve()
    source_snapshot = run_dir / "teacher_eval.source.py"
    shutil.copyfile(source_path, source_snapshot)
    started = _now()
    command = [sys.executable, "-u", "-m", "chartqa.training.gkd.teacher_eval", "worker", "--run-dir", str(run_dir)]
    manifest = {
        "schema": "chartqa-v4-teacher-eval-1",
        "source_sha256": sha(source_path),
        "source_snapshot": source_snapshot.name,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "condition": condition,
        "condition_label": spec["label"],
        "context_fields": list(spec["context_fields"]),
        "run_dir": str(run_dir),
        "started": started,
        "python": sys.version,
        "command": command,
        "dev": {"path": str(dev_file), "source": dev_source, "sha256": input_sha, "limit": limit,
                "available_rows": len(rows)},
        "input_denominator_before_generation": denominator,
        "checkpoints": checkpoints,
        "decoding": {"n": 1, "temperature": 0.0, "top_p": 1.0, "max_tokens": MAX_TOKENS,
                     "max_length": MAX_LENGTH, "seed": SEED, "template": TEMPLATE,
                     "batch_size": spec["batch_size"], "greedy": True},
        "vision": dict(VALIDATION_VISION),
        "scoring": {"grader": "chartqa.rewards.reward_v2.grade_row",
                    "components": "chartqa.rewards.reward_v2.components",
                    "master": str(MASTER)},
        "gpu_policy": {"allowed": list(ALLOWED_GPUS), "forbidden": list(FORBIDDEN_GPUS),
                       "minimum_free_mib": minimum, "requested": requested_gpu,
                       "chosen": chosen, "snapshot_before_launch": snapshot},
        "disk_free_mib_before_launch": free_disk // 2**20,
    }
    write_json(run_dir / "manifest.json", manifest)
    env = environment(dict(VALIDATION_VISION))
    env.update({
        "CUDA_VISIBLE_DEVICES": chosen["uuid"],
        "SWIFT_MEDIA_ALLOWED_DIRS": str(DATA_ROOT.resolve()),
        "OMP_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    log_path = run_dir / "run.log"
    with log_path.open("x", encoding="utf8") as log_handle:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log_handle,
                                   stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    launch_meta = {
        "run_dir": str(run_dir), "condition": condition, "pid": process.pid, "pgid": process.pid,
        "gpu": chosen, "command": command, "cwd": str(ROOT), "started": started,
        "CUDA_VISIBLE_DEVICES": chosen["uuid"], "log": str(log_path),
    }
    write_json(run_dir / "launch.json", launch_meta)
    time.sleep(0.75)
    status = process.poll()
    if status is not None:
        tail = log_path.read_text(encoding="utf8", errors="replace").splitlines()[-20:]
        print(json.dumps({"launch_failed": True, "exit_code": status, "run_dir": str(run_dir),
                          "log_tail": tail}, ensure_ascii=False))
        raise SystemExit(status or 1)
    return launch_meta


def _load_engine(condition: str, batch_size: int) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from swift import TransformersEngine, get_model_processor
    from swift.template import get_template
    from chartqa.models import templates as _templates  # noqa: F401  (registers Qwen2.5-VL handling)

    spec = CONDITIONS[condition]
    started = time.perf_counter()
    model, processor = get_model_processor(
        spec["base"], torch_dtype=torch.bfloat16, attn_impl="sdpa", device_map={"": 0}
    )
    if spec["adapter"] is not None:
        model = PeftModel.from_pretrained(model, spec["adapter"], is_trainable=False)
    model.eval()
    template = get_template(processor, template_type=TEMPLATE, max_length=MAX_LENGTH)
    engine = TransformersEngine(model, template=template, max_batch_size=batch_size)
    torch.cuda.synchronize()
    return engine, {"model_load_seconds": time.perf_counter() - started, "model": model}


def _gpu_runtime(torch: Any) -> dict[str, Any]:
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    mib = 1024**2
    return {
        "visible_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": 0,
        "device_name": props.name,
        "total_memory_mib": round(props.total_memory / mib, 2),
        "allocated_mib_after_load": round(torch.cuda.memory_allocated() / mib, 2),
        "reserved_mib_after_load": round(torch.cuda.memory_reserved() / mib, 2),
    }


def _component_rates(scored: list[dict[str, Any]]) -> dict[str, float | None]:
    n = len(scored)
    if not n:
        return {f"{key}_accuracy": None for key in COMPONENT_KEYS}
    return {f"{key}_accuracy": sum(row["components"][key] for row in scored) / n for key in COMPONENT_KEYS}


def _applicable_rates(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Canonical grade_row rates; calculation excludes non-arithmetic None rows."""
    n = len(scored)
    if not n:
        return {"answer_accuracy": None, "evidence_accuracy": None, "calculation_accuracy": None,
                "calculation_denominator": 0, "format_accuracy": None}
    calculations = [row["checks"]["calculation"] for row in scored
                    if row["checks"]["calculation"] is not None]
    return {
        "answer_accuracy": sum(int(row["checks"]["answer"]) for row in scored) / n,
        "evidence_accuracy": sum(int(row["checks"]["evidence"]) for row in scored) / n,
        "calculation_accuracy": mean(int(value) for value in calculations) if calculations else None,
        "calculation_denominator": len(calculations),
        "format_accuracy": sum(int(row["checks"]["format"]) for row in scored) / n,
    }


def _group_metrics(scored: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        groups[str(row[key])].append(row)
    return {name: {"count": len(items), **_applicable_rates(items),
                   "reward_components": _component_rates(items)}
            for name, items in sorted(groups.items())}


def build_metrics(condition: str, denominator: dict[str, Any], scored: list[dict[str, Any]],
                  predictions: list[dict[str, Any]], grading_errors: list[dict[str, str]]) -> dict[str, Any]:
    rates = _applicable_rates(scored)
    component_rates = _component_rates(scored)
    denominator = dict(denominator)
    denominator.update({
        "evaluated_rows": len(predictions),
        "graded_rows": len(scored),
        "accuracy_denominator": len(scored),
        "grading_error_rows": len(grading_errors),
        "grading_errors": grading_errors,
        "evaluated_coverage_of_eligible": (
            len(predictions) / denominator["eligible_rows"] if denominator["eligible_rows"] else None),
        "graded_coverage_of_selected": len(scored) / denominator["selected_rows"] if denominator["selected_rows"] else None,
        "graded_coverage_of_eligible": len(scored) / denominator["eligible_rows"] if denominator["eligible_rows"] else None,
    })
    complete_pair_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    pair_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        if row.get("pair_id"):
            pair_groups[str(row["pair_id"])].append(row)
    for pair_id, items in sorted(pair_groups.items()):
        by_variant = {item["variant_type"]: item for item in items}
        if len(items) == 2 and set(by_variant) == {"original", "counterfactual"}:
            original = by_variant["original"]
            counterfactual = by_variant["counterfactual"]
            complete_pair_items.append((original, counterfactual))
    paired_rows = 2 * len(complete_pair_items)
    original_rows = [item[0] for item in complete_pair_items]
    cf_rows = [item[1] for item in complete_pair_items]
    calculation_pairs = [
        (original, counterfactual) for original, counterfactual in complete_pair_items
        if original["checks"]["calculation"] is not None and counterfactual["checks"]["calculation"] is not None
    ]
    answer_pair = [bool(original["checks"]["answer"] and counterfactual["checks"]["answer"])
                   for original, counterfactual in complete_pair_items]
    evidence_pair = [bool(original["checks"]["evidence"] and counterfactual["checks"]["evidence"])
                     for original, counterfactual in complete_pair_items]
    format_pair = [bool(original["checks"]["format"] and counterfactual["checks"]["format"])
                   for original, counterfactual in complete_pair_items]
    calculation_pair = [bool(original["checks"]["calculation"] and counterfactual["checks"]["calculation"])
                        for original, counterfactual in calculation_pairs]
    def _ratio(values: list[bool]) -> float | None:
        return mean(int(value) for value in values) if values else None
    cf_pairs = {
        "complete_pairs": len(complete_pair_items),
        "paired_rows": paired_rows,
        "paired_row_coverage_of_graded": paired_rows / len(scored) if scored else None,
        "answer_changed_pairs": sum(int(bool(row.get("answer_changed"))) for row in original_rows),
        "pair_accuracy": _ratio(answer_pair),
        "answer_pair_accuracy": _ratio(answer_pair),
        "original_answer_accuracy": _ratio([bool(row["checks"]["answer"]) for row in original_rows]),
        "counterfactual_answer_accuracy": _ratio([bool(row["checks"]["answer"]) for row in cf_rows]),
        "original_evidence_accuracy": _ratio([bool(row["checks"]["evidence"]) for row in original_rows]),
        "counterfactual_evidence_accuracy": _ratio([bool(row["checks"]["evidence"]) for row in cf_rows]),
        "evidence_pair_accuracy": _ratio(evidence_pair),
        "original_format_accuracy": _ratio([bool(row["checks"]["format"]) for row in original_rows]),
        "counterfactual_format_accuracy": _ratio([bool(row["checks"]["format"]) for row in cf_rows]),
        "format_pair_accuracy": _ratio(format_pair),
        "calculation_pairs": len(calculation_pairs),
        "calculation_pair_accuracy": _ratio(calculation_pair),
    }
    cf_pairs["original_calculation_accuracy"] = _ratio(
        [bool(row["checks"]["calculation"]) for row, _ in calculation_pairs])
    cf_pairs["counterfactual_calculation_accuracy"] = _ratio(
        [bool(row["checks"]["calculation"]) for _, row in calculation_pairs])
    cf_pairs["reward_components"] = {
        f"{key}_pair_accuracy": _ratio(
            [bool(original["components"][key] and counterfactual["components"][key])
             for original, counterfactual in complete_pair_items])
        for key in COMPONENT_KEYS
    }
    metrics: dict[str, Any] = {
        "schema": "chartqa-v4-teacher-eval-metrics-2",
        "metrics_builder_sha256": sha(Path(__file__).resolve()),
        "condition": condition,
        "condition_label": CONDITIONS[condition]["label"],
        "count": len(scored),
        **rates,
        "reward_components": {
            **component_rates,
            "denominator": len(scored),
            "semantics": "components() from chartqa.rewards.reward_v2, gated by format and reward weights",
        },
        "accuracy_semantics": "raw grade_row answer/evidence/format booleans over graded_rows; "
                              "calculation only where grade_row returns non-null (arithmetic rows)",
        "denominator": denominator,
        "by_variant": _group_metrics(scored, "variant_type"),
        "by_answer_type": _group_metrics(scored, "answer_type"),
        "by_expression_available": _group_metrics(scored, "expression_available"),
        "cf_pairs": cf_pairs,
        "checks_by_sample": {row["sample_id"]: {**row["checks"], "reward_components": row["components"]}
                             for row in scored},
        "grading_errors": grading_errors,
    }
    return metrics


def run_worker(run_dir: Path) -> None:
    started_at = _now()
    worker_start = time.perf_counter()
    manifest = read_json(run_dir / "manifest.json")
    require(sha(Path(__file__).resolve()) == manifest["source_sha256"],
            "teacher_eval.py changed after launch; refusing a different implementation")
    condition = manifest["condition"]
    require(condition in CONDITIONS, "Unknown condition in manifest")
    spec = CONDITIONS[condition]
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == manifest["gpu_policy"]["chosen"]["uuid"],
            "Worker CUDA_VISIBLE_DEVICES does not match the recorded GPU")
    dev_file = Path(manifest["dev"]["path"])
    allowed_dev_files = {SHARED_DEV.resolve(), FALLBACK_DEV.resolve()}
    require(dev_file in allowed_dev_files, f"Unexpected dev input path: {dev_file}")
    require(manifest["dev"]["source"] == "shared_v4_dev" or condition == "7b_plain",
            "Only 7b_plain may use the fallback dev inputs")
    print(f"[teacher_eval] condition={condition} run_dir={run_dir}", flush=True)
    print(f"[teacher_eval] manifest_input={dev_file} sha256={manifest['dev']['sha256']} limit={manifest['dev']['limit']}", flush=True)
    rows, digest = _read_jsonl_with_hash(dev_file)
    require(digest == manifest["dev"]["sha256"], "Dev input changed after launch; refusing mixed inputs")
    prepared, denominator = prepare_inputs(rows, condition, manifest["dev"]["limit"])
    require(denominator["selected_rows"] == manifest["input_denominator_before_generation"]["selected_rows"]
            and denominator["eligible_rows"] == manifest["input_denominator_before_generation"]["eligible_rows"],
            "Input denominator changed after launch")
    print(f"[teacher_eval] selected={denominator['selected_rows']} eligible={denominator['eligible_rows']} "
          f"excluded={denominator['excluded_rows']} required={spec['context_fields']}", flush=True)
    import torch
    from swift import InferRequest, RequestConfig
    from transformers import set_seed
    torch.cuda.init()
    engine, loaded = _load_engine(condition, spec["batch_size"])
    model = loaded["model"]
    model_load_seconds = loaded["model_load_seconds"]
    gpu_runtime = _gpu_runtime(torch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"[teacher_eval] model_loaded seconds={model_load_seconds:.2f} gpu={gpu_runtime['device_name']} "
          f"allocated_mib={gpu_runtime['allocated_mib_after_load']}", flush=True)
    request_config = RequestConfig(n=1, temperature=0.0, top_p=1.0, max_tokens=MAX_TOKENS, seed=SEED)
    set_seed(SEED)
    predictions: list[dict[str, Any]] = []
    generation_start = time.perf_counter()
    batch_size = spec["batch_size"]
    with torch.inference_mode():
        for offset in range(0, len(prepared), batch_size):
            block = prepared[offset:offset + batch_size]
            requests = [InferRequest(messages=row["messages"], images=row["images"]) for row in block]
            answers = engine.infer(requests, request_config, use_tqdm=False)
            require(len(answers) == len(block), "Engine returned an unexpected result count")
            for row, response in zip(block, answers, strict=True):
                if isinstance(response, Exception):
                    raise response
                choice = response.choices[0]
                predictions.append({
                    "sample_id": row["sample_id"], "completion": choice.message.content,
                    "finish_reason": choice.finish_reason,
                    "tokens": {"prompt": response.usage.prompt_tokens,
                               "completion": response.usage.completion_tokens},
                })
            print(f"[teacher_eval] generated {len(predictions)}/{len(prepared)} "
                  f"elapsed={time.perf_counter() - generation_start:.1f}s", flush=True)
    generation_seconds = time.perf_counter() - generation_start
    require(len(predictions) == len(prepared), "Missing predictions")
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    torch.cuda.synchronize()
    mib = 1024**2
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    gpu_runtime.update({
        "peak_allocated_mib": round(peak_allocated / mib, 2),
        "peak_reserved_mib": round(peak_reserved / mib, 2),
    })
    print(f"[teacher_eval] predictions_written seconds={generation_seconds:.2f} "
          f"peak_allocated_mib={gpu_runtime['peak_allocated_mib']} peak_reserved_mib={gpu_runtime['peak_reserved_mib']}", flush=True)
    # Gold labels are read only after every prediction has been persisted.
    gold_rows, master_sha = _read_jsonl_with_hash(MASTER)
    gold_index: dict[str, dict[str, Any]] = {}
    for gold_row in gold_rows:
        sample_id = gold_row.get("sample_id")
        require(isinstance(sample_id, str) and bool(sample_id), "Invalid master sample_id")
        require(sample_id not in gold_index, f"Duplicate master sample_id: {sample_id}")
        gold_index[sample_id] = gold_row
    scoring_start = time.perf_counter()
    expression_available = {row["sample_id"]: row["expression_available"] for row in prepared}
    scored: list[dict[str, Any]] = []
    graded_rows: list[dict[str, Any]] = []
    grading_errors: list[dict[str, str]] = []
    for prediction in predictions:
        sample_id = prediction["sample_id"]
        gold_row = gold_index.get(sample_id)
        if gold_row is None:
            grading_errors.append({"sample_id": sample_id, "reason": "master_missing"})
            continue
        try:
            grade = grade_row(gold_row, prediction["completion"])
            component_values = {key: float(value) for key, value in components(grade).items()}
            checks = {key: grade.get(key) for key in COMPONENT_KEYS}
        except Exception as error:
            grading_errors.append({"sample_id": sample_id, "reason": f"{type(error).__name__}: {error}"})
            continue
        scored.append({
            "sample_id": sample_id, "variant_type": gold_row.get("variant_type"),
            "pair_id": gold_row.get("pair_id"), "answer_type": gold_row.get("answer_type"),
            "expression_available": expression_available[sample_id],
            "answer_changed": bool(gold_row.get("answer_changed")), "checks": checks,
            "components": component_values,
        })
        graded_rows.append({
            "sample_id": sample_id, "condition": condition, **prediction,
            "gold": {key: gold_row.get(key) for key in (
                "answer", "answer_type", "evidence", "calculation", "operation", "supervision_unit",
                "pair_id", "variant_type", "family_id", "chart_type", "question_type", "answer_changed")},
            "grade": grade, "components": component_values,
        })
    scoring_seconds = time.perf_counter() - scoring_start
    write_jsonl(run_dir / "graded.jsonl", graded_rows)
    denominator = dict(denominator)
    denominator["master_rows"] = len(gold_rows)
    metrics = build_metrics(condition, denominator, scored, predictions, grading_errors)
    metrics["cf_pairs"]["master_sha256"] = master_sha
    write_json(run_dir / "metrics.json", metrics)
    finish_reasons = Counter(str(row.get("finish_reason")) for row in predictions)
    prompt_tokens = sum(int(row["tokens"]["prompt"] or 0) for row in predictions)
    completion_tokens = sum(int(row["tokens"]["completion"] or 0) for row in predictions)
    total_seconds = time.perf_counter() - worker_start
    try:
        gpu_after = gpu_snapshot()
    except Exception as error:
        gpu_after = {"error": f"{type(error).__name__}: {error}"}
    performance = {
        "condition": condition, "requests": len(predictions), "graded_rows": len(scored),
        "model_load_seconds": model_load_seconds, "generation_seconds": generation_seconds,
        "scoring_seconds": scoring_seconds, "total_worker_seconds": total_seconds,
        "requests_per_second": len(predictions) / generation_seconds if generation_seconds else None,
        "tokens_per_second": completion_tokens / generation_seconds if generation_seconds else None,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "prompt_tokens_mean": prompt_tokens / len(predictions) if predictions else None,
        "completion_tokens_mean": completion_tokens / len(predictions) if predictions else None,
        "finish_reasons": dict(sorted(finish_reasons.items())),
        "gpu_runtime": gpu_runtime, "gpu_snapshot_after": gpu_after,
        "worker_process": {"pid": os.getpid(), "pgid": os.getpgrp(),
                           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
    }
    write_json(run_dir / "performance.json", performance)
    finished = _now()
    write_json(run_dir / "result.json", {
        "exit_code": 0, "condition": condition, "started_at_worker": started_at, "finished": finished,
        "run_dir": str(run_dir), "predictions": "predictions.jsonl", "graded": "graded.jsonl",
        "metrics": "metrics.json", "performance": "performance.json",
    })
    print(f"[teacher_eval] complete graded={len(scored)}/{len(prepared)} answer_accuracy={metrics['answer_accuracy']} "
          f"total_seconds={total_seconds:.2f} finished={finished}", flush=True)


def worker_entry(run_dir: Path) -> int:
    run_dir = Path(run_dir).resolve()
    try:
        require((run_dir / "manifest.json").is_file(), f"Missing manifest.json in {run_dir}")
        run_worker(run_dir)
        return 0
    except BaseException as error:
        finished = _now()
        detail = f"{type(error).__name__}: {error}"
        try:
            write_json(run_dir / "error.json", {
                "exit_code": 1, "finished": finished, "error": detail,
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
        traceback.print_exc()
        return 1


def finalize_existing(run_dir: Path) -> dict[str, Any]:
    """Recompute the standardized metrics from already persisted predictions and grades."""
    run_dir = Path(run_dir).resolve()
    manifest = read_json(run_dir / "manifest.json")
    result = read_json(run_dir / "result.json")
    require(result.get("exit_code") == 0, "Cannot finalize an incomplete run")
    condition = manifest["condition"]
    predictions, _ = _read_jsonl_with_hash(run_dir / "predictions.jsonl")
    graded_rows, _ = _read_jsonl_with_hash(run_dir / "graded.jsonl")
    old_metrics = read_json(run_dir / "metrics.json")
    input_rows, _ = _read_jsonl_with_hash(Path(manifest["dev"]["path"]))
    prepared_inputs, denominator = prepare_inputs(input_rows, condition, manifest["dev"]["limit"])
    expression_by_id = {
        row["sample_id"]: bool(isinstance(row.get("expression"), str) and row["expression"].strip())
        for row in input_rows[:manifest["dev"]["limit"]]
    }
    graded_by_id: dict[str, dict[str, Any]] = {}
    for row in graded_rows:
        sample_id = row["sample_id"]
        require(sample_id not in graded_by_id, f"Duplicate graded sample_id: {sample_id}")
        graded_by_id[sample_id] = row
    scored: list[dict[str, Any]] = []
    grading_errors: list[dict[str, str]] = []
    for prediction in predictions:
        sample_id = prediction["sample_id"]
        row = graded_by_id.get(sample_id)
        if row is None:
            grading_errors.append({"sample_id": sample_id, "reason": "missing_from_graded_jsonl"})
            continue
        grade = row["grade"]
        gold = row["gold"]
        scored.append({
            "sample_id": sample_id, "variant_type": gold.get("variant_type"),
            "pair_id": gold.get("pair_id"), "answer_type": gold.get("answer_type"),
            "expression_available": expression_by_id.get(sample_id, False),
            "answer_changed": bool(gold.get("answer_changed")),
            "checks": {key: grade.get(key) for key in COMPONENT_KEYS},
            "components": {key: float(value) for key, value in components(grade).items()},
        })
    if "master_rows" in old_metrics.get("denominator", {}):
        denominator["master_rows"] = old_metrics["denominator"]["master_rows"]
    metrics = build_metrics(condition, denominator, scored, predictions, grading_errors)
    master_sha = old_metrics.get("cf_pairs", {}).get("master_sha256")
    if master_sha:
        metrics["cf_pairs"]["master_sha256"] = master_sha
    backup = run_dir / "metrics.worker.json"
    if not backup.exists():
        shutil.copyfile(run_dir / "metrics.json", backup)
    write_json(run_dir / "metrics.json", metrics)
    context_path = run_dir / "contexts.jsonl"
    if not context_path.exists():
        write_jsonl(context_path, prepared_inputs)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    launch_parser = subparsers.add_parser("launch", help="validate inputs, select an allowed GPU, and start a detached worker")
    launch_parser.add_argument("--condition", required=True, choices=CONDITION_ORDER)
    launch_parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    launch_parser.add_argument("--gpu", type=int, choices=ALLOWED_GPUS, default=None,
                               help="pin one of the allowed GPUs; default chooses from live free VRAM/utilization")
    launch_parser.add_argument("--min-free-mib", type=int, default=None)
    worker_parser = subparsers.add_parser("worker", help="run one evaluation in an existing run directory")
    worker_parser.add_argument("--run-dir", type=Path, required=True)
    finalize_parser = subparsers.add_parser("finalize", help="recompute standardized metrics from persisted grades")
    finalize_parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "worker":
        return worker_entry(args.run_dir)
    if args.command == "finalize":
        metrics = finalize_existing(args.run_dir)
        print(json.dumps({"condition": metrics["condition"], "count": metrics["count"],
                          "answer_accuracy": metrics["answer_accuracy"],
                          "schema": metrics["schema"]}, ensure_ascii=False))
        return 0
    meta = launch(args.condition, args.limit, args.gpu, args.min_free_mib)
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
