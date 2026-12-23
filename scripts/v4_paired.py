#!/usr/bin/env python3
"""Paired official-metric acceptance for ChartQA V4 (read-only, no GPU).

The script verifies the frozen E0/E1 official A/B/C sources, compares each
available E2-E7 full source with E0, and inspects dev128 E3/E6 regressions.
It writes only experiments/v4/paired.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT = Path(__file__).resolve()
ROOT_DEFAULT = SCRIPT.parents[1]
if str(ROOT_DEFAULT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT / "src"))

import yaml  # noqa: E402
from chartqa.evaluation.chart_metrics import answer_text, field  # noqa: E402
from chartqa.rewards.reward_v2 import grade_row  # noqa: E402

ROOT = ROOT_DEFAULT
GROUPS = ("E2", "E3", "E4", "E5", "E6", "E7")
BASELINES = ("E0", "E1")
SPLITS = ("A", "B", "C")
BASELINE_DEV = {
    "E0": "experiments/v3/transformers-de5e0dee9a8b",
    "E1": "experiments/v3/transformers-a12c53d80738",
}
BASELINE_OFFICIAL = {
    "E0": {
        "A": "experiments/v3/transformers-82815169e43e",
        "B": "experiments/v3/transformers-7927eefad2d9",
        "C": "experiments/v3/transformers-684b3a8b4899",
    },
    "E1": {
        "A": "experiments/v3/transformers-8cda3ef821f3",
        "B": "experiments/v3/transformers-858708049326",
        "C": "experiments/v3/transformers-a045c7cc91fb",
    },
}
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 42
EPS = 1e-12


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with Path(path).open(encoding="utf-8") as source:
            return json.load(source)
    except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return default


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def rel(path: Path, root: Path | None = None) -> str:
    root = (root or ROOT).resolve()
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def from_ref(value: str | Path, root: Path | None = None) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root or ROOT).resolve() / path


def link(path: Path, label: str, base: Path) -> str:
    try:
        relative = os.path.relpath(str(Path(path).resolve()), str(Path(base).resolve())).replace(os.sep, "/")
    except OSError:
        relative = str(path)
    return f"[{label}]({relative})"


def get(value: Any, *keys: str, default: Any = None) -> Any:
    current = value
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def rate(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def fmt_pct(value: Any) -> str:
    return f"{100 * float(value):.2f}%" if isinstance(value, (int, float)) else "—"


def fmt_score(value: Any) -> str:
    return f"{float(value):.6f}" if isinstance(value, (int, float)) else "—"


def fmt_delta(value: Any) -> str:
    return f"{float(value):+.6f}" if isinstance(value, (int, float)) else "—"


def fmt_ci(low: Any, high: Any) -> str:
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return "—"
    return f"[{low:+.6f}, {high:+.6f}]"


def short(value: Any, length: int = 80) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= length else text[: length - 1] + "…"


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_value(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


# --------------------------------------------------------------- score loading


def load_ac(run: Path) -> dict[str, Any]:
    raw_path = run / "raw.jsonl"
    rows = read_jsonl(raw_path)
    scores: dict[str, float] = {}
    clusters: dict[str, str] = {}
    ids: list[str] = []
    errors: list[str] = []
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            errors.append("raw row without sample_id")
            continue
        if sample_id in scores:
            errors.append(f"duplicate raw sample_id {sample_id}")
            continue
        score = row.get("official_score")
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            errors.append(f"{sample_id}: missing/non-finite official_score")
            continue
        scores[sample_id] = float(score)
        ids.append(sample_id)
        cluster = row.get("image_cluster")
        clusters[sample_id] = str(cluster) if isinstance(cluster, str) and cluster else sample_id
    predictions_path = run / "predictions.jsonl"
    prediction_ids: list[str] = []
    prediction_errors: list[str] = []
    if predictions_path.is_file():
        predictions = read_jsonl(predictions_path)
        prediction_ids = [row.get("sample_id") for row in predictions if isinstance(row.get("sample_id"), str)]
        if prediction_ids != ids:
            prediction_errors.append("predictions IDs/order differ from raw.jsonl")
    else:
        prediction_errors.append("predictions.jsonl missing")
    metrics = read_json(run / "metrics.json", {}) or {}
    metric = get(metrics, "raw", "overall", "accuracy")
    score_sum = sum(scores.values())
    expected_metric = score_sum / len(scores) if scores else None
    errors.extend(prediction_errors)
    if isinstance(metric, (int, float)) and expected_metric is not None and abs(metric - expected_metric) > 1e-9:
        errors.append("metrics.raw.overall.accuracy differs from official_score mean")
    return {
        "kind": "ac",
        "run": run,
        "rows": rows,
        "scores": scores,
        "clusters": clusters,
        "ids": ids,
        "score_sum": score_sum,
        "metric": metric,
        "predictions": prediction_ids,
        "errors": errors,
    }


def load_b(run: Path) -> dict[str, Any]:
    rows = read_jsonl(run / "raw.jsonl")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    errors: list[str] = []
    for row in rows:
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            errors.append("raw row without pair_id")
            continue
        if pair_id not in grouped:
            order.append(pair_id)
        grouped[pair_id].append(row)
    pairs: dict[str, dict[str, Any]] = {}
    inconsistent_flags = 0
    for pair_id, items in grouped.items():
        variants = {item.get("variant_type") for item in items}
        correct = len(items) == 2 and variants == {"original", "counterfactual"} and all(
            bool(get(item, "grade", "answer")) for item in items
        )
        if len(items) != 2 or variants != {"original", "counterfactual"}:
            errors.append(f"{pair_id}: expected original+counterfactual")
        flags = {bool(item.get("pair_correct")) for item in items}
        if flags and flags != {correct}:
            inconsistent_flags += 1
        families = {str(item.get("family_id")) for item in items if item.get("family_id")}
        if len(families) != 1:
            errors.append(f"{pair_id}: missing/multiple family_id")
        family = next(iter(families), pair_id)
        pairs[pair_id] = {"correct": bool(correct), "family": family}
    metrics = read_json(run / "metrics.json", {}) or {}
    metric = get(metrics, "raw", "pair_accuracy")
    pair_mean = sum(1 for value in pairs.values() if value["correct"]) / len(pairs) if pairs else None
    if isinstance(metric, (int, float)) and pair_mean is not None and abs(metric - pair_mean) > 1e-9:
        errors.append("metrics.raw.pair_accuracy differs from recomputed both-correct pairs")
    predictions_path = run / "predictions.jsonl"
    prediction_ids: list[str] = []
    if predictions_path.is_file():
        prediction_ids = [row.get("sample_id") for row in read_jsonl(predictions_path)
                          if isinstance(row.get("sample_id"), str)]
        raw_ids = [row.get("sample_id") for row in rows]
        if prediction_ids != raw_ids:
            errors.append("predictions IDs/order differ from raw.jsonl")
    else:
        errors.append("predictions.jsonl missing")
    return {
        "kind": "b",
        "run": run,
        "rows": rows,
        "pairs": pairs,
        "order": order,
        "metric": metric,
        "pair_mean": pair_mean,
        "predictions": prediction_ids,
        "inconsistent_flags": inconsistent_flags,
        "errors": errors + ([f"{inconsistent_flags} pairs: pair_correct differs from both-grades test"] if inconsistent_flags else []),
    }


# ------------------------------------------------------------------ protocol


def decode_signature(config: Mapping[str, Any]) -> dict[str, Any]:
    model = dict(config.get("model") or {})
    model.pop("adapters", None)
    training = config.get("training") or {}
    return {
        "model": {key: model.get(key) for key in ("base", "max_pixels", "visual_tokens")},
        "backend": training.get("backend"),
        "batch_size": training.get("batch_size"),
        "max_length": training.get("max_length"),
        "template": training.get("template"),
        "seed": training.get("seed"),
        "sampling": training.get("sampling"),
    }


def split_signature(config: Mapping[str, Any], split: str) -> dict[str, Any]:
    dataset = config.get("dataset") or {}
    return {
        "split": dataset.get("splits", {}).get(split) if isinstance(dataset.get("splits"), Mapping) else None,
        "grading": dataset.get("grading"),
    }


def decode_text(signature: Mapping[str, Any]) -> str:
    model = signature.get("model") or {}
    sampling = signature.get("sampling") or {}
    return (f"{Path(str(model.get('base'))).name}; max_pixels={model.get('max_pixels')}; "
            f"visual_tokens={model.get('visual_tokens')}; {signature.get('backend')}; "
            f"batch={signature.get('batch_size')}; max_length={signature.get('max_length')}; "
            f"seed={signature.get('seed')}; temperature={sampling.get('temperature')}; "
            f"top_p={sampling.get('top_p')}; max_tokens={sampling.get('max_tokens')}; "
            f"template={signature.get('template')}")


def adapter_info(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    ref = get(config, "experiment", "adapter")
    if not isinstance(ref, str) or not ref:
        return {"path": None, "file": None, "sha": None, "error": "adapter missing from config"}
    adapter_path = from_ref(ref, root).resolve()
    model_file = adapter_path / "adapter_model.safetensors"
    result = {"path": rel(adapter_path, root), "file": rel(model_file, root) if model_file.exists() else None,
              "sha": None, "error": None}
    if not model_file.is_file():
        result["error"] = "adapter_model.safetensors missing"
        return result
    result["sha"] = sha256(model_file)
    return result


# ------------------------------------------------------------- baseline audit


def baseline_record(root: Path, group: str, split: str) -> dict[str, Any]:
    run = root / BASELINE_OFFICIAL[group][split]
    config = read_json(run / "config.json", {}) or {}
    if split == "B":
        loaded = load_b(run)
    else:
        loaded = load_ac(run)
    performance = read_json(run / "performance.json", {}) or {}
    adapter = adapter_info(config, root)
    actual_sha = adapter.get("sha")
    reported_sha = performance.get("adapter_sha256")
    if isinstance(actual_sha, str) and isinstance(reported_sha, str) and actual_sha != reported_sha:
        loaded["errors"].append("performance.adapter_sha256 differs from weights on disk")
    expected == rate(loaded.get("score_sum"), len(loaded.get("scores", {}))) if False else None
    return {
        "group": group,
        "split": split,
        "run": run,
        "config": config,
        "loaded": loaded,
        "performance": performance,
        "adapter": adapter,
        "decode": decode_signature(config),
        "decode_hash": digest_value(decode_signature(config)),
        "protocol_hash": digest_value(split_signature(config, split)),
        "errors": list(loaded["errors"]),
    }


def baseline_dev_record(root: Path, group: str) -> dict[str, Any]:
    run = root / BASELINE_DEV[group]
    config = read_json(run / "config.json", {}) or {}
    return {
        "run": run,
        "config": config,
        "decode_hash": digest_value(decode_signature(config)),
        "adapter": adapter_info(config, root),
        "performance": read_json(run / "performance.json", {}) or {},
    }


# ------------------------------------------------------------------- V4 source


def v4_source(root: Path, group: str, tag: str, state_jobs: Mapping[str, Any]) -> dict[str, Any]:
    out = root / "experiments/v4" / group / "full" / "eval" / tag
    result = read_json(out / "result.json", {}) or {}
    source_json = read_json(out / "source.json", {}) or {}
    state = get(state_jobs, f"{group}.full.eval.{tag}", "state") or result.get("state")
    if not state:
        state = "missing" if not out.exists() else "pending"
    source = source_json.get("source") if isinstance(source_json.get("source"), str) else None
    source_dir = from_ref(source, root) if source else None
    imported = read_json(out / "import.json", {}) or {}
    if imported.get("resolved_by") == "rescore-import" and isinstance(imported.get("replay"), str):
        candidate = from_ref(imported["replay"], root)
        if (candidate.is_dir() and (candidate / "raw.jsonl").is_file()
                and (candidate / "metrics.json").is_file() and (candidate / "predictions.jsonl").is_file()
                and sha256(candidate / "metrics.json") == imported.get("metrics_sha256")
                and sha256(candidate / "predictions.jsonl") == imported.get("predictions_sha256")):
            source_dir = candidate
    raw = source_dir / "raw.jsonl" if source_dir is not None else out / "raw.jsonl"
    pred = source_dir / "predictions.jsonl" if source_dir is not None else out / "predictions.jsonl"
    config_path = source_dir / "config.json" if source_dir is not None else out / "config.json"
    metrics_path = out / "metrics.json" if (out / "metrics.json").exists() else (
        source_dir / "metrics.json" if source_dir is not None else None)
    return {
        "group": group,
        "tag": tag,
        "out": out,
        "state": state,
        "source_dir": source_dir,
        "raw": raw if raw.is_file() else None,
        "predictions": pred if pred.is_file() else None,
        "config": read_json(config_path, {}) or {} if config_path.is_file() else {},
        "config_path": config_path if config_path.is_file() else None,
        "metrics_path": metrics_path if metrics_path is not None and metrics_path.is_file() else None,
        "result": result,
    }


# ------------------------------------------------------------- paired stats


def bootstrap_ci(clusters: Sequence[Sequence[float]], reps: int = BOOTSTRAP_REPS,
                 seed: int = BOOTSTRAP_SEED) -> tuple[float | None, float | None]:
    if not clusters:
        return None, None
    rng = random.Random(seed)
    means: list[float] = []
    cluster_count = len(clusters)
    for _ in range(reps):
        total = 0.0
        count = 0
        for _ in range(cluster_count):
            chosen = clusters[rng.randrange(cluster_count)]
            total += sum(chosen)
            count += len(chosen)
        means.append(total / count if count else 0.0)
    means.sort()
    low_index = max(0, int(0.025 * reps) - 1)
    high_index = min(reps - 1, int(0.975 * reps) - 1)
    return means[low_index], means[high_index]


def paired_stats(base_map: Mapping[str, float], group_map: Mapping[str, float],
                 base_clusters: Mapping[str, str], group_clusters: Mapping[str, str],
                 cluster_label: str) -> dict[str, Any]:
    common = [key for key in base_map if key in group_map]
    deltas = [float(group_map[key]) - float(base_map[key]) for key in common]
    grouped: dict[str, list[float]] = defaultdict(list)
    cluster_mismatch = 0
    for key, delta in zip(common, deltas):
        base_cluster = base_clusters.get(key)
        group_cluster = group_clusters.get(key)
        if group_cluster is not None and base_cluster is not None and group_cluster != base_cluster:
            cluster_mismatch += 1
        grouped[str(base_cluster if base_cluster is not None else key)].append(float(delta))
    low, high = bootstrap_ci(list(grouped.values()))
    improved = sum(1 for value in deltas if value > EPS)
    regressed = sum(1 for value in deltas if value < -EPS)
    ties = len(deltas) - improved - regressed
    return {
        "n": len(common),
        "total": len(base_map),
        "missing": len(base_map) - len(common),
        "extra": len(set(group_map) - set(base_map)),
        "e0_mean": statistics.fmean(base_map[key] for key in common) if common else None,
        "group_mean": statistics.fmean(group_map[key] for key in common) if common else None,
        "delta": statistics.fmean(deltas) if deltas else None,
        "ci_low": low,
        "ci_high": high,
        "improved": improved,
        "regressed": regressed,
        "ties": ties,
        "clusters": len(grouped),
        "cluster_label": cluster_label,
        "cluster_mismatch": cluster_mismatch,
    }


def map_from_loaded(loaded: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    if loaded.get("kind") == "ac":
        return dict(loaded["scores"]), dict(loaded["clusters"])
    values = {key: 1.0 if pair["correct"] else 0.0 for key, pair in loaded["pairs"].items()}
    clusters = {key: pair["family"] for key, pair in loaded["pairs"].items()}
    return values, clusters


# --------------------------------------------------------------- dev compare


def cause(grade: Mapping[str, Any], completion: str, numeric_only: bool = False) -> str:
    if not bool(grade.get("format")):
        return "格式/标签不完整"
    if not bool(grade.get("evidence")):
        return "证据值不符"
    arithmetic = grade.get("calculation") is not None
    if arithmetic and not bool(grade.get("calculation")):
        if grade.get("operation") is False:
            return "算式运算类型错误"
        if grade.get("grounded_operands") is False:
            return "算式操作数未绑定证据"
        if grade.get("equation_valid") is False:
            return "算式等号结果错误（数值/舍入）"
        if grade.get("agrees_with_final") is False:
            return "算式结果与最终答案不一致"
        return "算式未通过"
    if not bool(grade.get("answer")):
        if arithmetic or numeric_only:
            return "最终数值错误"
        return "最终答案错误"
    if arithmetic and grade.get("no_arithmetic") is False:
        return "未给出算术过程"
    return "通过"


def numeric_delta(grade: Mapping[str, Any]) -> float | None:
    gold = grade.get("gold_magnitude")
    prediction = grade.get("prediction_magnitude")
    if isinstance(gold, (int, float)) and isinstance(prediction, (int, float)):
        return float(prediction) - float(gold)
    return None


def dev_compare(root: Path, base_completions: Mapping[str, str], group_completions: Mapping[str, str],
                base_name: str, group_name: str, gold: Mapping[str, Mapping[str, Any]],
                shared_ids: Sequence[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for sample_id in shared_ids:
        if sample_id not in base_completions or sample_id not in group_completions:
            continue
        gold_row = gold[sample_id]
        base_grade = grade_row(gold_row, base_completions[sample_id])
        group_grade = grade_row(gold_row, group_completions[sample_id])
        if base_grade["answer"] and not group_grade["answer"]:
            direction = "loss"
        elif not base_grade["answer"] and group_grade["answer"]:
            direction = "gain"
        else:
            direction = "tie"
        arithmetic = gold_row.get("calculation") is not None
        rows.append({
            "sample_id": sample_id,
            "question": gold_row.get("question"),
            "variant": gold_row.get("variant_type"),
            "operation": gold_row.get("operation"),
            "arithmetic": arithmetic,
            "gold_answer": gold_row.get("answer"),
            "gold_calc": gold_row.get("calculation"),
            "base_answer": answer_text(base_completions[sample_id]),
            "base_calc": field(base_completions[sample_id], "calculation"),
            "group_answer": answer_text(group_completions[sample_id]),
            "group_calc": field(group_completions[sample_id], "calculation"),
            "base_grade": base_grade,
            "group_grade": group_grade,
            "direction": direction,
            "group_cause": cause(group_grade, group_completions[sample_id], arithmetic),
            "base_cause": cause(base_grade, base_completions[sample_id], arithmetic),
            "numeric_delta": numeric_delta(group_grade),
        })
    arithmetic_rows = [row for row in rows if row["arithmetic"]]
    gains = [row for row in rows if row["direction"] == "gain"]
    losses = [row for row in rows if row["direction"] == "loss"]

    def sort_key(row: Mapping[str, Any]) -> tuple[int, float, str]:
        return (0 if row["arithmetic"] else 1,
                -abs(float(row.get("numeric_delta") or 0.0)),
                row["sample_id"])

    losses.sort(key=sort_key)
    gains.sort(key=sort_key)
    return {
        "group": group_name,
        "base": base_name,
        "n": len(rows),
        "base_correct": sum(1 for row in rows if row["base_grade"]["answer"]),
        "group_correct": sum(1 for row in rows if row["group_grade"]["answer"]),
        "gains": gains,
        "losses": losses,
        "ties": sum(1 for row in rows if row["direction"] == "tie"),
        "arithmetic_n": len(arithmetic_rows),
        "base_calc_correct": sum(1 for row in arithmetic_rows if bool(row["base_grade"]["calculation"])),
        "group_calc_correct": sum(1 for row in arithmetic_rows if bool(row["group_grade"]["calculation"])),
        "calc_gains": sum(1 for row in arithmetic_rows if not row["base_grade"]["calculation"] and row["group_grade"]["calculation"]),
        "calc_losses": sum(1 for row in arithmetic_rows if row["base_grade"]["calculation"] and not row["group_grade"]["calculation"]),
        "group_loss_causes": dict(Counter(row["group_cause"] for row in losses)),
        "group_gain_fixes": dict(Counter(row["base_cause"] for row in gains)),
    }


def load_completions(run: Path) -> dict[str, str]:
    path = run / "predictions.jsonl"
    if not path.is_file():
        return {}
    return {row["sample_id"]: row.get("completion", "") for row in read_jsonl(path)
            if isinstance(row.get("sample_id"), str)}


# ------------------------------------------------------------------- report


def baseline_table(left: Mapping[str, Any], right: Mapping[str, Any], out_root: Path) -> list[str]:
    lines = [
        "| 组 | A 官方源 | B 官方源 | C 官方源 | 权重来源 | A 原始分 | B 两题均对 | C 原始分 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in BASELINES:
        row = left[group]
        sources = []
        values = []
        for split in SPLITS:
            rec = row["official"][split]
            sources.append(link(rec["run"], split, out_root))
            loaded = rec["loaded"]
            if split == "B":
                values.append(f"{loaded['pair_mean']:.6f} ({sum(1 for p in loaded['pairs'].values() if p['correct'])}/{len(loaded['pairs'])})")
            else:
                values.append(f"{loaded['score_sum']:.6f}/{len(loaded['scores'])} ({loaded['metric']:.4f})")
        adapter = row["adapter"]
        adapter_text = "—"
        if adapter.get("path"):
            adapter_text = f"`{Path(adapter['path']).name}` / `{str(adapter.get('sha') or '')[:12]}`"
        lines.append(f"| {group} | {sources[0]} | {sources[1]} | {sources[2]} | {adapter_text} | {values[0]} | {values[1]} | {values[2]} |")
    return lines


def source_table(records: Mapping[str, Mapping[str, Any]], state_jobs: Mapping[str, Any],
                 out_root: Path) -> list[str]:
    lines = [
        "| 组 | full 训练 | dev128 | A | B | C | 协议/ID |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in GROUPS:
        recs = records[group]
        cells: list[str] = []
        for tag in ("dev128", "A", "B", "C"):
            rec = recs[tag]
            state = rec.get("state", "missing")
            if rec.get("source_dir") is not None:
                cells.append(f"{link(rec['source_dir'], tag, out_root)} `{state}`")
            elif rec.get("out").exists():
                cells.append(f"`{state}` " + link(rec["out"], "out", out_root))
            else:
                cells.append(f"`{state}`")
        full_state = get(state_jobs, f"{group}.full", "state") or "missing"
        protocol = recs["A"].get("protocol", "—")
        lines.append(f"| {group} | `{full_state}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {protocol} |")
    return lines


def stats_table(label: str, rows: Mapping[str, Mapping[str, Any]], total: int,
                cluster_label: str = "—") -> list[str]:
    lines = [
        f"| 组 | 源 | n/{total} | E0 均值 | 组均值 | Δ | 95% 配对CI | 改善/退步/平 | 簇 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for group in GROUPS:
        item = rows[group]
        stat = item.get("stat")
        if stat is None:
            lines.append(f"| {group} | {item.get('missing', '缺源')} | 0/{total} | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {group} | {item.get('source_label', '—')} | {stat['n']}/{total} | "
            f"{fmt_score(stat['e0_mean'])} | {fmt_score(stat['group_mean'])} | {fmt_delta(stat['delta'])} | "
            f"{fmt_ci(stat['ci_low'], stat['ci_high'])} | {stat['improved']}/{stat['regressed']}/{stat['ties']} | "
            f"{stat['clusters']} |"
        )
    return lines


def example_lines(comparison: Mapping[str, Any], group: str) -> list[str]:
    lines: list[str] = []
    losses = comparison["losses"][:8]
    gains = comparison["gains"][:5]
    if not losses and not gains:
        return ["- 未发现答案层面的得/失变化。"]
    for row in losses:
        suffix = ""
        if isinstance(row.get("numeric_delta"), float):
            suffix += f"，数值差 {row['numeric_delta']:+.6f}"
        lines.append(
            f"- **失分** `{row['sample_id']}`（{row.get('variant')}，{row.get('operation')}）："
            f"Q={short(row.get('question'), 180)}；金标 `{short(row.get('gold_answer'), 30)}`；"
            f"E0 `{short(row.get('base_answer'), 40)}`；{group} `{short(row.get('group_answer'), 40)}`；"
            f"组算式 `{short(row.get('group_calc'), 100)}`；错因：{row.get('group_cause')}{suffix}"
        )
    for row in gains:
        lines.append(
            f"- **得分** `{row['sample_id']}`（{row.get('variant')}，{row.get('operation')}）："
            f"Q={short(row.get('question'), 180)}；金标 `{short(row.get('gold_answer'), 30)}`；"
            f"E0 `{short(row.get('base_answer'), 40)}`（E0 错因：{row.get('base_cause')}）；"
            f"{group} `{short(row.get('group_answer'), 40)}`；组算式 `{short(row.get('group_calc'), 100)}`"
        )
    return lines


def build(root: Path) -> tuple[str, dict[str, Any]]:
    global ROOT
    ROOT = root.resolve()
    out_root = ROOT / "experiments/v4"
    state = read_json(out_root / "state.json", {}) or {}
    state_jobs = state.get("jobs") if isinstance(state.get("jobs"), Mapping) else {}
    benchmarks = yaml.safe_load((ROOT / "configs/datasets/benchmarks.yaml").read_text(encoding="utf-8"))
    shared = read_jsonl(out_root / "shared/dev.jsonl")
    shared_ids = [row.get("sample_id") for row in shared]
    gold_rows = read_jsonl(ROOT / "data/chartqa-cf-v2/data/dev_master.jsonl")
    gold_by = {row.get("sample_id"): row for row in gold_rows}
    dev_gold = {sample_id: gold_by[sample_id] for sample_id in shared_ids if sample_id in gold_by}

    baseline: dict[str, Any] = {}
    for group in BASELINES:
        dev = baseline_dev_record(ROOT, group)
        official = {split: baseline_record(ROOT, group, split) for split in SPLITS}
        adapters = {dev["adapter"].get("path")} | {official[split]["adapter"].get("path") for split in SPLITS}
        decode_hashes = {dev["decode_hash"]} | {official[split]["decode_hash"] for split in SPLITS}
        errors: list[str] = []
        if len(adapters) != 1:
            errors.append(f"multiple adapter paths: {sorted(str(x) for x in adapters)}")
        if len(decode_hashes) != 1:
            errors.append("decode signatures differ between official ABC and dev")
        for split in SPLITS:
            errors.extend(f"{split}: {text}" for text in official[split]["errors"])
        baseline[group] = {
            "dev": dev,
            "official": official,
            "adapter": dev["adapter"],
            "decode": dev["decode_hash"],
            "errors": errors,
        }

    baseline_pairs = []
    for split in SPLITS:
        e0 = baseline["E0"]["official"][split]
        e1 = baseline["E1"]["official"][split]
        if split == "B":
            ids0, ids1 = e0["loaded"]["order"], e1["loaded"]["order"]
            id_ok = ids0 == ids1
        else:
            ids0, ids1 = e0["loaded"]["ids"], e1["loaded"]["ids"]
            id_ok = ids0 == ids1
        baseline_pairs.append({
            "split": split,
            "id_equal": id_ok,
            "protocol_equal": e0["protocol_hash"] == e1["protocol_hash"],
            "decode_equal": e0["decode_hash"] == e1["decode_hash"],
        })

    v4: dict[str, dict[str, Any]] = {}
    for group in GROUPS:
        recs = {tag: v4_source(ROOT, group, tag, state_jobs) for tag in ("dev128", "A", "B", "C")}
        protocol = "—"
        config = recs["A"]["config"]
        e0_a = baseline["E0"]["official"]["A"]
        if config:
            differences = []
            if digest_value(decode_signature(config)) != e0_a["decode_hash"]:
                differences.append("decode")
            if digest_value(split_signature(config, "A")) != e0_a["protocol_hash"]:
                differences.append("A协议")
            protocol = "一致" if not differences else "差异:" + ",".join(differences)
        recs["protocol"] = protocol
        v4[group] = recs

    base_maps = {split: map_from_loaded(baseline["E0"]["official"][split]["loaded"]) for split in SPLITS}
    stats: dict[str, dict[str, Any]] = {split: {} for split in SPLITS}
    missing: dict[str, list[str]] = {group: [] for group in GROUPS}
    for group in GROUPS:
        for split in SPLITS:
            rec = v4[group][split]
            if rec.get("raw") is None:
                missing[group].append(split)
                stats[split][group] = {"stat": None, "missing": f"缺{split}源", "source_label": "—"}
                continue
            try:
                loaded = load_b(rec["source_dir"]) if split == "B" else load_ac(rec["source_dir"])
                group_map, group_clusters = map_from_loaded(loaded)
                if split == "B":
                    base_clusters = base_maps["B"][1]
                    cluster_label = "family_id"
                else:
                    base_clusters = base_maps[split][1]
                    cluster_label = "image_cluster"
                base_cluster_map = base_clusters
                delta = paired_stats(base_maps[split][0], group_map, base_cluster_map,
                                     group_clusters, cluster_label)
                stats[split][group] = {
                    "stat": delta,
                    "source_label": link(rec["source_dir"], split, out_root) if rec.get("source_dir") else "—",
                    "loaded_errors": loaded.get("errors", []),
                    "prediction": rec.get("predictions"),
                }
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, ValueError) as error:
                stats[split][group] = {"stat": None, "missing": f"{split}源无效: {type(error).__name__}",
                                       "source_label": "—"}

    invalid_completed: list[str] = []
    for group in GROUPS:
        for split in SPLITS:
            if v4[group][split].get("state") == "done" and stats[split][group].get("stat") is None:
                invalid_completed.append(f"{group}.{split}")

    # dev128 E3/E6 analysis against E0.
    dev_base = load_completions(ROOT / BASELINE_DEV["E0"])
    dev_comparisons: dict[str, Any] = {}
    for group in ("E3", "E6"):
        rec = v4[group]["dev128"]
        if rec.get("predictions") is None:
            dev_comparisons[group] = None
            continue
        group_completions = load_completions(rec["source_dir"]) if rec.get("source_dir") else {}
        dev_comparisons[group] = dev_compare(ROOT, dev_base, group_completions, "E0", group,
                                             dev_gold, shared_ids)

    lines: list[str] = []
    lines.append("# ChartQA V4 配对验收")
    lines.append("")
    lines.append(f"- 生成时间：{now()}；只读汇总，不使用 GPU；缺失项保留为缺源，可重跑补齐。")
    lines.append(f"- 题面：A={len(base_maps['A'][0])}，B={len(base_maps['B'][0])} 对，C={len(base_maps['C'][0])}；"
                 "A/C 使用官方逐题 `official_score`（C 保留软分），B 使用 800 对“两题均对”。")
    lines.append("")
    lines.append("## 1. 可比性核验")
    lines.append("")
    lines.append("### E0/E1 官方 ABC 来源")
    lines.append("")
    lines.extend(baseline_table(baseline, baseline, out_root))
    lines.append("")
    decode_texts = {decode_text(decode_signature(baseline[group]["dev"]["config"])) for group in BASELINES}
    if len(decode_texts) == 1:
        lines.append(f"- 解码/模型：{next(iter(decode_texts))}；E0/E1 官方 ABC 与 dev 配置一致。")
    else:
        lines.append("- 解码/模型：E0/E1 存在差异，详见各 run 的 config.json。")
    checks = []
    for item in baseline_pairs:
        checks.append(f"{item['split']} id={'一致' if item['id_equal'] else '不一致'}/"
                      f"协议={'一致' if item['protocol_equal'] else '不一致'}")
    lines.append("- ID/协议：E0/E1 " + "；".join(checks) + "。")
    lines.append("- 权重路径：" + "；".join(f"{group} `{baseline[group]['adapter'].get('path')}`" for group in BASELINES) + "。")
    baseline_errors = [f"{group}: {text}" for group in BASELINES for text in baseline[group]["errors"]]
    if baseline_errors:
        lines.append("- 基线核验问题：" + "；".join(baseline_errors[:12]))
    else:
        lines.append("- 基线核验：官方 raw 条数/ID 与 predictions 对齐，raw 总分复算与 metrics.raw 一致；"
                     "权重 adapter 路径在 A/B/C 与 dev 中一致，且磁盘 SHA-256 与 performance 记录一致。")
    lines.append("")
    lines.append("### E2–E7 full 评测源")
    lines.append("")
    lines.extend(source_table(v4, state_jobs, out_root))
    lines.append("")
    lines.append("E3/E6 当前已有 dev128；A/B/C full 源未完成时不参与配对统计。")
    lines.append("")
    lines.append("## 2. A 官方原始软分配对（E2–E7 vs E0）")
    lines.append("")
    lines.append("每题为 `official_score` 的配对差；A 为 0/1，C 保留软分。CI 为 2000 次配对 bootstrap，"
                 "百分位 95%，seed 42；A/C 无 family_id，按 `image_cluster`（同图簇）重采样，B 按 `family_id`。")
    lines.append("")
    lines.extend(stats_table("A", stats["A"], len(base_maps["A"][0]), "image_cluster"))
    lines.append("")
    lines.append("## 3. C 官方原始软分配对（E2–E7 vs E0）")
    lines.append("")
    lines.extend(stats_table("C", stats["C"], len(base_maps["C"][0]), "image_cluster"))
    lines.append("")
    lines.append("## 4. B 800 对“两题均对”（E2–E7 vs E0）")
    lines.append("")
    lines.extend(stats_table("B", stats["B"], len(base_maps["B"][0]), "family_id"))
    lines.append("")
    lines.append("## 5. dev128：E3/E6 相对 E0 的得失与错因")
    lines.append("")
    if not dev_comparisons:
        lines.append("- E3/E6 dev128 源缺失。")
    lines.append("| 组 | E0 答对/128 | 组答对 | 得/失/平 | E0 算式对/64 | 组算式对 | 算式得/失 | 主要失分错因 |")
    lines.append("| --- | ---: | ---: | --- | ---: | ---: | --- | --- |")
    for group, comparison in dev_comparisons.items():
        if comparison is None:
            lines.append(f"| {group} | — | — | — | — | — | — | 缺 dev128 源 |")
            continue
        causes = "；".join(f"{name}×{count}" for name, count in
                          sorted(comparison["group_loss_causes"].items(), key=lambda item: -item[1])) or "无"
        lines.append(f"| {group} | {comparison['base_correct']} | {comparison['group_correct']} | "
                     f"{len(comparison['gains'])}/{len(comparison['losses'])}/{comparison['ties']} | "
                     f"{comparison['base_calc_correct']}/64 | {comparison['group_calc_correct']}/64 | "
                     f"{comparison['calc_gains']}/{comparison['calc_losses']} | {short(causes, 90)} |")
    for group, comparison in dev_comparisons.items():
        if comparison is None:
            continue
        lines.append("")
        lines.append(f"### {group} 实例（优先算术/数值）")
        lines.extend(example_lines(comparison, group))
    lines.append("")
    lines.append("## 6. 缺失与重跑")
    lines.append("")
    missing_text = "；".join(f"{group}: {','.join(tags)}" for group, tags in missing.items() if tags)
    lines.append("- full 缺失：" + (missing_text or "无"))
    if invalid_completed:
        lines.append("- **已完成但被判无效**：" + "、".join(invalid_completed) + "（脚本非零退出，需排查）")
    if baseline_errors or any(item.get("stat") is None for split in SPLITS for item in stats[split].values()):
        lines.append("- 当前统计中缺源行保留为 `缺A源/缺B源/缺C源`，不影响后续重跑；完成后再运行本脚本即可补齐。")
    lines.append("- 刷新命令：`cd /data/models2/mlm-post && source scripts/env.sh && python scripts/v4_paired.py`。")
    lines.append("")
    payload = {
        "schema": "chartqa-v4-paired-1",
        "generated_at": now(),
        "baseline_errors": baseline_errors,
        "stats": stats,
        "missing": missing,
        "invalid_completed": invalid_completed,
    }
    return "\n".join(lines) + "\n", payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChartQA V4 paired acceptance report (read-only, no GPU)")
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    text, payload = build(root)
    target = root / "experiments/v4/paired.md"
    atomic_write(target, text)
    ready = {split: sum(1 for item in payload["stats"][split].values() if item.get("stat") is not None)
             for split in SPLITS}
    print(f"paired report written: {target}")
    print("available comparisons:", ready, "missing:", {k: v for k, v in payload["missing"].items() if v})
    invalid = payload.get("invalid_completed") or []
    if invalid:
        print("ERROR: completed evaluations judged invalid:", ", ".join(invalid))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
