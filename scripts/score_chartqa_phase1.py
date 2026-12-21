"""Score the formal E0–E3 predictions with the fixed project evaluators."""

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chartqa.data.chart_records import file_hash, read_jsonl
from chartqa.evaluation.chart_benchmarks import chartqapro_predictions, official_correct, score_chartqa
from chartqa.evaluation.chart_metrics import answer_text, read_predictions, score_pairs


SPLITS = {"test-a": 2500, "test-b": 1600, "test-c": 1948}
CHARTQAPRO_SCORER_SHA256 = "fe21d33f076a394765935b6231c2b918c321d4d197d618374ab2ab6b2cc96a71"


def write_report(path, report):
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Existing report differs: {path}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(payload)


def predictions_for(dest, split, inputs):
    files = sorted((dest / "predictions").glob(f"{split}-shard-*.jsonl"))
    fixture = read_jsonl(inputs)
    replies, run = read_predictions(files, fixture, inputs)
    if run is None or len(fixture) != SPLITS[split] or len(files) != run["shards"]:
        raise ValueError(f"Missing provenance or unexpected dataset/shard count for {split}")
    shards = set()
    recorded = []
    for path in files:
        header, *rows = read_jsonl(path)
        shard = header["shard"]
        if (shard in shards or not 0 <= shard < run["shards"]
                or [row["sample_id"] for row in rows] != [r["sample_id"] for r in fixture[shard::run["shards"]]]):
            raise ValueError(f"Unexpected prediction order/coverage in {path}")
        if any(row["parsed_answer"] != answer_text(row["completion"]) for row in rows):
            raise ValueError(f"Parsed answers diverged from the project parser in {path}")
        shards.add(shard)
        recorded.extend(rows)
    return files, replies, run, recorded


def performance(dest, split, rows):
    attempts = []
    for logdir in sorted((dest / "logs").glob("eval-*")):
        log = logdir / "timing.tsv"
        if not log.exists():
            continue
        timestamps = {status: float(stamp) for name, stamp, status in
                      (line.split("\t") for line in log.read_text().splitlines()) if name == split}
        if "start" not in timestamps:
            continue
        status = next((value for value in ("exit-0", "exit-1") if value in timestamps), None)
        workers, errors = [], []
        for worker in sorted(logdir.glob(f"{split}-shard-*.log")):
            log_text = worker.read_text(encoding="utf-8", errors="replace")
            errors.extend(json.loads(line) for line in log_text.splitlines()
                          if line.startswith('{"failed_batch_sample_ids"'))
            _, marker, footer = log_text.rpartition("\n{")
            if marker:
                try:
                    result = json.loads("{" + footer)
                except json.JSONDecodeError:
                    continue
                workers.append({"log": str(worker), **result})
        attempts.append({"log_dir": str(logdir), "status": status, "workers": workers, "batch_errors": errors,
                         "wall_seconds": timestamps[status] - timestamps["start"] if status else None})

    if not attempts or attempts[-1]["status"] != "exit-0":
        raise ValueError(f"Inference did not record a successful final exit for {split}")
    finished = [attempt for attempt in attempts if attempt["wall_seconds"] is not None]
    wall = sum(attempt["wall_seconds"] for attempt in finished)
    workers = [worker for attempt in attempts for worker in attempt["workers"]]
    generated = sum(row["completion_tokens"] for row in rows)
    return {
        "rows": len(rows), "recorded_wall_seconds": wall,
        "samples_per_wall_second": len(rows) / wall, "generated_tokens": generated,
        "generated_tokens_per_wall_second": generated / wall,
        "peak_worker_cuda_allocated_bytes": max((w.get("peak_cuda_allocated_bytes", 0) for w in workers), default=0),
        "peak_worker_cuda_reserved_bytes": max((w.get("peak_cuda_reserved_bytes", 0) for w in workers), default=0),
        "empty_answer_ids": sorted(row["sample_id"] for row in rows if not row["parsed_answer"]),
        "length_capped_ids": sorted(row["sample_id"] for row in rows if row["finish_reason"] == "length"),
        "finish_reasons": dict(Counter(row["finish_reason"] or "unknown" for row in rows)),
        "attempts": attempts,
    }


def gpu_stats(dest):
    by_gpu = {}
    for path in sorted((dest / "logs").glob("eval-*/gpu.csv")):
        with path.open(newline="") as csv_file:
            for _, index, _, used, free, utilization in csv.reader(csv_file, skipinitialspace=True):
                by_gpu.setdefault(index, []).append((int(used), int(free), int(utilization)))
    return {index: {"samples": len(samples), "peak_device_used_mib": max(row[0] for row in samples),
                    "minimum_device_free_mib": min(row[1] for row in samples),
                    "mean_device_utilization_pct": statistics.mean(row[2] for row in samples)}
            for index, samples in by_gpu.items()}


def score(project, dest):
    formal = project / "data/chartqa-cf-formal"
    benchmarks = project / "data/chartqa-benchmarks"
    a, c = benchmarks / "chartqa", benchmarks / "chartqapro"
    folders = {"test-a": a, "test-b": formal, "test-c": c}
    files, replies, runs, perf = {}, {}, {}, {}
    for split, folder in folders.items():
        inputs = folder / ("test_inputs.jsonl" if split == "test-b" else "inputs.jsonl")
        files[split], replies[split], runs[split], rows = predictions_for(dest, split, inputs)
        perf[split] = performance(dest, split, rows)
    signatures = [{key: value for key, value in run.items() if key != "inputs_sha256"} for run in runs.values()]
    if signatures.count(signatures[0]) != len(SPLITS):
        raise ValueError("Benchmarks used different decode settings or weights")

    a_scores = score_chartqa(a, files["test-a"])
    a_scores["samples"] = [
        {"sample_id": row["sample_id"], "subset": row["subset"], "gold": row["answer"],
         "prediction": (prediction := answer_text(replies["test-a"][row["sample_id"]])),
         "correct": official_correct(row["answer"], prediction)}
        for row in read_jsonl(a / "cases.jsonl")
    ]
    b_scores = score_pairs(formal, files["test-b"])

    author_path = project / "upstream/ChartQAPro/evaluate_predictions.py"
    if file_hash(author_path) != CHARTQAPRO_SCORER_SHA256:
        raise ValueError("ChartQAPro scorer differs from the fixed author script")
    sys.path.insert(0, str(author_path.parent))
    from evaluate_predictions import evaluate_predictions_chartqapro

    c_predictions = chartqapro_predictions(c, files["test-c"])
    c_scores = {
        "run": runs["test-c"], "author_scorer_sha256": CHARTQAPRO_SCORER_SHA256,
        "scores": evaluate_predictions_chartqapro(c_predictions),
        "question_type_counts": dict(Counter(row["Question Type"] for row in c_predictions)),
        "samples": [
            {"sample_id": row["sample_id"], "question_type": item["Question Type"], "gold": item["Answer"][-1],
             "prediction": item["prediction"], "score": evaluate_predictions_chartqapro([item])["Overall"]}
            for row, item in zip(read_jsonl(c / "cases.jsonl"), c_predictions, strict=True)
        ],
    }
    metrics = dest / "metrics"
    metrics.mkdir(exist_ok=True)
    write_report(metrics / "test-a.json", a_scores)
    write_report(metrics / "test-b.json", b_scores)
    write_report(metrics / "test-c.json", c_scores)
    write_report(metrics / "test-c-author-format.json", c_predictions)
    write_report(metrics / "inference-runtime.json", {"splits": perf, "device_samples": gpu_stats(dest)})
    summary = {"status": "completed", "policy": signatures[0],
               "test_a": {"overall": a_scores["overall"], **a_scores["subsets"]},
               "test_b": b_scores["metrics"], "test_c": c_scores["scores"]}
    write_report(metrics / "evaluation-summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("experiment_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.project.resolve(), args.experiment_directory.resolve()), indent=2))
