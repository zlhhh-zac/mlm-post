import argparse
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

from chartqa.evaluation.scoring import fresh_rows, open_author, public_grade
from chartqa.evaluation.statistics import compare
from chartqa.inference import create
from chartqa.infrastructure.artifacts import by_id, read_json, read_jsonl, require, sha, write_json, write_jsonl
from chartqa.infrastructure.runtime import ROOT, directory, environment, launch, resolve
from chartqa.models.registry import adapter_path
from chartqa.rewards.reward_v2 import grade_row
from chartqa.tools.router import question_text, tool_outcome


def score(split, data, gold, records, grading):
    if split in ("A", "C"):
        pixels = {r["image"]: r["pixel_sha256"] for r in read_jsonl(ROOT / data["images"])}
        official = open_author({"grading": grading}) if split == "C" else None
        return public_grade(split, gold, records, pixels, official, set())
    if split == "B":
        pairs = {r["pair_id"]: dict(operation=r["operation"], scope=r["intervention_scope"],
                                    effect=r["answer_changed"]) for r in gold}
        rows = fresh_rows(gold, records, pairs)
    else:
        rows = [dict(row, grade=grade_row(g, row["completion"])) for g, row in zip(gold, records, strict=True)]
    metrics = {"answer_accuracy": mean(int(r["grade"]["answer"]) for r in rows)}
    if split == "B":
        metrics["pair_accuracy"] = mean(int(r["pair_correct"]) for r in rows)
    return rows, metrics


def run(dest):
    config = read_json(dest / "config.json")
    exp, decode = config["experiment"], config["training"]
    split = exp["split"]
    data = config["dataset"]["splits"][split]
    inputs = read_jsonl(ROOT / data["inputs"])[:exp.get("limit")]
    require(bool(inputs), "Empty evaluation")
    require(split != "B" or len(inputs) % 2 == 0, "Test B requires complete pairs")
    adapter = adapter_path(config, exp["adapter"])
    for row in inputs:
        require(set(row) == {"sample_id", "messages", "images"} and len(row["images"]) == len(row["messages"]) == 1
                and row["messages"][0]["role"] == "user", "Expected one image and one gold-free prompt")
        root = (ROOT / data["root"]).resolve()
        image = (root / row["images"][0]).resolve()
        require(image.is_relative_to(root) and image.is_file(), "Invalid evaluation image")
        row["images"] = [str(image)]
    backend = create(config)
    backend.generate(inputs[:1], adapter)
    start = perf_counter()
    raw = []
    size = decode["batch_size"]
    for i in range(0, len(inputs), size):
        batch = inputs[i:i+size]
        for row, answer in zip(batch, backend.generate(batch, adapter), strict=True):
            raw.append(dict(sample_id=row["sample_id"], **answer))
    elapsed = perf_counter() - start
    write_jsonl(dest / "predictions.jsonl", raw)
    write_json(dest / "performance.json", dict(requests=len(raw), seconds=elapsed, requests_per_second=len(raw)/elapsed,
               tokens_per_second=sum(x["tokens"]["completion"] for x in raw)/elapsed,
               adapter_sha256=sha(adapter / "adapter_model.safetensors"), inputs_sha256=sha(ROOT / data["inputs"])))
    corrected = [dict(r, **tool_outcome(r["completion"], question_text(x["messages"][0]["content"])))
                 for r, x in zip(raw, inputs, strict=True)]
    index = by_id(read_jsonl(ROOT / data["gold"]), "sample_id")
    gold = [index[r["sample_id"]] for r in inputs]
    report, views = {}, []
    for name, records in (("raw", raw), ("calculator", corrected)):
        rows, report[name] = score(split, data, gold, records, config["dataset"]["grading"])
        views.append(rows)
        write_jsonl(dest / (name + ".jsonl"), rows)
    if split != "dev":
        report["paired"] = compare(*views, split, dict(seed=42, repeats=1000))
    write_json(dest / "metrics.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", choices=["transformers", "vllm", "openai"])
    parser.add_argument("--adapter")
    parser.add_argument("--split", choices=["dev", "A", "B", "C"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = resolve(args.config)
    exp = cfg["experiment"]
    if args.backend:
        cfg["training"]["backend"] = args.backend
    if args.adapter:
        exp["adapter"] = args.adapter
    if args.split:
        exp["split"] = args.split
        exp["limit"] = None
    if args.limit is not None:
        require(args.limit > 0, "Limit must be positive")
        exp["limit"] = args.limit
    if not args.execute:
        print(cfg)
        return
    dest = directory(cfg["training"]["backend"])
    env = environment(cfg["model"])
    env["SWIFT_MEDIA_ALLOWED_DIRS"] = str(ROOT / cfg["dataset"]["splits"][exp["split"]]["root"])
    launch(cfg, [sys.executable, "-m", "chartqa.evaluate", "--worker", str(dest)], ROOT, env, dest)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run(Path(sys.argv[2]))
    else:
        main()
