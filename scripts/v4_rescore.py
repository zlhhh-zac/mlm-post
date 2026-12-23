#!/usr/bin/env python3
"""ChartQA V4 scoring-only replay for a failed evaluation job (CPU only, no GPU).

The original chartqa.evaluate run generated all 1948 predictions and then died in
chartqa.tools.calculator.t1 while scoring one completion with two <calculation>
fields.  This tool reuses that untouched predictions.jsonl: it verifies ids,
counts, hashes and the trained adapter, then replays exactly the scoring section
of chartqa.evaluate.run (public_grade / fresh_rows / grade_row, the calculator
view and the paired comparison) into a NEW independent directory.  It never writes
into the source directory, never touches queue state and never generates tokens.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(condition, message):
    if not condition:
        raise SystemExit("rescore refused: " + message)


def optional_json(path, default=None):
    try:
        with open(path, encoding="utf8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("CHARTQA_ROOT", "/data/models2/mlm-post"))
    parser.add_argument("--job", default="E4.full.eval.C")
    parser.add_argument("--out", default="experiments/v4/E4/full/eval/C-rescore")
    options = parser.parse_args(argv)
    root = Path(options.root).resolve()
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))

    from chartqa.evaluate import score
    from chartqa.evaluation.statistics import compare
    from chartqa.infrastructure.artifacts import by_id, read_json, read_jsonl, write_json, write_jsonl
    from chartqa.tools.router import question_text, tool_outcome

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    exp, stage, kind, tag = options.job.split(".")
    check(kind == "eval", "only evaluation jobs can be replayed")
    state = read_json(root / "experiments/v4/state.json")
    jobs = state["jobs"]
    row = jobs.get(options.job, {})
    check(row.get("state") == "failed", "job %s is not failed: %r" % (options.job, row.get("state")))
    attempt = jobs["%s.%s" % (exp, stage)].get("attempt", 1)
    run_name = "run" if attempt <= 1 else "run.r%d" % attempt
    adapter = root / "experiments/v4" / exp / stage / run_name / "adapter"
    adapter_file = adapter / "adapter_model.safetensors"
    check(adapter_file.is_file(), "missing adapter %s" % adapter)
    adapter_sha = sha256(adapter_file)

    candidates = []
    for path in sorted((root / "experiments/v3").glob("transformers-*/config.json")):
        cfg = read_json(path)
        e = cfg.get("experiment", {})
        if (str(e.get("adapter")) == str(adapter) and e.get("split") == tag
                and e.get("limit") is None and (path.parent / "predictions.jsonl").is_file()):
            candidates.append(path.parent)
    check(len(candidates) == 1, "expected exactly one failed source dir, got %r" % candidates)
    source = candidates[0]
    result = optional_json(source / "result.json", {}) or {}
    check(result.get("exit_code") not in (0, None), "source evaluation did not fail: %r" % result)
    cfg = read_json(source / "config.json")
    performance = read_json(source / "performance.json")
    experiment = cfg["experiment"]
    split = experiment["split"]
    data = cfg["dataset"]["splits"][split]
    inputs = read_jsonl(root / data["inputs"])[:experiment.get("limit")]
    predictions = read_jsonl(source / "predictions.jsonl")
    check([r["sample_id"] for r in predictions] == [r["sample_id"] for r in inputs],
          "prediction ids/order differ from the official inputs")
    total = len(inputs)
    check(len(predictions) == performance["requests"] == total, "prediction count differs from performance.requests")
    check(performance["adapter_sha256"] == adapter_sha, "performance adapter hash differs from the trained adapter")
    check(performance["inputs_sha256"] == sha256(root / data["inputs"]), "performance inputs hash mismatch")
    predictions_sha = sha256(source / "predictions.jsonl")

    out = Path(options.out)
    if not out.is_absolute():
        out = root / out
    out = out.resolve()
    check(not out.exists(), "output directory already exists: %s" % out)
    out.mkdir(parents=True, exist_ok=False)
    for name in ("config.json", "performance.json", "predictions.jsonl"):
        shutil.copy2(source / name, out / name)

    raw = predictions
    score_started = time.time()
    corrected = [dict(r, **tool_outcome(r["completion"], question_text(x["messages"][0]["content"])))
                 for r, x in zip(raw, inputs, strict=True)]
    index = by_id(read_jsonl(root / data["gold"]), "sample_id")
    gold = [index[r["sample_id"]] for r in inputs]
    report, views = {}, []
    for name, records in (("raw", raw), ("calculator", corrected)):
        rows, report[name] = score(split, data, gold, records, cfg["dataset"]["grading"])
        views.append(rows)
        write_jsonl(out / (name + ".jsonl"), rows)
    report["paired"] = compare(*views, split, dict(seed=42, repeats=1000))
    write_json(out / "metrics.json", report)
    score_seconds = round(time.time() - score_started, 2)

    check(len(raw) == len(corrected) == len(inputs) == total, "row count changed")
    for name, view in (("raw", views[0]), ("calculator", views[1])):
        check(report[name]["overall"]["total"] == total, "%s overall total is not %d" % (name, total))
        check(len(view) == total, "%s row view is incomplete" % name)
    paired = report["paired"]
    check(paired["text_identical"]["rows"] == total, "paired text_identical rows mismatch")
    check(paired["official_score"]["denominator"] == total, "paired official denominator mismatch")
    for name in ("raw.jsonl", "calculator.jsonl"):
        with open(out / name, "rb") as handle:
            check(sum(1 for line in handle if line.strip()) == total, "%s line count mismatch" % name)

    code_files = ["src/chartqa/evaluate.py", "src/chartqa/tools/calculator.py", "src/chartqa/tools/router.py",
                  "src/chartqa/evaluation/scoring.py", "src/chartqa/evaluation/statistics.py",
                  "src/chartqa/rewards/reward_v2.py"]
    replay = dict(
        job=options.job, exp=exp, stage=stage, tag=tag, split=split, limit=experiment.get("limit"),
        adapter=str(adapter), adapter_sha256=adapter_sha, source=str(source.relative_to(root)),
        source_result=result, source_failed_exit=result.get("exit_code"), predictions_sha256=predictions_sha,
        predictions_rows=len(predictions), inputs=total, inputs_sha=str(root / data["inputs"]),
        inputs_sha256=performance["inputs_sha256"], gold=data["gold"],
        raw_accuracy=report["raw"]["overall"]["accuracy"],
        calculator_accuracy=report["calculator"]["overall"]["accuracy"],
        paired_official=dict(denominator=paired["official_score"]["denominator"],
                             clusters=paired["official_score"]["clusters"],
                             before=paired["official_score"]["before"], after=paired["official_score"]["after"],
                             delta=paired["official_score"]["delta"], ci95=paired["official_score"]["ci95"]),
        rows=total, metrics_sha256=sha256(out / "metrics.json"), score_seconds=score_seconds,
        started_at=started, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        command="python scripts/v4_rescore.py " + " ".join(sys.argv[1:]), python=sys.version.split()[0],
        code_sha256={name: sha256(root / name) for name in code_files},
        note="predictions were NOT regenerated; the calculator fix only affects completions whose <calculation> field is absent, empty or duplicated")
    write_json(out / "replay.json", replay)
    print(json.dumps({k: replay[k] for k in ("job", "rows", "raw_accuracy", "calculator_accuracy",
                                              "paired_official", "metrics_sha256", "score_seconds")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())