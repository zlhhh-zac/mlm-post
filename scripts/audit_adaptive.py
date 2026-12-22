"""Replay without regeneration. Routing reads only the prompt and model text."""
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from chartqa.evaluate import score
from chartqa.evaluation.statistics import compare
from chartqa.infrastructure.artifacts import read_json, read_jsonl, require, write_json, write_jsonl, sha
from chartqa.infrastructure.runtime import ROOT, resolve
from chartqa.tools.adaptive import adaptive_outcome
from chartqa.tools.router import question_text
from replay_v3_baseline import ordered


def audit(run, split, path, router=adaptive_outcome):
    cfg = read_json(run / "config.json")["dataset"]
    data = cfg["splits"][split]
    inputs = read_jsonl(ROOT / data["inputs"])
    ids = [x["sample_id"] for x in inputs]
    require(read_json(run / "result.json")["exit_code"] == 0, str(run))
    predictions = ordered(run / "predictions.jsonl", ids)
    decisions = [dict(r, **router(r["completion"], question_text(x["messages"][0]["content"])))
                 for r, x in zip(predictions, inputs, strict=True)]
    write_jsonl(path, decisions)
    gold = ordered(ROOT / data["gold"], ids)
    raw, fixed = [ordered(run / (view + ".jsonl"), ids) for view in ("raw", "calculator")]
    rows, _ = score(split, data, gold, decisions, cfg["grading"])
    def value(r):
        return int(r["grade"]["answer"]) if split in ("B", "dev") else r["official_score"]
    counts = Counter()
    reasons = Counter()
    for a, b, c in zip(raw, fixed, rows, strict=True):
        require(a["sample_id"] == b["sample_id"] == c["sample_id"], "order")
        for mode, row in (("T1", b), ("adaptive", c)):
            change = value(row) - value(a)
            direction = "gain" if change > 0 else "loss" if change < 0 else "tie"
            counts[mode + "_" + direction] += 1
            if mode == "T1" and change:
                reasons[direction + "/" + c["decision"]] += 1
    report = dict(size=len(ids), calls=sum(x["called"] for x in decisions),
                  scores=[mean(map(value, v)) for v in (raw, fixed, rows)], counts=dict(counts),
                  reasons=dict(reasons), source=str(run), predictions_sha256=sha(run / "predictions.jsonl"))
    if split != "dev":
        for name, before in (("raw", raw), ("T1", fixed)):
            stats = compare(before, rows, split, dict(seed=42, repeats=2000))
            result = stats["overall"]["pair_accuracy"] if split == "B" else stats["official_score"]
            report[name] = {k: result[k] for k in ("before", "after", "delta", "ci95")}
    print(path.name, report, flush=True)
    return report


if __name__ == "__main__":
    d, out = map(Path, sys.argv[1:3])
    out.mkdir()
    runs = read_json(d / "verified_runs.json")
    if (d / "H3-dev.log").exists():
        runs["H3-dev"] = (d / "H3-dev.log").read_text().strip()
    reports = {"router_sha256": sha(ROOT / "src/chartqa/tools/adaptive.py")}
    router = adaptive_outcome
    if "--verify-order" in sys.argv:
        from chartqa.tools.verify_order import verified_outcome
        router = verified_outcome
        reports["verifier_sha256"] = sha(ROOT / "src/chartqa/tools/verify_order.py")
        runs["val-A"] = read_json(d / "validation.json")["run"]
    for k, run in runs.items():
        if "-" in k:
            reports[k] = audit(Path(run), k.split("-")[1], out / (k + ".jsonl"), router)
            write_json(out / "summary.json", reports)
