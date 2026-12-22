"""Audit constrained action trajectories and compare gated and ungated deployment."""
from collections import Counter
from pathlib import Path
import sys
from statistics import mean

from chartqa.evaluate import score
from chartqa.evaluation.statistics import compare
from chartqa.infrastructure.artifacts import read_json, read_jsonl, require, sha, write_json
from chartqa.infrastructure.runtime import ROOT
from chartqa.tools.adaptive import adaptive_outcome
from chartqa.tools.router import question_text
from replay_v3_baseline import ordered


def location(d, key):
    path = Path((d / (key + ".log")).read_text().splitlines()[0])
    require(read_json(path / "result.json")["exit_code"] == 0, key)
    return path


def training(run):
    info = read_json(run / "training.json")
    exp = read_json(run / "config.json")["experiment"]
    rows = read_jsonl(run / "online.jsonl")
    require(info["adapter"] == sha(run / "checkpoint-50/adapter_model.safetensors"), "adapter")
    require(len(rows) == info["attempts"] and [r["step"] for r in rows if r["update"]] == list(range(1, 51)), "updates")
    counts = Counter()
    for attempt in rows:
        require(len(attempt["groups"]) == 4, "batch")
        for g in attempt["groups"]:
            counts["groups"] += 1
            counts["zero"] += g["zero"]
            counts["pairs"] += g["pair"]
            counts["preserving"] += g["pair"] and not g["changed"]
            for r in g["rows"]:
                require(len(r["call"]) == len(r["accept"]) == 8, "trajectory coverage")
                require(all(b <= a for a, b in zip(r["call"], r["accept"])), "accept without observation")
                require(bool(sum(r["call"])) == (r["observation"] is not None), "observation")
                counts["trajectories"] += 8
                counts["calls"] += sum(r["call"])
                counts["accepted"] += sum(r["accept"])
            for i, recorded in enumerate(g["rewards"]):
                answers = [r["tool"] if r["accept"][i] else r["direct"] for r in g["rows"]]
                expected = mean(answers) + .5 * int(g["pair"] and exp["paired"] and all(answers))
                require(recorded == expected, "reward mismatch")
    return dict(run=str(run), **info, **counts, seed=exp["seed"], zero_rate=counts["zero"]/counts["groups"])


def evaluate(d, key, out):
    run = location(d, key + "Eval")
    info = training(location(d, key))
    metrics = read_json(run / "policy_metrics.json")
    require(all(m["adapter"] == info["adapter"] for m in metrics.values()), "policy binding")
    runs = read_json(d / "verified_runs.json")
    runs["H3-val"] = read_json(d / "validation.json")["run"]
    for name in ("A", "B", "C", "val"):
        split = "A" if name == "val" else name
        src = Path(runs["H3-" + name])
        ds = read_json(src / "config.json")["dataset"]
        data = ds["splits"][split]
        inputs = read_jsonl(ROOT / data["inputs"])
        ids = [x["sample_id"] for x in inputs]
        raw = ordered(src / "predictions.jsonl", ids)
        learned = ordered(run / (name + ".jsonl"), ids)
        guarded = []
        for x, a, b in zip(inputs, raw, learned, strict=True):
            tool = adaptive_outcome(a["completion"], question_text(x["messages"][0]["content"]))
            # Route first, then require both learned actions before accepting.
            if tool["called"] and b["accepted"]:
                require(b["completion"] == tool["completion"], "executor mismatch")
                guarded.append(b)
            else:
                guarded.append(a)
        gold = ordered(ROOT / data["gold"], ids)
        rows, _ = score(split, data, gold, guarded, ds["grading"])
        stats = compare(ordered(src / "raw.jsonl", ids), rows, split, dict(seed=42, repeats=2000))
        metric = stats["overall"]["pair_accuracy"] if split == "B" else stats["official_score"]
        metrics[name]["guarded"] = {k: metric[k] for k in ("before", "after", "delta", "ci95")}
    out[key] = dict(train=info, evaluation=str(run), metrics=metrics)
    print(key, round(info["zero_rate"], 4), [(s, round(metrics[s]["raw"]["after"], 5),
          round(metrics[s]["guarded"]["after"], 5)) for s in ("A", "B", "C", "val")], flush=True)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    out = {}
    for key in sys.argv[2:]:
        evaluate(d, key, out)
    write_json(d / "tool_comparison.json", out)
