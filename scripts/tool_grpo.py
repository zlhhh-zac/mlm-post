"""Train or evaluate the H3-based tool policy with isolated launches."""
import argparse
import os
from pathlib import Path
import sys

from chartqa.infrastructure.artifacts import read_json, read_jsonl, require, sha, write_json, write_jsonl
from chartqa.infrastructure.runtime import ROOT, directory, environment, launch, resolve
from chartqa.tools.router import question_text


def evaluate(dest, cfg):
    import torch
    from chartqa.training.grpo.tool_policy import Policy, eligible, observe, prompt, canonical
    from chartqa.evaluate import score
    from chartqa.evaluation.statistics import compare
    from replay_v3_baseline import ordered
    exp = cfg["experiment"]
    d = Path(exp["directory"])
    runs = read_json(d / "verified_runs.json")
    runs["H3-dev"] = (d / "H3-dev.log").read_text().strip()
    runs["H3-val"] = read_json(d / "validation.json")["run"]
    adapter = Path(exp["adapter"])
    policy = Policy(cfg["model"]["base"], adapter, False)
    reports = {}
    with torch.no_grad():
        for name in exp["splits"]:
            run = Path(runs["H3-" + name])
            split = "A" if name == "val" else name
            ds = read_json(run / "config.json")["dataset"]
            data = ds["splits"][split]
            inputs = read_jsonl(ROOT / data["inputs"])
            ids = [r["sample_id"] for r in inputs]
            raw = ordered(run / "predictions.jsonl", ids)
            chosen = [i for i, r in enumerate(raw) if eligible(r["completion"])]
            records = [dict(r, called=False, accepted=False) for r in raw]
            for start in range(0, len(chosen), 16):
                batch = chosen[start:start+16]
                first = [(question_text(inputs[i]["messages"][0]["content"]), raw[i]["completion"]) for i in batch]
                if exp["neutral"]:
                    first = [(canonical(q), text) for q, text in first]
                probs = policy.logp([prompt(q, text) for q, text in first]).exp()[:, 1].tolist()
                pending = []
                for i, p, (q, text) in zip(batch, probs, first, strict=True):
                    records[i]["call_prob"] = p
                    if p >= .5:
                        obs, result = observe(q, text)
                        records[i].update(called=True, observation=obs)
                        pending.append((i, prompt(q, text, obs), result))
                if pending:
                    p2 = policy.logp([x[1] for x in pending]).exp()[:, 1].tolist()
                    for (i, _, result), p in zip(pending, p2, strict=True):
                        records[i].update(accept_prob=p, accepted=p >= .5)
                        if p >= .5:
                            records[i]["completion"] = result
            write_jsonl(dest / (name + ".jsonl"), records)
            gold = ordered(ROOT / data["gold"], ids)
            rows, metrics = score(split, data, gold, records, ds["grading"])
            report = dict(count=len(ids), eligible=len(chosen), calls=sum(r["called"] for r in records),
                          accepted=sum(r["accepted"] for r in records), adapter=sha(adapter / "adapter_model.safetensors"))
            if split == "dev":
                report.update(metrics)
                from collections import defaultdict
                pairs = defaultdict(list)
                for g, r in zip(gold, rows, strict=True):
                    pairs[g["pair_id"]].append(r["grade"]["answer"])
                require(len(pairs) == 300 and all(len(p) == 2 for p in pairs.values()), "dev pairs")
                report["pair_accuracy"] = sum(all(p) for p in pairs.values()) / len(pairs)
            else:
                for view in ("raw", "calculator"):
                    before = ordered(run / (view + ".jsonl"), ids)
                    stats = compare(before, rows, split, dict(seed=42, repeats=2000))
                    primary = stats["overall"]["pair_accuracy"] if split == "B" else stats["official_score"]
                    report[view] = {k: primary[k] for k in ("before", "after", "delta", "ci95")}
            reports[name] = report
            print(name, report, flush=True)
            write_json(dest / "policy_metrics.json", reports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--no-pair", action="store_true")
    parser.add_argument("--neutral", action="store_true")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--evaluate", type=str)
    parser.add_argument("--splits", nargs="+", default=["dev"], choices=["dev", "val", "A", "B", "C"])
    args = parser.parse_args()
    d = args.directory.resolve()
    cfg = resolve("configs/experiments/reproduced.yaml")
    training = not args.evaluate
    adapter = ROOT / cfg["model"]["adapters"]["H3"] if args.evaluate in (None, "H3") else Path(args.evaluate).resolve()
    require((adapter / "adapter_model.safetensors").is_file(), "missing adapter")
    cfg["experiment"] = dict(directory=str(d), gpus=1, min_free_mib=26000, min_disk_mib=1200,
                             seed=args.seed, steps=args.steps, lr=args.lr, paired=not args.no_pair,
                             dynamic=not args.uniform, adapter=str(adapter), splits=args.splits,
                             neutral=args.neutral, screen=args.screen,
                             drafts=(d / "prepare.log").read_text().splitlines()[0], train=training)
    cfg["training"] = dict(group_size=8, batch_groups=4, temperature=3.0 if training else 1.5, beta=.04, clip=.2,
                           policy_sha256=sha(ROOT / "src/chartqa/training/grpo/tool_policy.py"),
                           launcher_sha256=sha(Path(__file__)))
    dest = directory("tool_grpo" if training else "tool_eval")
    env = environment(cfg["model"])
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    if training:
        draft = Path(cfg["experiment"]["drafts"])
        require(read_json(draft / "result.json")["exit_code"] == 0, "drafts incomplete")
    launch(cfg, [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(dest)], ROOT, env, dest)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        dest = Path(sys.argv[2])
        cfg = read_json(dest / "config.json")
        if cfg["experiment"]["train"]:
            from chartqa.training.grpo.tool_policy import train
            train(dest, cfg)
        else:
            evaluate(dest, cfg)
    else:
        main()
