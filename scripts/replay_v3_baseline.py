"""Check V3 scoring and T1 against every archived V2 H3/GRPO prediction."""
import sys
from pathlib import Path

from chartqa.evaluate import score
from chartqa.infrastructure.artifacts import by_id, read_jsonl, require, write_json
from chartqa.infrastructure.runtime import ROOT, resolve
from chartqa.tools.router import question_text, tool_outcome

ARCHIVE = ROOT / "experiments/chartqa-v2-phase7-20261205-203455/final_predictions"
SIZES = {"A": 2500, "B": 1600, "C": 1948}


def ordered(path, ids):
    rows = by_id(read_jsonl(path), "sample_id")
    require(rows.keys() == set(ids) and len(rows) == len(ids), str(path))
    return [rows[k] for k in ids]


def replay(dest):
    cfg = resolve(ROOT / "configs/experiments/evaluation.yaml")["dataset"]
    results = {}
    for split, size in SIZES.items():
        data = cfg["splits"][split]
        inputs = read_jsonl(ROOT / data["inputs"])
        ids = [x["sample_id"] for x in inputs]
        require(len(set(ids)) == len(ids) == size, split)
        gold = ordered(ROOT / data["gold"], ids)
        for base, tool in (("M5", "M7"), ("M6", "M8")):
            raw = ordered(ARCHIVE / base / split / "raw.jsonl", ids)
            corrected = [dict(r, **tool_outcome(r["completion"], question_text(x["messages"][0]["content"])))
                         for r, x in zip(raw, inputs, strict=True)]
            for model, records in ((base, raw), (tool, corrected)):
                expected = ordered(ARCHIVE / model / split / "graded.jsonl", ids)
                actual, _ = score(split, data, gold, records, cfg["grading"])
                keys = (["grade", "pair_correct", "pair_id", "family_id"] if split == "B"
                        else ["official_score", "image_cluster"])
                diffs = {key: [a["sample_id"] for a, b in zip(actual, expected, strict=True)
                               if a[key] != b[key]] for key in ["sample_id", "completion", *keys]}
                results[model + split] = dict(rows=len(actual), differences=diffs)
                print(model, split, len(actual), {k: len(v) for k, v in diffs.items()}, flush=True)
    write_json(dest, results)
    require(not any(any(v["differences"].values()) for v in results.values()), "Historical replay drift")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
