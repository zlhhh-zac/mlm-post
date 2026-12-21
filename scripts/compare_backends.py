"""Compare warmed, same-device runs without counting empty answers as matches."""
import argparse
from pathlib import Path

from chartqa.infrastructure.artifacts import read_json, read_jsonl, require
from chartqa.tools.router import parsed


def compare(left, right):
    for run in (left, right):
        require(read_json(run / "result.json")["exit_code"] == 0, "Run did not exit cleanly")
    a, b = (read_json(d / "config.json") for d in (left, right))
    require([x["training"].pop("backend") for x in (a, b)] == ["transformers", "vllm"], "Backend order")
    require(a == b, "Configuration differs")
    require(read_json(left / "launch.json")["gpu"] == read_json(right / "launch.json")["gpu"], "GPU differs")
    x, y = [read_json(d / "performance.json") for d in (left, right)]
    for key in ("adapter_sha256", "inputs_sha256", "requests"):
        require(x[key] == y[key], "Mismatched " + key)
    lrows, rrows = [read_jsonl(d / "predictions.jsonl") for d in (left, right)]
    require(len(lrows) == len(rrows) == x["requests"] >= 100, "Need at least 100 requests")
    mismatches = []
    for i, (l, r) in enumerate(zip(lrows, rrows, strict=True)):
        require(l["sample_id"] == r["sample_id"], "Request mismatch")
        require(l["tokens"]["prompt"] == r["tokens"]["prompt"], "Prompt length mismatch")
        first, second = [parsed(row["completion"])["answer"].strip() for row in (l, r)]
        if i < 32 and (not first or first != second):
            mismatches.append(l["sample_id"])
    return dict(matches=32-len(mismatches), rate=1-len(mismatches)/32, mismatches=mismatches,
                peak_mib=[read_json(d / "gpu.json")["process_group_peak_mib"] for d in (left, right)],
                requests_per_second=[x["requests_per_second"], y["requests_per_second"]],
                speedup=y["requests_per_second"]/x["requests_per_second"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("transformers", type=Path)
    parser.add_argument("vllm", type=Path)
    args = parser.parse_args()
    result = compare(args.transformers, args.vllm)
    print(result)
    require(result["rate"] >= .95, "Answer agreement below threshold")
