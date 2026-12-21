"""Read, write and export the unified question records."""

import hashlib
import json
from pathlib import Path


PROMPT = (
    "Return three tags in this order. In <evidence> give a JSON object with the chart labels as keys "
    "and the values used to answer as numbers. For charts with a legend, use category / series as the key. "
    "In <calculation> give the calculation and its result, or none when no arithmetic is needed. "
    "In <answer> give the final answer."
)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def evidence_text(evidence):
    return "{" + ", ".join(json.dumps(key, ensure_ascii=False) + ": " + value
                           for key, value in evidence.items()) + "}"


def evidence_dict(sample):
    return {cell["key"]: cell["value"] for cell in sample["evidence"]}


def assistant_output(sample):
    evidence = evidence_text(evidence_dict(sample))
    calculation = sample["calculation"] or "none"
    return f"<evidence>{evidence}</evidence>\n<calculation>{calculation}</calculation>\n<answer>{sample['answer']}</answer>"


def swift_input(sample):
    return {
        "messages": [{"role": "user", "content": f"<image>\n{sample['question']}\n{PROMPT}"}],
        "images": [sample["image"]],
    }


def sft_record(sample):
    entry = swift_input(sample)
    entry["messages"].append({"role": "assistant", "content": assistant_output(sample)})
    return entry


def grpo_record(sample):
    return {
        **swift_input(sample), "solution": sample["answer"], "answer_type": sample["answer_type"],
        "evidence": [{"key": item["key"], "value": item["value"]} for item in sample["evidence"]],
        "calculation": sample["calculation"], "operation": sample["operation"],
    }
