"""Freeze multimodal drafts for the tool policy. Training uses only train sources."""
import json
from pathlib import Path
import random
import re
import sys
from zipfile import ZipFile

from chartqa.data.chart_records import PROMPT
from chartqa.infrastructure.artifacts import read_jsonl, require, sha, write_jsonl, write_json
from chartqa.infrastructure.runtime import ROOT, directory, environment, launch, resolve


def main():
    cfg = resolve("configs/experiments/reproduced.yaml")
    dest = directory("agent_train")
    dest.parent.mkdir(exist_ok=True)
    bundle = dest.with_name(dest.name + "_data")
    bundle.mkdir()
    root = ROOT / "data/chartqa-cf-v2/data"
    rng = random.Random(42)
    protected = set()
    for split in ("dev_master", "test_b_fresh_master"):
        for row in read_jsonl(root / (split + ".jsonl")):
            protected.update((row["family_id"], row["source_group_id"], row["source_chart_id"]))
    rows = read_jsonl(root / "sft_master.jsonl")
    originals = {r["pair_id"]: r for r in rows if r["pair_id"] and r["variant_type"] == "original"}
    pool = [r for r in rows if r["variant_type"] == "counterfactual"]
    rng.shuffle(pool)
    selected = []
    for op in ("growth", "share", "mean", "sum", "total_gap", "above_mean", "subtract", "top_gap"):
        for changed, count in ((True, 24), (False, 8)):
            part = [r for r in pool if r["operation"] == op and r["answer_changed"] == changed][:count]
            require(len(part) == count, op)
            for r in part:
                x = originals[r["pair_id"]]
                require(x["question"] == r["question"], "question mismatch")
                selected.extend([x, r])
    inputs, labels = [], []
    for r in selected:
        require(r["split"] == "train" and not protected.intersection(
            (r["source_group_id"], r["family_id"], r["source_chart_id"])), "train overlap")
        name = r["sample_id"] + ".png"
        (bundle / name).hardlink_to(root / r["image"])
        inputs.append(dict(sample_id=r["sample_id"], images=[name],
                           messages=[dict(role="user", content=f"<image>\n{r['question']}\n{PROMPT}")]))
        labels.append(r)
    excluded = {r["sha256"] for k in "ABC" for r in read_jsonl(ROOT / cfg["dataset"]["splits"][k]["images"])}
    excluded.update(r["sha256"] for r in read_jsonl(ROOT / "experiments/v3/reproduction-uSvXwdsg/chartqa-val/images.jsonl"))
    with ZipFile(ROOT / "data/chartqa-source/ChartQA Dataset.zip") as z:
        public = json.loads(z.read("ChartQA Dataset/train/train_human.json"))
        rng.shuffle(public)
        for r in public:
            q = r["query"]
            if not re.search(r"sum|difference|average|total|more|less|greater|ratio|percent|combined|mean|add ", q, re.I):
                continue
            name = r["imgname"]
            require(Path(name).name == name, "path")
            sid = f"natural_{len(labels)}"
            path = bundle / (sid + ".png")
            path.write_bytes(z.read("ChartQA Dataset/train/png/" + name))
            if sha(path) in excluded:
                continue
            content = (f"<image>\n{q}\nIn the <answer> tag, give only a short answer. "
                       f"Write a percentage as the number without the percent sign.\n{PROMPT}")
            inputs.append(dict(sample_id=sid, images=[path.name], messages=[dict(role="user", content=content)]))
            labels.append(dict(sample_id=sid, answer=r["label"], question=q, pair_id=None, source=name))
            if len(labels) == 1024:
                break
    require(len(labels) == 1024, "train size")
    write_jsonl(bundle / "inputs.jsonl", inputs)
    write_jsonl(bundle / "labels.jsonl", labels)
    cfg["experiment"].update(split="dev", limit=None)
    cfg["dataset"]["splits"]["dev"] = dict(root=str(bundle), inputs=str(bundle / "inputs.jsonl"))
    write_json(bundle / "manifest.json", dict(drafts=str(dest), labels=sha(bundle / "labels.jsonl"),
                                              inputs=sha(bundle / "inputs.jsonl")))
    env = environment(cfg["model"])
    env["SWIFT_MEDIA_ALLOWED_DIRS"] = str(bundle)
    launch(cfg, [sys.executable, str(Path(__file__).resolve()), str(dest)], ROOT, env, dest)


def generate(dest):
    from chartqa.infrastructure.artifacts import read_json
    from chartqa.inference import create
    from chartqa.models.registry import adapter_path
    cfg = read_json(dest / "config.json")
    data = cfg["dataset"]["splits"]["dev"]
    rows = read_jsonl(data["inputs"])
    for r in rows:
        r["images"] = [str(Path(data["root"]) / r["images"][0])]
    engine = create(cfg)
    adapter = adapter_path(cfg, "H3")
    with (dest / "predictions.jsonl").open("x") as f:
        for i in range(0, len(rows), 16):
            batch = rows[i:i+16]
            for r, answer in zip(batch, engine.generate(batch, adapter), strict=True):
                print(json.dumps(dict(sample_id=r["sample_id"], **answer)), file=f)
            f.flush()
    write_json(dest / "drafts.json", dict(adapter=sha(adapter / "adapter_model.safetensors"),
                                          predictions=sha(dest / "predictions.jsonl")))


if __name__ == "__main__":
    main() if len(sys.argv) == 1 else generate(Path(sys.argv[1]))
