"""Fresh evaluation of the fixed router on ChartQA validation, using V3 decoding."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

from PIL import Image

from chartqa.data.chart_records import PROMPT
from chartqa.infrastructure.artifacts import read_json, read_jsonl, require, sha, write_json, write_jsonl
from chartqa.infrastructure.runtime import ROOT, directory, environment, launch, resolve
from audit_adaptive import audit


def prepare(d):
    cfg = resolve("configs/experiments/evaluation.yaml")
    dest = directory("validation")
    src = d / "chartqa-val"
    src.mkdir()
    cfg["experiment"].update(split="A", limit=None, adapter=str(Path(read_json(d / "verified_runs.json")["sft"])
                                                               / "checkpoints/checkpoint-750"))
    test = cfg["dataset"]["splits"]["A"]
    excluded = {r["sha256"] for r in read_jsonl(ROOT / test["images"])}
    for key in ("B", "C"):
        excluded.update(r["sha256"] for r in read_jsonl(ROOT / cfg["dataset"]["splits"][key]["images"]))
    cases, inputs, images = [], [], {}
    with zipfile.ZipFile(ROOT / "data/chartqa-source/ChartQA Dataset.zip") as archive:
        for subset in ("human", "augmented"):
            for i, row in enumerate(json.loads(archive.read(f"ChartQA Dataset/val/val_{subset}.json"))):
                name = row["imgname"]
                require(Path(name).name == name, "invalid image name")
                if name not in images:
                    data = archive.read("ChartQA Dataset/val/png/" + name)
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in excluded:
                        continue
                    with Image.open(io.BytesIO(data)) as image:
                        rgb = image.convert("RGB")
                        pixel = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    images[name] = dict(image=name, sha256=digest, pixel_sha256=pixel)
                    (src / name).write_bytes(data)
                sid = f"val_{subset}_{i}"
                q = row["query"]
                cases.append(dict(sample_id=sid, image=name, subset=subset, question=q, answer=row["label"]))
                content = (f"<image>\n{q}\nIn the <answer> tag, give only a short answer. "
                           f"Write a percentage as the number without the percent sign.\n{PROMPT}")
                inputs.append(dict(sample_id=sid, images=[name], messages=[dict(role="user", content=content)]))
    paths = {"root": str(src)}
    for k, rows in (("gold", cases), ("inputs", inputs), ("images", images.values())):
        path = src / (k + ".jsonl")
        write_jsonl(path, rows)
        paths[k] = str(path)
    cfg["dataset"]["splits"]["A"] = paths
    write_json(d / "validation.json", dict(run=str(dest), count=len(inputs), images=len(images),
                                           router=sha(ROOT / "src/chartqa/tools/adaptive.py")))
    env = environment(cfg["model"])
    env["SWIFT_MEDIA_ALLOWED_DIRS"] = str(src)
    if (d / "H3-dev.log").exists():
        dev = Path((d / "H3-dev.log").read_text().strip())
        if not (dev / "result.json").exists():
            from chartqa.infrastructure.runtime import devices
            reserved = read_json(dev / "launch.json")["gpu"]
            os.environ["CHARTQA_GPU"] = ",".join(uid for uid, _, _ in devices() if uid != reserved)
    launch(cfg, [sys.executable, "-m", "chartqa.evaluate", "--worker", str(dest)], ROOT, env, dest)


if __name__ == "__main__":
    d = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        prepare(d)
    else:
        lock = read_json(d / "validation.json")
        require(sha(ROOT / "src/chartqa/tools/adaptive.py") == lock["router"], "router changed")
        report = audit(Path(lock["run"]), "A", d / "val_decisions.jsonl")
        write_json(d / "validation_report.json", report)
