"""Verify original, read-only experiments and frozen image/label assets."""
import subprocess

from chartqa.infrastructure.artifacts import read_json, read_jsonl, require, sha
from chartqa.infrastructure.runtime import ROOT, resolve
from chartqa.rewards.replay import replay


def verify():
    cfg = resolve(ROOT / "configs/experiments/grpo50.yaml")
    manifest = ROOT / "docs/manifests/v2.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", str(manifest)], cwd=ROOT, check=True)
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS.txt"], cwd=ROOT / "data/chartqa-cf-v2", check=True)
    lock = read_json(ROOT / "experiments/chartqa-v2-phase7-20261205-203455/final_evaluation_lock.json")
    for name, expected in lock["base"]["files_sha256"].items():
        require(sha(ROOT / cfg["model"]["base"] / name) == expected, name)
    for split, data in lock["datasets"].items():
        for entry in (data["gold"], data["inputs"]["structured"], data["image_index"]):
            require(sha(ROOT / entry["path"]) == entry["sha256"], entry["path"])
        images = read_jsonl(ROOT / data["image_index"]["path"])
        for image in images:
            require(sha(ROOT / data["image_root"] / image["image"]) == image["sha256"], image["image"])
        print(split, len(images), "images verified")
    print(replay(ROOT / cfg["dataset"]["grpo_root"], cfg["rewards"]))


if __name__ == "__main__":
    verify()
