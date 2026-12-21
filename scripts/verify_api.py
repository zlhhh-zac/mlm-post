"""Exercise the live loopback API with a frozen development image."""
import argparse
import base64
import json
from urllib.request import Request, urlopen

from chartqa.infrastructure.artifacts import read_jsonl, require
from chartqa.infrastructure.runtime import ROOT
from chartqa.tools.router import question_text


def verify(url):
    row = read_jsonl(ROOT / "data/chartqa-cf-v2/dev_inputs.jsonl")[0]
    image = (ROOT / "data/chartqa-cf-v2/data" / row["images"][0]).read_bytes()
    require(b"image_base64" in urlopen(url, timeout=5).read(), "Missing demo")
    health = json.load(urlopen(url + "/api/health", timeout=5))
    print(health, flush=True)
    for i, model in enumerate(health["models"]):
        payload = dict(question=question_text(row["messages"][0]["content"]), model=model, tool=bool(i % 2),
                       image_base64=base64.b64encode(image).decode())
        request = Request(url + "/api/predict", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        result = json.load(urlopen(request, timeout=240))
        require(result["model"] == model and result["raw_completion"] and
                (result["tool"]["status"] != "disabled") == payload["tool"], "API contract failed")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    verify(f"http://127.0.0.1:{parser.parse_args().port}")
