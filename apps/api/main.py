"""Loopback ChartQA inference using the same adapters as batch evaluation."""
import argparse
import base64
import binascii
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from chartqa.data.chart_records import PROMPT
from chartqa.inference import create
from chartqa.infrastructure.artifacts import sha
from chartqa.infrastructure.runtime import ROOT, environment, resolve, select
from chartqa.models.registry import adapter_path
from chartqa.tools.router import parsed, tool_outcome
from chartqa.tools.adaptive import adaptive_outcome
from chartqa.tools.verify_order import verified_outcome


MAX_UPLOAD = 8 * 2**20
MAX_REQUEST = (MAX_UPLOAD + 2) // 3 * 4 + 16000
MAX_PIXELS = 25_000_000


def accepted_image(data, target):
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError('图片需小于 8 MiB')
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ('PNG','JPEG','WEBP') or image.width*image.height > MAX_PIXELS:
                raise ValueError('请选择不超过 2500 万像素的 PNG、JPEG 或 WebP 图片')
            oriented = ImageOps.exif_transpose(image).convert('RGBA')
            white = Image.new('RGB',oriented.size,'white')
            white.paste(oriented,mask=oriented.getchannel('A'))
            white.save(target,'PNG')
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as err:
        raise ValueError('无法读取图片内容') from err


def create_app(cfg):
    app = FastAPI()
    lock = Lock()
    engine = None
    started = perf_counter()
    paths = {name: adapter_path(cfg, name) for name in cfg["model"]["adapters"]}
    hashes = {name: sha(path / "adapter_model.safetensors") for name, path in paths.items()}
    verification = perf_counter() - started

    @app.get("/")
    def page():
        return FileResponse(ROOT / "apps/demo/index.html")

    @app.get("/api/health")
    def health():
        return dict(ready=True, models=list(paths), asset_verification_seconds=verification,
                    backend=cfg["training"]["backend"], engine_loaded=engine is not None)

    def predict(image_base64, question, model, tool):
        nonlocal engine
        if not isinstance(model, str) or model not in paths or (type(tool) is not bool and tool not in ("adaptive", "verified")):
            raise ValueError("请选择模型和计算器开关")
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 1200:
            raise ValueError("问题长度须为 1 至 1200 字")
        if any(tag in question for tag in ("<image>", "<video>", "<audio>")):
            raise ValueError("请通过上传提供图片")
        if not isinstance(image_base64, str):
            raise ValueError("无效图片")
        start = perf_counter()
        with lock, TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            image = Path(tmp) / "image.png"
            accepted_image(base64.b64decode(image_base64, validate=True), image)
            content = f"<image>\n{question.strip()}\n{PROMPT}"
            row = dict(messages=[dict(role="user", content=content)], images=[str(image)])
            loaded = perf_counter()
            if engine is None:
                engine = create(cfg)
            begin = perf_counter()
            [result] = engine.generate([row], paths[model])
            end = perf_counter()
            vram = {}
            if cfg["training"]["backend"] == "transformers":
                import torch
                vram = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
        raw = result.pop("completion")
        router = {"adaptive": adaptive_outcome, "verified": verified_outcome}.get(tool, tool_outcome)
        outcome = router(raw, question) if tool else dict(status="disabled", completion=raw, latency_ms=0)
        return dict(model=model, adapter_sha256=hashes[model], raw_completion=raw, model_output=parsed(raw),
                    tool=outcome, final_answer=parsed(outcome["completion"])["answer"], vram=vram, **result,
                    timing=dict(image_seconds=loaded-start, model_load_seconds=begin-loaded,
                                generation_seconds=end-begin, total_seconds=perf_counter()-start, tool_ms=outcome["latency_ms"]))

    @app.post("/api/predict")
    async def endpoint(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_REQUEST:
                return JSONResponse({"error": "上传过大"}, 413)
            body.extend(chunk)
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict) or set(payload) != {"image_base64", "question", "model", "tool"}:
                raise ValueError("请求字段错误")
            return await run_in_threadpool(predict, **payload)
        except (ValueError, binascii.Error) as error:
            return JSONResponse({"error": str(error)}, 400)

    return app


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/evaluation.yaml")
    parser.add_argument("--backend", choices=["transformers", "vllm", "openai"])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    cfg = resolve(args.config)
    if args.backend:
        cfg["training"]["backend"] = args.backend
    os.environ.update(environment(cfg["model"]))
    os.environ["SWIFT_MEDIA_ALLOWED_DIRS"] = os.environ["TMPDIR"]
    if cfg["training"]["backend"] != "openai":
        os.environ["CUDA_VISIBLE_DEVICES"] = select(1, cfg["experiment"]["min_free_mib"])
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=args.port)
