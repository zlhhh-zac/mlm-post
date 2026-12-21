"""Run one local Qwen2.5-VL policy on gold-free image-question inputs."""

import json
import os
from pathlib import Path

from chartqa.data.chart_records import file_hash, read_jsonl


SAMPLING = {
    "greedy": {"n": 1, "temperature": 0.0, "top_p": 1.0, "max_tokens": 192},
    "grpo": {"n": 8, "temperature": .9, "top_p": .9, "max_tokens": 192},
}


def infer(inputs, image_root, model_dir, adapter, output, mode, seed, shard, shards, batch_size):
    if not 0 <= shard < shards or batch_size < 1:
        raise ValueError("Invalid shard or batch size")
    if mode == "grpo" and adapter is None:
        raise ValueError("GRPO candidate screening requires a trained SFT adapter")
    inputs, image_root, model_dir = inputs.resolve(), image_root.resolve(), model_dir.resolve()
    image_paths = {}
    cases = read_jsonl(inputs)[shard::shards]
    if not cases:
        raise ValueError("Empty inference shard")
    for row in cases:
        if set(row) != {"sample_id", "messages", "images"}:
            raise ValueError("Inference input contains additional fields")
        if len(row["images"]) != 1 or len(row["messages"]) != 1 or row["messages"][0]["role"] != "user":
            raise ValueError("Expected one image and gold-free user messages")
        image = (image_root / row["images"][0]).resolve()
        if not image.is_relative_to(image_root) or not image.is_file():
            raise ValueError(f"Missing or nonlocal image {image}")
        image_paths[row["sample_id"]] = str(image)
    run = {
        "inputs_sha256": file_hash(inputs), "model": str(model_dir),
        "model_config_sha256": file_hash(model_dir / "config.json"), "seed": seed,
        "adapter": str(adapter.resolve()) if adapter else None,
        "adapter_sha256": file_hash(adapter / "adapter_model.safetensors") if adapter else None,
        "sampling": SAMPLING[mode], "shards": shards, "batch_size": batch_size,
    }
    header = {"run": run, "shard": shard}
    previous = []
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        existing_header, *previous = read_jsonl(output)
        if existing_header != header or [row["sample_id"] for row in previous] != [
            row["sample_id"] for row in cases[:len(previous)]
        ]:
            raise ValueError(f"Cannot resume changed model, split or settings: {output}")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as log:
            log.write(json.dumps(header) + "\n")
    if len(previous) == len(cases):
        return {"already_completed": len(previous)}

    os.environ["SWIFT_MEDIA_ALLOWED_DIRS"] = str(image_root)
    os.environ["IMAGE_MAX_TOKEN_NUM"] = "512"
    import torch
    from peft import PeftModel
    from swift import InferRequest, RequestConfig, TransformersEngine, get_model_processor
    from swift.template import get_template
    from transformers import set_seed

    from chartqa.training import qwen_template  # noqa: F401

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16-capable GPU to this inference worker")
    base, processor = get_model_processor(
        str(model_dir), torch_dtype=torch.bfloat16, attn_impl="sdpa", device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False) if adapter else base
    template = get_template(processor, template_type="chartqa_qwen2_5_vl", max_length=2560)
    engine = TransformersEngine(model, template=template)
    request_config = RequestConfig(**SAMPLING[mode])

    def generate(chunk):
        requests = [
            InferRequest(messages=row["messages"], images=[image_paths[row["sample_id"]]]) for row in chunk
        ]
        output_rows = engine.infer(requests, request_config, use_tqdm=False)
        return [[choice.message.content for choice in result.choices] for result in output_rows]

    count = len(previous)
    with output.open("a", encoding="utf-8", newline="\n") as log:
        for offset in range(count, len(cases), batch_size):
            chunk = cases[offset:offset + batch_size]
            set_seed(seed + shard * 100_000 + offset)
            completions = generate(chunk)
            for row, answers in zip(chunk, completions, strict=True):
                if len(answers) != request_config.n or any(not isinstance(answer, str) for answer in answers):
                    raise ValueError(f"Wrong number or type of rollouts for {row['sample_id']}")
                result = ({"completions": answers} if mode == "grpo" else {"completion": answers[0]})
                log.write(json.dumps({"sample_id": row["sample_id"], **result}, ensure_ascii=False) + "\n")
            log.flush()
            count += len(chunk)
            if count == len(cases) or count % 64 == 0:
                print(f"Shard {shard}: {count}/{len(cases)} finished", flush=True)
    return {"completed": count, "output": str(output)}
