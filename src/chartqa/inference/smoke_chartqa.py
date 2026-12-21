"""Run one local Qwen2.5-VL image and record the complete prediction."""

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from time import perf_counter


def parse_number(response):
    match = re.fullmatch(
        r"(?:<answer>\s*([+-]?\d+(?:\.\d+)?)\s*</answer>|([+-]?\d+(?:\.\d+)?))",
        response.strip(),
    )
    return Decimal(match.group(1) or match.group(2)) if match else None


def load_model(model_path):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16-capable GPU via CUDA_VISIBLE_DEVICES.")

    processor = AutoProcessor.from_pretrained(
        model_path, local_files_only=True, use_fast=True, max_pixels=401408,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": 0}, use_safetensors=True,
    ).eval()
    return model, processor


def generate_answer(model, processor, image_path, question):
    import torch
    import transformers
    from PIL import Image

    with Image.open(image_path) as source:
        chart = source.convert("RGB")
    question_text = question + " Answer with a single number."
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": question_text},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[chart], return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=24, do_sample=False)
    torch.cuda.synchronize()
    generation_seconds = perf_counter() - start
    generated_ids = generated[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return {
        "backend": "transformers",
        "image": image_path.name,
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "image_size": list(chart.size),
        "question": question,
        "prompt": question_text,
        "response": response,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "do_sample": False,
        "max_new_tokens": 24,
        "image_grid_thw": inputs["image_grid_thw"].tolist(),
        "completion_tokens": int(generated_ids.numel()),
        "generation_seconds": round(generation_seconds, 3),
        "cuda_peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--question", required=True)
    parser.add_argument("--expected", required=True, type=Decimal)
    parser.add_argument("--csv-answer", type=Decimal)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    model, processor = load_model(args.model)
    generation = generate_answer(model, processor, args.image, args.question)
    answer = parse_number(generation["response"])
    report = {
        **generation,
        "model": str(args.model),
        "model_config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "parsed_answer": str(answer) if answer is not None else None,
        "expected_answer": str(args.expected),
        "correct": answer == args.expected,
        "csv_answer": str(args.csv_answer) if args.csv_answer is not None else None,
        "matches_csv": answer == args.csv_answer if args.csv_answer is not None else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
