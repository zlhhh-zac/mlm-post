"""Verify a local Qwen2.5-VL-3B checkpoint before allocating training GPUs."""

import argparse
import hashlib
import json
from pathlib import Path


def read_shard_size(shard_path):
    file_size = shard_path.stat().st_size
    with shard_path.open("rb") as shard:
        header_size = int.from_bytes(shard.read(8), "little")
        if not 2 <= header_size <= min(file_size - 8, 100_000_000):
            raise ValueError(f"{shard_path.name}: invalid safetensors header length")
        header = json.loads(shard.read(header_size))
    tensor_end = max(item["data_offsets"][1] for key, item in header.items() if key != "__metadata__")
    if 8 + header_size + tensor_end != file_size:
        raise ValueError(f"{shard_path.name}: tensor offsets do not match file size")
    return file_size


def check_model(model_dir):
    required = ("config.json", "preprocessor_config.json", "tokenizer.json",
                "tokenizer_config.json", "model.safetensors.index.json")
    for filename in required:
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(model_dir / filename)

    config_bytes = (model_dir / "config.json").read_bytes()
    config = json.loads(config_bytes)
    text = config.get("text_config", config)
    if (config.get("model_type"), text.get("hidden_size"), text.get("num_hidden_layers")) != (
        "qwen2_5_vl", 2048, 36
    ):
        raise ValueError("The config does not match the Qwen2.5-VL-3B text architecture.")

    index = json.loads((model_dir / "model.safetensors.index.json").read_bytes())
    shards = sorted(set(index["weight_map"].values()))
    if not shards:
        raise ValueError("The checkpoint index lists no shards.")
    sizes = {name: read_shard_size(model_dir / name) for name in shards}
    return {
        "model_dir": str(model_dir),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "index_sha256": hashlib.sha256((model_dir / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "shard_bytes": sizes,
        "total_shard_bytes": sum(sizes.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    try:
        report = check_model(args.model_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Checkpoint check failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
