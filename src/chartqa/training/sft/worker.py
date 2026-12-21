"""Add read-only observation and fail-fast checks to the pinned Swift SFT trainer."""

import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from swift.pipelines.train.sft import SwiftSft
from transformers import TrainerCallback

from chartqa.infrastructure.artifacts import require, write_json
from chartqa.training.callbacks.budget import StopAt


class Monitor(TrainerCallback):
    def __init__(self, directory):
        self.path = directory / f'monitor-rank-{os.environ["RANK"]}.jsonl'
        self.log = self.path.open("x", encoding="utf-8", newline="\n")
        self.counts = {"samples": 0, "tokens": 0, "supervised_tokens": 0, "visual_tokens": 0}
        self.started = perf_counter()
        self.norm = None

    def observe(self, inputs, log_counts):
        ids, labels = inputs["input_ids"], inputs["labels"]
        attention = inputs.get("attention_mask")
        valid = torch.ones_like(ids, dtype=torch.bool) if attention is None else attention.bool()
        require(ids.ndim == 2 and labels.shape == ids.shape == valid.shape, "Unexpected SFT batch layout")
        supervised = labels.ne(-100)
        image = ids.eq(151655) & valid
        require("pixel_values" in inputs and "image_grid_thw" in inputs and inputs["pixel_values"].numel() > 0,
                "No image tensor supplied for a ChartQA sample")
        require((image.sum(dim=1) == int(os.environ["CHARTQA_VISION"])).all().item() and (valid.sum(dim=1) < int(os.environ["CHARTQA_LENGTH"])).all().item(),
                "Unexpected vision tokens or SFT length")
        require(not (supervised & (~valid | image)).any().item() and torch.equal(labels[supervised], ids[supervised]),
                "Assistant loss mask includes vision/padding tokens or mismatching label values")
        for row in range(ids.shape[0]):
            valid_labels = supervised[row][valid[row]]
            count = int(valid_labels.sum())
            require(0 < count < len(valid_labels) and valid_labels[-count:].all().item(),
                    "Empty or noncontiguous assistant supervision")
        if log_counts:
            self.counts["samples"] += ids.shape[0]
            self.counts["tokens"] += int(valid.sum())
            self.counts["supervised_tokens"] += int(supervised.sum())
            self.counts["visual_tokens"] += int(image.sum())

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        require(self.norm is not None and math.isfinite(self.norm), "Invalid pre-update gradient norm")

    def on_step_end(self, args, state, control, **kwargs):
        row = {"step": state.global_step, **self.counts, "grad_norm_preclip": self.norm,
               "grad_norm_over_10x_clip": self.norm > 10 * args.max_grad_norm, "elapsed_seconds": perf_counter() - self.started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        self.log.write(json.dumps(row, allow_nan=False) + "\n")
        self.log.flush()
        self.norm = None


class ObservedSwiftSft(SwiftSft):
    def _prepare_dataset(self):
        train, dev = super()._prepare_dataset()
        require([len(train), len(dev)] == json.loads(os.environ["CHARTQA_ROWS"]), "Swift mapped train or Dev count differs from manifest")
        return train, dev

    def train(self, trainer):
        trainer.add_callback(StopAt(int(os.environ["CHARTQA_STOP"])))
        loss = os.environ["CHARTQA_LOSS"]
        if loss != "standard":
            from chartqa.training.losses.weighted_loss import install
            install(trainer, Path(trainer.args.output_dir).parent, loss)
        trainable = {name: parameter.numel() for name, parameter in trainer.model.named_parameters() if parameter.requires_grad}
        require(trainable and all("language_model" in name and ".lora_" in name for name in trainable),
                "Unexpected trainable image tower, aligner or non-LoRA parameter")
        directory = Path(trainer.args.output_dir).parent
        if os.environ["RANK"] == "0":
            write_json(directory / "trainable_parameters.json", {"parameters": trainable, "total": sum(trainable.values()),
                       "dataset_rows": {"train": len(trainer.train_dataset), "dev": len(trainer.eval_dataset)}})

        torch.cuda.reset_peak_memory_stats()
        observer = Monitor(directory)
        trainer.add_callback(observer)
        original_train = trainer.training_step
        original_prediction = trainer.prediction_step
        original_loss = trainer.compute_loss
        original_clip = trainer.accelerator.clip_grad_norm_

        def training_step(model, inputs, *args, **kwargs):
            observer.observe(inputs, log_counts=True)
            return original_train(model, inputs, *args, **kwargs)

        def prediction_step(model, inputs, *args, **kwargs):
            observer.observe(inputs, log_counts=False)
            return original_prediction(model, inputs, *args, **kwargs)

        def compute_loss(model, inputs, *args, **kwargs):
            value = original_loss(model, inputs, *args, **kwargs)
            loss = value[0] if isinstance(value, tuple) else value
            require(torch.isfinite(loss.detach()).all().item(), "Nonfinite per-batch SFT or Dev loss")
            return value

        def clip(*args, **kwargs):
            result = original_clip(*args, **kwargs)
            observer.norm = float(result)
            require(math.isfinite(observer.norm), "Nonfinite pre-clipping gradient norm")
            return result

        trainer.training_step = training_step
        trainer.prediction_step = prediction_step
        trainer.compute_loss = compute_loss
        trainer.accelerator.clip_grad_norm_ = clip
        try:
            return super().train(trainer)
        finally:
            observer.log.close()


if __name__ == "__main__":
    require(torch.cuda.device_count() == int(os.environ["WORLD_SIZE"]) and torch.cuda.is_bf16_supported(), "Expected BF16 CUDA GPUs")
    ObservedSwiftSft().main()
