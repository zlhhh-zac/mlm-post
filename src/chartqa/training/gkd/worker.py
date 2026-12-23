"""Online GKD for ChartQA V4 with ms-swift GKD loss and a LoRA H3 student.

E2--E7 share the same gold-free student prompt and start from the same H3 adapter.
The teacher conditions differ by experiment (defined in EXPERIMENTS), and every
teacher forward is run under torch.no_grad().  The student samples a batch of 16
answers with T=1, then each (prompt, sampled answer) pair is scored one at a time
and accumulated into one optimizer update.  Teacher and student are evaluated on
the exact same answer token ids, with loss only on those tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

# The worker is strictly local: never download a model or send training data out.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MODELSCOPE_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

import torch  # noqa: E402

from chartqa.data.chart_records import PROMPT  # noqa: E402


ROOT = Path(os.environ.get("CHARTQA_ROOT", "/data/models2/mlm-post")).resolve()
BASE_MODEL = "/data/models/Qwen/Qwen2.5-VL-3B-Instruct"
TEACHER_7B = "/data/models/Qwen/Qwen2___5-VL-7B-Instruct"
H3_ADAPTER = ROOT / "experiments/v3/sft_h3-a515c516aff0/checkpoints/checkpoint-750"

EXPERIMENTS = ("E2", "E3", "E4", "E5", "E6", "E7")
SELF_TEACHER = frozenset({"E3", "E5", "E6"})
TABLE_TEACHER = frozenset({"E3", "E4", "E7"})
EVIDENCE_TEACHER = frozenset({"E5", "E6"})
EXPRESSION_TEACHER = frozenset({"E6"})
REQUIRED_KEYS = frozenset({"sample_id", "messages", "images", "table", "evidence", "expression"})

LAMBDA = 1.0
BETA = 1.0
SFT_ALPHA = 0.0
TEMPERATURE = 1.0
MAX_COMPLETION = 192
LEARNING_RATE = 5e-6
MICRO_BATCH = 1
ACCUMULATION = 16
SEED = 42
MAX_LENGTH = 2560
MAX_PIXELS = 401408
IMAGE_MAX_TOKENS = 512
MAX_GRAD_NORM = 1.0


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _teacher_kind(exp: str) -> str:
    if exp not in EXPERIMENTS:
        raise ValueError(f"Unsupported experiment: {exp}")
    if exp in SELF_TEACHER:
        return "self"
    if exp == "E7":
        return "frozen_initial_h3"
    return "frozen_7b"


def build_teacher_content(content: str, row: Mapping[str, Any], exp: str) -> str:
    """Return teacher-only text while leaving the student text untouched.

    The original response-format prompt stays the final instruction.  Teacher
    context is inserted before it.  E6 only adds a non-empty expression; some
    dev rows legitimately have no unevaluated expression.
    """
    _require(exp in EXPERIMENTS, f"Unsupported experiment: {exp}")
    if exp == "E2":
        return content
    parts: list[str] = []
    if exp in TABLE_TEACHER:
        table = str(row["table"]).strip()
        _require(bool(table), "Teacher table is empty")
        parts.append("Full table:\n" + table)
    if exp in EVIDENCE_TEACHER:
        evidence = str(row["evidence"]).strip()
        _require(bool(evidence), "Teacher evidence is empty")
        parts.append("Relevant evidence:\n" + evidence)
    if exp in EXPRESSION_TEACHER:
        expression = str(row["expression"]).strip()
        if expression:
            parts.append("Correct unevaluated expression:\n" + expression)
    _require(bool(parts), "Teacher condition has no context")
    _require(content.endswith(PROMPT), "Student prompt does not end with the original format constraint")
    prefix = content[: -len(PROMPT)].rstrip()
    return prefix + "\n\n" + "\n\n".join(parts) + "\n\n" + PROMPT


def build_teacher_messages(row: Mapping[str, Any], exp: str) -> list[dict[str, str]]:
    messages = [dict(message) for message in row["messages"]]
    _require(len(messages) == 1 and messages[0].get("role") == "user", "Expected one user message")
    messages[0]["content"] = build_teacher_content(messages[0]["content"], row, exp)
    return messages


def validate_row(row: Any, exp: str, line_no: int | None = None) -> None:
    where = f"line {line_no}: " if line_no is not None else ""
    _require(isinstance(row, dict), where + "row must be a JSON object")
    _require(set(row) == REQUIRED_KEYS, where + f"row keys must be exactly {sorted(REQUIRED_KEYS)}, got {sorted(row)}")
    sample_id = row["sample_id"]
    _require(isinstance(sample_id, str) and bool(sample_id.strip()), where + "sample_id must be non-empty text")
    messages = row["messages"]
    _require(isinstance(messages, list) and len(messages) == 1, where + "messages must contain exactly one user turn")
    message = messages[0]
    _require(isinstance(message, dict) and set(message) == {"role", "content"}, where + "message keys must be role/content")
    _require(message.get("role") == "user", where + "message role must be user")
    content = message.get("content")
    _require(isinstance(content, str) and content.startswith("<image>\n") and content.endswith(PROMPT),
             where + "student prompt must start with <image> and end with the original format constraint")
    _require(content.count("<image>") == 1, where + "student prompt must contain exactly one <image>")
    images = row["images"]
    _require(isinstance(images, list) and len(images) == 1, where + "expected exactly one image path")
    image = images[0]
    _require(isinstance(image, str) and os.path.isabs(image), where + "image path must be absolute")
    _require(Path(image).is_file(), where + f"image does not exist: {image}")
    for key in ("table", "evidence", "expression"):
        _require(isinstance(row[key], str), where + f"{key} must be text")
    if exp in TABLE_TEACHER:
        _require(bool(row["table"].strip()), where + "table must be non-empty for this experiment")
    if exp in EVIDENCE_TEACHER:
        _require(bool(row["evidence"].strip()), where + "evidence must be non-empty for this experiment")


def load_dataset(path: str | Path, exp: str) -> list[dict[str, Any]]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"line {line_no}: invalid JSON: {error}") from error
            validate_row(row, exp, line_no)
            sample_id = row["sample_id"]
            _require(sample_id not in seen, f"line {line_no}: duplicate sample_id {sample_id}")
            seen.add(sample_id)
            rows.append(row)
    _require(bool(rows), "dataset is empty")
    return rows


def _epoch_groups(n: int, seed: int, epoch: int) -> list[list[int]]:
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    groups = [order[i:i + ACCUMULATION] for i in range(0, n, ACCUMULATION)]
    remainder = len(groups[-1])
    if remainder < ACCUMULATION:
        need = ACCUMULATION - remainder
        fill = (order * ((need + n - 1) // n))[:need]
        groups[-1] = groups[-1] + fill
    return groups


def training_batches(n: int, steps: int, seed: int = SEED) -> list[list[int]]:
    """Deterministic groups of 16 row indices for optimizer updates.

    -1 selects exactly one epoch (every row appears at least once).  A short tail
    is deterministically filled from the same shuffled epoch so every update has
    effective batch 16.  Positive steps may span several reshuffled epochs, as
    required by 32-row smoke runs with 10 updates.
    """
    _require(n >= 1, "dataset is empty")
    _require(steps == -1 or steps >= 1, "steps must be positive or -1")
    target = len(_epoch_groups(n, seed, 0)) if steps == -1 else steps
    batches: list[list[int]] = []
    epoch = 0
    while len(batches) < target:
        batches.extend(_epoch_groups(n, seed, epoch))
        epoch += 1
    batches = batches[:target]
    _require(all(len(group) == ACCUMULATION for group in batches), "effective batch size is not 16")
    return batches


def extract_responses(sequences: torch.Tensor, prompt_width: int, eos_token_id: int | Sequence[int],
                      pad_token_id: int, max_new_tokens: int) -> list[list[int]]:
    _require(sequences.ndim == 2, "generated sequences must be 2-D")
    _require(0 <= prompt_width < sequences.shape[1], "invalid prompt width")
    generated = sequences[:, prompt_width:]
    _require(generated.shape[1] <= max_new_tokens, "generation exceeded max completion")
    eos_ids = {int(eos_token_id)} if isinstance(eos_token_id, int) else {int(x) for x in eos_token_id}
    responses: list[list[int]] = []
    for row in generated.tolist():
        stop = None
        for index, token in enumerate(row):
            if token in eos_ids:
                stop = index
                break
        if stop is not None:
            response = row[:stop + 1]
        else:
            response = list(row)
            while response and response[-1] == pad_token_id:
                response.pop()
        _require(0 < len(response) <= max_new_tokens, "generated response has invalid length")
        if pad_token_id not in eos_ids:
            _require(pad_token_id not in response, "padding token leaked into response")
        responses.append(response)
    return responses


def collate_prompts(encoded: Sequence[Mapping[str, Any]], pad_token_id: int,
                    device: torch.device | None = None) -> dict[str, torch.Tensor]:
    _require(bool(encoded), "cannot collate an empty prompt batch")
    ids = [torch.tensor(item["input_ids"], dtype=torch.long) for item in encoded]
    width = max(len(value) for value in ids)
    input_ids = torch.full((len(ids), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, value in enumerate(ids):
        input_ids[row, -len(value):] = value
        attention_mask[row, -len(value):] = 1
    pixel_values = torch.cat([item["pixel_values"] for item in encoded], dim=0)
    image_grid_thw = torch.cat([item["image_grid_thw"] for item in encoded], dim=0)
    result = {"input_ids": input_ids, "attention_mask": attention_mask,
              "pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
    if device is not None:
        result = {key: value.to(device) for key, value in result.items()}
    return result


def encode_prompt(template: Any, messages: Sequence[Mapping[str, str]], images: Sequence[str]) -> dict[str, Any]:
    encoded = template.encode({"messages": [dict(m) for m in messages], "images": list(images)})
    _require(isinstance(encoded, dict), "template.encode did not return a dict")
    for key in ("input_ids", "pixel_values", "image_grid_thw"):
        _require(key in encoded and encoded[key] is not None, f"template.encode missing {key}")
    ids = encoded["input_ids"]
    _require(isinstance(ids, list) and ids and all(isinstance(x, int) for x in ids), "invalid prompt token ids")
    grid = encoded["image_grid_thw"]
    _require(torch.is_tensor(grid) and grid.ndim == 2 and grid.shape[0] == 1, "expected one image grid per prompt")
    pixel_values = encoded["pixel_values"]
    _require(torch.is_tensor(pixel_values) and pixel_values.numel() > 0, "empty pixel values")
    image_token_id = 151655
    merge_size = int(getattr(template.processor.image_processor, "merge_size", 2))
    expected = int(grid[0].prod().item()) // (merge_size * merge_size)
    observed = sum(int(token == image_token_id) for token in ids)
    _require(expected > 0 and observed == expected,
             f"vision token expansion mismatch: observed={observed}, expected={expected}")
    return encoded


def assert_response_alignment(student_ids: Sequence[int] | torch.Tensor, student_prompt_len: int,
                              teacher_ids: Sequence[int] | torch.Tensor, teacher_prompt_len: int,
                              response_ids: Sequence[int]) -> None:
    if torch.is_tensor(student_ids):
        student_ids = student_ids.tolist()
    if torch.is_tensor(teacher_ids):
        teacher_ids = teacher_ids.tolist()
    student_ids = list(student_ids)
    teacher_ids = list(teacher_ids)
    response_ids = list(response_ids)
    n = len(response_ids)
    _require(n > 0, "empty response")
    _require(student_prompt_len > 0 and teacher_prompt_len > 0, "empty prompt")
    _require(len(student_ids) == student_prompt_len + n, "student prompt/response length mismatch")
    _require(len(teacher_ids) == teacher_prompt_len + n, "teacher prompt/response length mismatch")
    _require(student_ids[-n:] == response_ids, "student response suffix differs")
    _require(teacher_ids[-n:] == response_ids, "teacher response suffix differs")
    _require(student_ids[student_prompt_len:] == response_ids and teacher_ids[teacher_prompt_len:] == response_ids,
             "response ids do not align after prompt")


def reverse_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                    labels_window: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Exact answer-only reverse KL using the installed ms-swift GKD loss.

    student_logits/teacher_logits are the last response_len + 1 positions,
    labels_window is [-100, response tokens...] for the same window.  Its rolled
    labels select exactly response_len positions.  The extra final logits position
    is unused and receives no gradient.
    """
    from swift.rlhf_trainers.gkd_loss import TeacherOutput, gkd_loss
    _require(student_logits.ndim == 3 and teacher_logits.ndim == 3, "logits must be 3-D")
    _require(student_logits.shape[:2] == teacher_logits.shape[:2], "student/teacher logits frame mismatch")
    _require(labels_window.ndim == 2 and labels_window.shape[0] == student_logits.shape[0] == 1,
             "labels window must be [1, keep]")
    _require(labels_window.shape[1] == student_logits.shape[1], "labels window/logits length mismatch")
    shifted = torch.roll(labels_window, shifts=-1, dims=1)
    teacher_output = TeacherOutput(full_logits=teacher_logits.float(), labels=shifted.clone())
    total, num_valid = gkd_loss(student_logits.float(), teacher_output, shifted,
                                beta=BETA, temperature=TEMPERATURE)
    expected = int((shifted != -100).sum().item())
    _require(expected > 0 and int(num_valid.item()) == expected, "answer-only mask size mismatch")
    loss = total / num_valid
    _require(torch.isfinite(loss).all().item(), "nonfinite reverse KL")
    return loss, expected


def _adapter_tensors(model: torch.nn.Module, adapter_name: str = "default") -> dict[str, torch.Tensor]:
    from peft import get_peft_model_state_dict
    return get_peft_model_state_dict(model, adapter_name=adapter_name)


def adapter_digest(model: torch.nn.Module, adapter_name: str = "default") -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(_adapter_tensors(model, adapter_name).items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def verify_initial_adapter(model: torch.nn.Module, adapter_dir: Path) -> str:
    from safetensors.torch import load_file
    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    peft_config = model.peft_config["default"]
    for key in ("r", "lora_alpha", "lora_dropout", "use_rslora", "target_modules"):
        _require(getattr(peft_config, key) == config.get(key), f"H3 LoRA structure changed: {key}")
    archived = load_file(str(adapter_dir / "adapter_model.safetensors"))
    current = _adapter_tensors(model, "default")
    _require(set(current) == set(archived), "H3 adapter key set changed")
    for name in archived:
        value = current[name].detach().cpu()
        _require(value.shape == archived[name].shape and value.dtype == archived[name].dtype
                 and torch.equal(value, archived[name]), f"H3 adapter value changed: {name}")
    return adapter_digest(model)


def materialize_exact_adapter(model: torch.nn.Module, adapter_dir: Path) -> str:
    """Restore the archived FP32 H3 tensors exactly into a BF16 base model.

    PEFT casts adapter tensors to the base dtype while loading a BF16 model.
    Swift's H3 adapter is FP32, so cast only the trainable language-model LoRA
    parameters back to FP32 and copy the archive values before training.
    """
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    archived = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    for name, parameter in model.named_parameters():
        if "language_model" in name and ".lora_" in name and ".default." in name:
            parameter.data = parameter.data.float()
    result = set_peft_model_state_dict(model, archived, adapter_name="default")
    _require(not result.unexpected_keys, "Unexpected keys while restoring the exact H3 adapter")
    return verify_initial_adapter(model, adapter_dir)


def verify_saved_adapter(model: torch.nn.Module, adapter_dir: Path) -> str:
    from safetensors.torch import load_file
    saved_path = Path(adapter_dir) / "adapter_model.safetensors"
    _require(saved_path.is_file(), "saved adapter_model.safetensors missing")
    _require((Path(adapter_dir) / "adapter_config.json").is_file(), "saved adapter_config.json missing")
    saved = load_file(str(saved_path))
    current = _adapter_tensors(model, "default")
    _require(set(saved) == set(current), "saved adapter key set mismatch")
    for name in saved:
        value = current[name].detach().cpu()
        _require(torch.equal(saved[name], value), f"saved adapter tensor mismatch: {name}")
    return _sha256_file(saved_path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _select_trainable_student(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    trainable = []
    for name, parameter in model.named_parameters():
        allowed = "language_model" in name and ".lora_" in name and ".default." in name
        parameter.requires_grad_(allowed)
        if allowed:
            trainable.append(parameter)
    _require(bool(trainable), "no trainable language-model LoRA parameters")
    _require(all(p.requires_grad == ("language_model" in n and ".lora_" in n and ".default." in n)
                 for n, p in model.named_parameters()), "unexpected trainable parameter")
    _require(not any(p.requires_grad for n, p in model.named_parameters() if "visual" in n or "image" in n),
             "vision parameters must stay frozen")
    return trainable


def load_models(exp: str) -> tuple[torch.nn.Module, torch.nn.Module, Any]:
    from peft import PeftModel
    from swift import get_model_processor

    _require(Path(BASE_MODEL).is_dir(), f"Missing base model: {BASE_MODEL}")
    _require((H3_ADAPTER / "adapter_model.safetensors").is_file(), f"Missing H3 adapter: {H3_ADAPTER}")
    base, processor = get_model_processor(
        BASE_MODEL, torch_dtype=torch.bfloat16, attn_impl="sdpa", device_map={"": 0},
    )
    model = PeftModel.from_pretrained(
        base, str(H3_ADAPTER), is_trainable=True, autocast_adapter_dtype=False,
    )
    _select_trainable_student(model)
    materialize_exact_adapter(model, H3_ADAPTER)
    model.set_adapter("default")
    _require(model.active_adapter == "default", "student adapter is not active")
    model.config.use_cache = False

    if exp in SELF_TEACHER:
        teacher = model
    elif exp in ("E2", "E4"):
        _require(Path(TEACHER_7B).is_dir(), f"Missing 7B teacher model: {TEACHER_7B}")
        teacher, _ = get_model_processor(
            TEACHER_7B, torch_dtype=torch.bfloat16, attn_impl="sdpa", device_map={"": 0},
        )
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teacher.eval()
        teacher.config.use_cache = False
    else:
        base_teacher, _ = get_model_processor(
            BASE_MODEL, torch_dtype=torch.bfloat16, attn_impl="sdpa", device_map={"": 0},
        )
        teacher = PeftModel.from_pretrained(
            base_teacher, str(H3_ADAPTER), is_trainable=False, autocast_adapter_dtype=False,
        )
        materialize_exact_adapter(teacher, H3_ADAPTER)
        teacher.eval()
        teacher.set_adapter("default")
        _require(teacher.active_adapter == "default", "initial H3 teacher adapter is not active")
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teacher.config.use_cache = False

    if teacher is not model:
        _require(not any(p.requires_grad for p in teacher.parameters()), "frozen teacher is trainable")
    _require(getattr(model, "active_adapter", None) == "default", "student lost its active adapter")
    return model, teacher, processor


def _make_template(processor: Any) -> Any:
    from swift.template import get_template
    from chartqa.training import qwen_template  # noqa: F401 - registers chartqa_qwen2_5_vl

    return get_template(
        processor, template_type="chartqa_qwen2_5_vl", max_length=MAX_LENGTH,
        truncation_strategy="raise", max_pixels=MAX_PIXELS, padding_side="left",
    )


def _generate_batch(model: torch.nn.Module, template: Any, rows: Sequence[Mapping[str, Any]],
                    group: Sequence[int], exp: str, tokenizer: Any) -> tuple[list[dict[str, Any]], list[list[int]]]:
    encoded = [encode_prompt(template, rows[index]["messages"], rows[index]["images"]) for index in group]
    model.set_adapter("default")
    _require(model.active_adapter == "default", "student adapter inactive before sampling")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batch = collate_prompts(encoded, pad_id, device=model.device)
    model.eval()
    model.config.use_cache = True
    try:
        with torch.no_grad():
            sequences = model.generate(
                **batch, max_new_tokens=MAX_COMPLETION, do_sample=True, temperature=TEMPERATURE,
                top_p=1.0, top_k=0, use_cache=True, pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id, repetition_penalty=1.0,
            )
    finally:
        model.train()
        model.config.use_cache = False
    responses = extract_responses(sequences, batch["input_ids"].shape[1], tokenizer.eos_token_id,
                                  pad_id, MAX_COMPLETION)
    _require(len(encoded) == len(responses) == len(group) == ACCUMULATION, "sampling batch size mismatch")
    return encoded, responses


def _forward_logits(model: torch.nn.Module, input_ids: torch.Tensor, pixel_values: torch.Tensor,
                    image_grid_thw: torch.Tensor, keep: int) -> torch.Tensor:
    attention_mask = torch.ones_like(input_ids)
    output = model(
        input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
        image_grid_thw=image_grid_thw, use_cache=False, logits_to_keep=keep,
    )
    logits = output.logits
    _require(logits.shape[0] == 1 and logits.shape[1] >= keep, "unexpected logits shape")
    if logits.shape[1] > keep:
        logits = logits[:, -keep:]
    return logits


def _score_and_backward(model: torch.nn.Module, teacher: torch.nn.Module, template: Any,
                        row: Mapping[str, Any], exp: str, student_prompt: Mapping[str, Any],
                        response: Sequence[int], device: torch.device) -> dict[str, Any]:
    teacher_messages = build_teacher_messages(row, exp)
    teacher_enc = encode_prompt(template, teacher_messages, row["images"])
    student_prompt_ids = list(student_prompt["input_ids"])
    teacher_prompt_ids = list(teacher_enc["input_ids"])
    response_ids = list(response)
    student_ids = student_prompt_ids + response_ids
    teacher_ids = teacher_prompt_ids + response_ids
    assert_response_alignment(student_ids, len(student_prompt_ids), teacher_ids, len(teacher_prompt_ids), response_ids)
    if exp == "E2":
        _require(student_prompt_ids == teacher_prompt_ids, "E2 teacher prompt differs from student prompt")

    keep = len(response_ids) + 1
    student_input = torch.tensor([student_ids], dtype=torch.long, device=device)
    teacher_input = torch.tensor([teacher_ids], dtype=torch.long, device=device)
    student_pixels = student_prompt["pixel_values"].to(device)
    student_grid = student_prompt["image_grid_thw"].to(device)
    teacher_pixels = teacher_enc["pixel_values"].to(device)
    teacher_grid = teacher_enc["image_grid_thw"].to(device)
    labels_window = torch.tensor([[-100] + response_ids], dtype=torch.long, device=device)

    model.set_adapter("default")
    _require(model.active_adapter == "default", "student adapter inactive during scoring")
    model.train()
    student_logits = _forward_logits(model, student_input, student_pixels, student_grid, keep)
    if teacher is model:
        _require(model.active_adapter == "default", "shared self-teacher lost its active adapter")
        model.eval()
        try:
            with torch.no_grad():
                teacher_logits = _forward_logits(model, teacher_input, teacher_pixels, teacher_grid, keep)
        finally:
            model.train()
    else:
        teacher.eval()
        with torch.no_grad():
            teacher_logits = _forward_logits(teacher, teacher_input, teacher_pixels, teacher_grid, keep)
    _require(not teacher_logits.requires_grad, "teacher forward unexpectedly requires grad")
    loss, tokens = reverse_kl_loss(student_logits, teacher_logits, labels_window)
    (loss / ACCUMULATION).backward()
    return {
        "loss": float(loss.detach().cpu()), "tokens": int(tokens),
        "student_prompt_tokens": len(student_prompt_ids), "teacher_prompt_tokens": len(teacher_prompt_ids),
        "expression_used": bool(str(row["expression"]).strip()) if exp in EXPRESSION_TEACHER else False,
    }


def _json_line(handle: Any, row: Mapping[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def run(exp: str, data: str | Path, out: str | Path, steps: int) -> dict[str, Any]:
    _require(exp in EXPERIMENTS, f"exp must be one of {EXPERIMENTS}")
    _require(steps == -1 or steps >= 1, "steps must be positive or -1")
    rows = load_dataset(data, exp)
    batches = training_batches(len(rows), steps, SEED)

    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)

    os.environ["MAX_PIXELS"] = str(MAX_PIXELS)
    os.environ["IMAGE_MAX_TOKEN_NUM"] = str(IMAGE_MAX_TOKENS)
    image_dirs = sorted({str(Path(row["images"][0]).resolve().parent) for row in rows})
    os.environ["SWIFT_MEDIA_ALLOWED_DIRS"] = os.path.commonpath(image_dirs)

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES (never 2 or 5)")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    set_seed(SEED)

    metrics_path = out / "metrics.jsonl"
    metrics_handle = metrics_path.open("x", encoding="utf-8", newline="\n")
    run_started = perf_counter()
    load_started = perf_counter()
    try:
        manifest = {
            "event": "manifest", "exp": exp, "data": str(Path(data).resolve()),
            "data_sha256": _sha256_file(Path(data)), "rows": len(rows), "requested_steps": steps,
            "planned_updates": len(batches), "teacher_kind": _teacher_kind(exp),
            "teacher_7b": TEACHER_7B, "student_base": BASE_MODEL, "h3_adapter": str(H3_ADAPTER),
            "worker_sha256": _sha256_file(Path(__file__)), "seed": SEED, "lambda": LAMBDA,
            "beta": BETA, "sft_alpha": SFT_ALPHA, "temperature": TEMPERATURE,
            "max_completion": MAX_COMPLETION, "learning_rate": LEARNING_RATE,
            "micro_batch": MICRO_BATCH, "accumulation": ACCUMULATION, "max_grad_norm": MAX_GRAD_NORM,
            "max_length": MAX_LENGTH, "max_pixels": MAX_PIXELS, "image_max_tokens": IMAGE_MAX_TOKENS,
            "started_at": datetime.now().astimezone().isoformat(),
        }
        _write_json(out / "manifest.json", manifest)
        model, teacher, processor = load_models(exp)
        template = _make_template(processor)
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "left"
        _require(tokenizer.pad_token_id != tokenizer.eos_token_id, "Unexpected shared pad and EOS ids")
        load_seconds = perf_counter() - load_started
        initial_digest = adapter_digest(model)
        teacher_initial_digest = adapter_digest(teacher) if exp == "E7" else None
        trainable = [p for p in model.parameters() if p.requires_grad]
        _require(bool(trainable), "no trainable student parameters")
        optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, betas=(0.9, 0.95), eps=1e-8,
                                      weight_decay=0.0, fused=True)
        torch.cuda.reset_peak_memory_stats()
        train_started = perf_counter()
        seen: set[int] = set()
        draws = 0
        step_rows: list[dict[str, Any]] = []
        expression_used = 0
        print(json.dumps({"event": "start", "exp": exp, "rows": len(rows), "updates": len(batches),
                          "teacher": _teacher_kind(exp), "load_seconds": round(load_seconds, 2)},
                         ensure_ascii=False), flush=True)

        for step, group in enumerate(batches, 1):
            step_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            student_encodings, responses = _generate_batch(model, template, rows, group, exp, tokenizer)
            step_losses: list[float] = []
            step_token_counts: list[int] = []
            step_student_prompt_tokens: list[int] = []
            step_teacher_prompt_tokens: list[int] = []
            for position, (index, prompt, response) in enumerate(zip(group, student_encodings, responses)):
                info = _score_and_backward(model, teacher, template, rows[index], exp, prompt, response, device)
                student_encodings[position] = None
                step_losses.append(info["loss"])
                step_token_counts.append(info["tokens"])
                step_student_prompt_tokens.append(info["student_prompt_tokens"])
                step_teacher_prompt_tokens.append(info["teacher_prompt_tokens"])
                expression_used += int(info["expression_used"])
                seen.add(index)
                draws += 1

            grads = [p.grad for p in trainable if p.grad is not None]
            _require(len(grads) == len(trainable), "a trainable LoRA parameter received no gradient")
            _require(all(torch.isfinite(g).all().item() for g in grads), "nonfinite LoRA gradient")
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM))
            _require(math.isfinite(grad_norm), "nonfinite gradient norm")
            optimizer.step()

            step_loss = sum(step_losses) / len(step_losses)
            token_mean = sum(loss * tokens for loss, tokens in zip(step_losses, step_token_counts)) / sum(step_token_counts)
            step_seconds = perf_counter() - step_started
            record = {
                "step": step, "exp": exp, "loss": step_loss, "token_mean_kl": token_mean,
                "tokens": sum(step_token_counts), "examples": len(group),
                "min_response_tokens": min(step_token_counts), "max_response_tokens": max(step_token_counts),
                "mean_student_prompt_tokens": sum(step_student_prompt_tokens) / len(group),
                "mean_teacher_prompt_tokens": sum(step_teacher_prompt_tokens) / len(group),
                "grad_norm": grad_norm, "learning_rate": optimizer.param_groups[0]["lr"],
                "step_seconds": step_seconds, "elapsed_seconds": perf_counter() - train_started,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "draws": draws, "unique_samples_seen": len(seen), "coverage": len(seen) / len(rows),
                "expression_context_used": expression_used,
            }
            _json_line(metrics_handle, record)
            step_rows.append(record)
            print(json.dumps({"event": "step", "step": step, "loss": round(step_loss, 6),
                              "tokens": record["tokens"], "seconds": round(step_seconds, 2),
                              "peak_gib": round(record["peak_allocated_bytes"] / 2**30, 2),
                              "coverage": round(record["coverage"], 4)}, ensure_ascii=False), flush=True)

        final_digest = adapter_digest(model)
        _require(final_digest != initial_digest, "training completed without changing the student adapter")
        if exp == "E7":
            _require(adapter_digest(teacher) == teacher_initial_digest, "frozen initial H3 teacher changed")
        adapter_dir = out / "adapter"
        model.save_pretrained(str(adapter_dir), safe_serialization=True, selected_adapters=["default"])
        saved_sha = verify_saved_adapter(model, adapter_dir)
        summary = {
            "event": "summary", "exp": exp, "completed_updates": len(step_rows),
            "dataset_rows": len(rows), "draws": draws, "unique_samples_seen": len(seen),
            "coverage": len(seen) / len(rows), "samples_seen": sorted(rows[i]["sample_id"] for i in seen),
            "elapsed_seconds": perf_counter() - train_started, "load_seconds": load_seconds,
            "total_seconds": perf_counter() - run_started,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "first_loss": step_rows[0]["loss"], "last_loss": step_rows[-1]["loss"],
            "initial_adapter_digest": initial_digest, "final_adapter_digest": final_digest,
            "adapter_changed": final_digest != initial_digest,
            "adapter_dir": str(adapter_dir), "adapter_sha256": saved_sha,
            "expression_context_used": expression_used,
        }
        _write_json(out / "summary.json", summary)
        print(json.dumps({"event": "done", "exp": exp, "updates": len(step_rows),
                          "coverage": round(summary["coverage"], 4), "seconds": round(summary["total_seconds"], 2),
                          "adapter": str(adapter_dir)}, ensure_ascii=False), flush=True)
        return summary
    finally:
        metrics_handle.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", choices=EXPERIMENTS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="optimizer updates; -1 for one full epoch")
    args = parser.parse_args(argv)
    run(args.exp, args.data, args.out, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
