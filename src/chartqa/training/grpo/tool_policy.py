"""Two-turn categorical GRPO over a frozen multimodal draft and a real calculator."""
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from chartqa.evaluation.chart_benchmarks import official_correct
from chartqa.evaluation.chart_metrics import answer_text, field
from chartqa.infrastructure.artifacts import by_id, read_json, read_jsonl, require, sha, write_json
from chartqa.infrastructure.runtime import ROOT
from chartqa.rewards.reward_v2 import grade_row
from chartqa.tools.calculator import execute
from chartqa.tools.router import question_text


def eligible(raw):
    return (field(raw, "calculation") or "none").strip().lower() != "none"


def prompt(question, raw, observation=None):
    text = ("<|im_start|>system\nChoose A or B only. Preserve the requested answer type and units.<|im_end|>\n"
            f"<|im_start|>user\nQuestion: {question}\nDraft: {raw}\n"
            "A: return draft. B: call calculator to verify the formula.<|im_end|>\n<|im_start|>assistant\n")
    if observation is not None:
        text += ("B<|im_end|>\n<|im_start|>user\nCalculator observation: " + observation +
                 "\nA: keep original answer. B: replace with calculator value. "
                 "Do not replace a comparison or label with an intermediate value.<|im_end|>\n<|im_start|>assistant\n")
    return text


def observe(question, raw):
    result = execute("T1", raw, question)
    return result.get("display_result", result["status"]), result["completion"]


class Policy:
    def __init__(self, base, adapter, train, temperature=1.5):
        from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
        from peft import PeftModel
        self.tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
        tokens = [self.tokenizer.encode(c, add_special_tokens=False) for c in ("A", "B")]
        require(all(len(t) == 1 for t in tokens), "action tokenization")
        self.actions = [t[0] for t in tokens]
        self.temperature = temperature
        backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
        self.model = PeftModel.from_pretrained(backbone, adapter, is_trainable=train)
        self.model.eval()  # disable dropout for on-policy likelihoods, gradients remain enabled
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        if train:
            require(sum(p.numel() for p in self.params) == 14966784, "unexpected trainable scope")
            self.initial = [p.detach().clone() for p in self.params]

    def logp(self, texts):
        batch = self.tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
        require(batch.input_ids.shape[1] <= 2560, "policy input length")
        logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, self.actions]
        return F.log_softmax(logits.float() / self.temperature, dim=-1)

    def drift(self):
        return sum((p.detach() - q).square().sum().item() for p, q in zip(self.params, self.initial)) ** .5


def canonical(question):
    """Remove benchmark-specific response instructions from the router input."""
    return question.split("\nIn the <answer>")[0].strip()


def groups_for_training(drafts, neutral=False):
    bundle = Path(str(drafts) + "_data")
    manifest = read_json(bundle / "manifest.json")
    require(read_json(drafts / "result.json")["exit_code"] == 0, "drafts incomplete")
    require(sha(bundle / "labels.jsonl") == manifest["labels"] and sha(bundle / "inputs.jsonl") == manifest["inputs"]
            and sha(drafts / "predictions.jsonl") == read_json(drafts / "drafts.json")["predictions"], "draft drift")
    labels = by_id(read_jsonl(bundle / "labels.jsonl"), "sample_id")
    predictions = by_id(read_jsonl(drafts / "predictions.jsonl"), "sample_id")
    groups = {}
    for x in read_jsonl(bundle / "inputs.jsonl"):
        sid = x["sample_id"]
        r = labels[sid]
        q = question_text(x["messages"][0]["content"])
        if neutral:
            q = canonical(q)
        raw = predictions[sid]["completion"]
        groups.setdefault(r["pair_id"] or sid, []).append((q, raw, r))
    require(len(labels) == len(predictions) == 1024 and len(groups) == 768, "training pool size")
    return [g for g in groups.values() if any(eligible(raw) for _, raw, _ in g)]


def correct(label, completion):
    if label["pair_id"]:
        return int(grade_row(label, completion)["answer"])
    return int(official_correct(label["answer"], answer_text(completion)))


def reward(scores, paired):
    # Each column is a complete trajectory across both counterfactual sides.
    return scores.mean(0) + (0.5 * scores.prod(0) if paired and len(scores) == 2 else 0.)


def objective(logp, ref, actions, advantages):
    log_ratio = logp - logp.detach()
    ratio = log_ratio.gather(1, actions).exp()
    gain = torch.minimum(ratio * advantages, ratio.clamp(.8, 1.2) * advantages)
    kl = (logp.exp() * (logp - ref)).sum(-1)
    return -gain + .04 * kl[:, None], kl


def rollout(policy, groups, reference, paired):
    items = [item for group in groups for item in group]
    states = [prompt(q, raw) for q, raw, _ in items]
    with torch.no_grad():
        first = policy.logp(states)
        calls = torch.multinomial(first.exp(), 8, replacement=True)
        for i, (_, raw, _) in enumerate(items):
            if not eligible(raw):
                calls[i].zero_()
        indices = calls.any(1).nonzero().flatten().tolist()
        second = {}
        for i in indices:
            q, raw, _ = items[i]
            obs, result = observe(q, raw)
            second[i] = (obs, result)
            states.append(prompt(q, raw, obs))
        accepts = torch.zeros_like(calls)
        if indices:
            next_lp = policy.logp(states[len(items):])
            accepts[indices] = torch.multinomial(next_lp.exp(), 8, replacement=True)
        accepts *= calls
        # A frozen reference table is built before the first optimizer step.
        ref = torch.stack([reference[s] for s in states])
        scores, traces = [], []
        for i, (_, raw, label) in enumerate(items):
            direct = correct(label, raw)
            obs, result = second.get(i, (None, raw))
            tool = correct(label, result)
            scores.append(direct + (tool - direct) * accepts[i].float())
            traces.append(dict(sample_id=label["sample_id"], observation=obs, call=calls[i].tolist(),
                               accept=accepts[i].tolist(), direct=direct, tool=tool))
        batches, advantages, offset = [], [], 0
        for g in groups:
            end = offset + len(g)
            gains = reward(torch.stack(scores[offset:end]), paired)
            sd = gains.std(unbiased=False)
            advantages.extend([(gains - gains.mean()) / (sd + 1e-4)] * len(g))
            batches.append(dict(rows=traces[offset:end], rewards=gains.tolist(), zero=sd.item() == 0,
                                pair=len(g) == 2, changed=g[-1][2].get("answer_changed")))
            offset = end
    return states, ref, calls, accepts, indices, torch.stack(advantages), batches


def optimize(policy, batch, optimizer, dynamic):
    states, ref, calls, accepts, indices, advantages, batches = batch
    keep = advantages.abs().sum(1) > 0 if dynamic else torch.ones_like(calls[:, 0], dtype=torch.bool)
    mask = keep[:, None].expand_as(calls)
    second_mask = calls[indices].bool() & mask[indices]
    all_mask = torch.cat((mask, second_mask))
    actions = torch.cat((calls, accepts[indices]))
    advantages = torch.cat((advantages, advantages[indices]))
    selected = all_mask.any(1).nonzero().flatten().tolist()
    if not selected:
        return None
    optimizer.zero_grad(set_to_none=True)
    total = all_mask.sum()
    kl = 0.
    for start in range(0, len(selected), 4):
        idx = selected[start:start+4]
        lp = policy.logp([states[i] for i in idx])
        loss, divergence = objective(lp, ref[idx], actions[idx], advantages[idx])
        ((loss * all_mask[idx]).sum() / total).backward()
        kl += (divergence.detach() * all_mask[idx].sum(1)).sum().item()
    norm = torch.nn.utils.clip_grad_norm_(policy.params, 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(grad_norm=norm.item(), kl=kl / total.item(), active_actions=total.item())


def train(dest, cfg):
    exp = cfg["experiment"]
    torch.manual_seed(exp["seed"])
    rng = random.Random(exp["seed"])
    drafts = Path(exp["drafts"])
    groups = groups_for_training(drafts, exp["neutral"])
    adapter = ROOT / cfg["model"]["adapters"]["H3"]
    require(sha(adapter / "adapter_model.safetensors") == read_json(drafts / "drafts.json")["adapter"], "initialization")
    policy = Policy(cfg["model"]["base"], adapter, True, cfg["training"]["temperature"])
    optimizer = torch.optim.AdamW(policy.params, lr=exp["lr"], weight_decay=0.)
    reference = {}
    states = []
    for g in groups:
        for q, raw, _ in g:
            states.extend([prompt(q, raw), prompt(q, raw, observe(q, raw)[0])])
    states = list(dict.fromkeys(states))
    with torch.no_grad():
        for i in range(0, len(states), 16):
            block = states[i:i+16]
            reference.update(zip(block, policy.logp(block).unbind(), strict=True))
    ref_hash = lambda: hashlib.sha256(torch.stack(list(reference.values())).cpu().numpy().tobytes()).hexdigest()
    frozen = ref_hash()
    print("reference", frozen, "groups", len(groups), flush=True)
    weights = [1.] * len(groups)
    if exp["screen"]:
        # This is a training-only counterfactual reward audit. No labels enter policy prompts.
        for i, g in enumerate(groups):
            if not any(correct(label, raw) != correct(label, observe(q, raw)[1]) for q, raw, label in g):
                weights[i] = 0.
        require(sum(weights) >= 4, "insufficient train contrasts")
        write_json(dest / "screen.json", dict(total=len(groups), contrasts=int(sum(weights)),
                                              sides=sum(map(len, groups))))
    step = attempts = 0
    with (dest / "online.jsonl").open("x") as f:
        while step < exp["steps"]:
            attempts += 1
            require(attempts <= exp["steps"] * 10, "insufficient informative groups")
            chosen = []
            while len(chosen) < 4:
                i = rng.choices(range(len(groups)), weights=weights)[0]
                if i not in chosen:
                    chosen.append(i)
            batch = rollout(policy, [groups[i] for i in chosen], reference, exp["paired"])
            if exp["dynamic"]:
                for i, row in zip(chosen, batch[-1]):
                    if exp["screen"]:
                        weights[i] = max(.1, .6 * weights[i] + .4 * (0. if row["zero"] else 2.))
                    else:
                        weights[i] = .12 if row["zero"] else 3.
            # Fixed-budget arms retain KL updates even when the task advantage vanishes.
            update = optimize(policy, batch, optimizer, exp["dynamic"] and not exp["screen"])
            step += int(update is not None)
            print(json.dumps(dict(step=step, attempt=attempts, groups=batch[-1], update=update),
                             allow_nan=False), file=f, flush=True)
            if update and (step % 25 == 0 or step == exp["steps"]):
                ckpt = dest / f"checkpoint-{step}"
                policy.model.save_pretrained(ckpt)
                torch.save(dict(optimizer=optimizer.state_dict(), weights=weights, rng=rng.getstate(),
                                cuda=torch.cuda.get_rng_state(), step=step), ckpt / "state.pt")
                print(step, update, flush=True)
    drift = policy.drift()
    require(drift > 0 and ref_hash() == frozen, "policy/reference verification")
    write_json(dest / "training.json", dict(steps=step, attempts=attempts, drift=drift, reference=frozen,
               train_groups=len(groups), paired_groups=sum(len(g) == 2 for g in groups),
               peak_reserved=torch.cuda.max_memory_reserved(), adapter=sha(ckpt / "adapter_model.safetensors")))
