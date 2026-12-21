"""Audited online GRPO on the installed ms-swift trainer, initialized from a frozen SFT adapter."""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from chartqa.infrastructure.artifacts import by_id, now, read_json, read_jsonl, require, sha, write_json, write_jsonl

import torch
from accelerate.utils import gather_object
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from swift.pipelines.train.rlhf import SwiftRLHF
from swift.rewards import ORM, orms
from transformers import TrainerCallback
from trl.trainer import disable_dropout_in_model

from chartqa.training import qwen_template
from chartqa.rewards.reward_v2 import components, grade_row


CONFIG = read_json(os.environ['CHARTQA_CONFIG'])
EXP = CONFIG['experiment']
MODEL = CONFIG['model']['base']
H3 = Path(os.environ['CHARTQA_ROOT']) / CONFIG['model']['adapters'].get(EXP['adapter'], EXP['adapter'])
ADAPTER_SHA = sha(H3 / 'adapter_model.safetensors')
WEIGHTS = CONFIG['rewards']
REWARDS = ('answer', 'evidence', 'calculation', 'format')
FLAGS = CONFIG['training']['swift']
GROUP_SIZE = FLAGS['num_generations']
ACCUMULATION = FLAGS['gradient_accumulation_steps']
COMPLETIONS = EXP['gpus'] * FLAGS['per_device_train_batch_size'] * ACCUMULATION
require(GROUP_SIZE > 1 and COMPLETIONS % GROUP_SIZE == 0, 'Incomplete rollout group')
LABELS = {}


@lru_cache(maxsize=2048)
def score(sid, completion):
    require(sid in LABELS and isinstance(completion, str), 'Reward lookup did not receive the typed ID and raw answer')
    result = grade_row(LABELS[sid], completion)
    return result, components(result)


class Reward(ORM):
    component = ''

    def __call__(self, completions, sample_id, **kwargs):
        return [score(sid, response)[1][self.component] for sid, response in zip(sample_id, completions, strict=True)]


for name in REWARDS:
    orms[f'chartqa_v3_{name}'] = type(f'ChartQA{name.title()}Reward', (Reward,), {'component': name})


def state_dict(model, adapter):
    return {name: tensor.detach().cpu().contiguous() for name, tensor in get_peft_model_state_dict(model, adapter_name=adapter).items()}


def fingerprint(tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        digest.update(name.encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def freeze_reference(model):
    for name, p in model.named_parameters():
        if '.ref_adapter.' in name:
            p.requires_grad_(False)


def finite(tensor, name):
    require(torch.isfinite(tensor).all().item(), f'Nonfinite {name}')


class Observer(TrainerCallback):
    def __init__(self, trainer, dest, policy, reference):
        self.trainer = trainer
        self.dest = dest
        self.checkpoint_fp = policy
        self.initial, self.reference = policy, reference
        self.norm = None
        self.previous = policy
        self.started = perf_counter()
        self.updated = 0
        self.rank = trainer.args.process_index
        self.steps = dest / f'optimizer-rank{self.rank}.jsonl'

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        if state.global_step:
            self.initial = self.previous = fingerprint(state_dict(self.trainer.model, 'default'))
            require(self.initial == self.checkpoint_fp, 'Restored policy mismatch')
            require(fingerprint(state_dict(self.trainer.model, 'ref_adapter')) == self.reference, 'Reference drift on resume')
        expected = {id(p) for p in model.parameters() if p.requires_grad}
        observed = {id(p) for group in optimizer.param_groups for p in group['params']}
        require(observed == expected, 'Optimizer is not isolated to the active LoRA or started from old state')

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        require(grads and self.norm is not None and math.isfinite(self.norm), 'Missing or nonfinite LoRA gradients')
        require(torch.stack([torch.isfinite(g).all() for g in grads]).all().item(), 'Nonfinite LoRA gradient')

    def on_step_end(self, args, state, control, model=None, **kwargs):
        active = fingerprint(state_dict(self.trainer.model, 'default'))
        changed = active != self.previous
        self.updated += changed
        self.previous = active
        row = {'step': state.global_step, 'active_tensor_fingerprint': active, 'optimizer_changed_weights': changed,
               'grad_norm_preclip': self.norm, 'elapsed_seconds': perf_counter() - self.started,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
        with self.steps.open('a', encoding='utf-8') as log:
            log.write(json.dumps(row, allow_nan=False) + '\n')
        self.norm = None

    def on_train_end(self, args, state, control, **kwargs):
        require(self.updated > 0 and self.previous != self.initial and state.global_step == state.max_steps, 'Training did not complete a real policy update')
        require(fingerprint(state_dict(self.trainer.model, 'ref_adapter')) == self.reference, 'Reference adapter changed')


def observe(trainer, dest, track):
    model = trainer.model
    disable_dropout_in_model(model)
    trainer.args.disable_dropout = True
    model.set_adapter('default')
    freeze_reference(model)
    archived = load_file(str(H3 / 'adapter_model.safetensors'))
    resumed = FLAGS.get('resume_from_checkpoint')
    policy = load_file(str(Path(resumed) / 'adapter_model.safetensors')) if resumed else archived
    active, reference = state_dict(model, 'default'), state_dict(model, 'ref_adapter')
    audit = {'counts': [len(x) for x in (archived, active, reference)],
             'first_keys': [next(iter(x), '') for x in (archived, active, reference)],
             'active_missing': sorted(archived.keys() - active.keys())[:3], 'reference_missing': sorted(archived.keys() - reference.keys())[:3],
             'active_extra': sorted(active.keys() - archived.keys())[:3], 'reference_extra': sorted(reference.keys() - archived.keys())[:3]}
    both = sorted(archived.keys() & active.keys() & reference.keys())
    for name in both[:2]:
        audit[name] = {'dtypes': [str(y[name].dtype) for y in (archived, active, reference)],
                       'policy_delta': float((active[name].float() - policy[name].float()).abs().max()),
                       'ref_delta': float((reference[name].float() - archived[name].float()).abs().max())}
    require(active.keys() == reference.keys() == archived.keys() == policy.keys() and all(torch.equal(active[k], policy[k]) for k in archived),
            'Policy differs from expected starting checkpoint')
    if any(not torch.equal(reference[k], archived[k]) for k in archived):
        # Swift loads the second adapter into a BF16 base before PEFT upcasts it. Restore the exact saved FP32 values.
        load = set_peft_model_state_dict(model, archived, adapter_name='ref_adapter')
        require(not load.unexpected_keys, 'Unexpected keys when restoring the exact reference')
        audit['explicit_reference_reload'] = True
        reference = state_dict(model, 'ref_adapter')
    require(all(torch.equal(archived[k], reference[k]) for k in archived), 'Reference differs after restoring archived FP32 tensors')
    require(all(getattr(model.peft_config['default'], k) == getattr(model.peft_config['ref_adapter'], k)
                for k in ('r', 'lora_alpha', 'target_modules', 'use_rslora')), 'Reference adapter scaling or scope differs')
    audit['exact_reference_after_reload'] = True
    if trainer.args.process_index == 0:
        write_json(dest / 'initial_weight_audit.json', audit)
    parameters = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    require(parameters and all('language_model' in k and '.lora_' in k and '.default.' in k for k in parameters), 'Unexpected trainable weights')
    args = trainer.args
    require(trainer.ref_model is None and trainer.ref_adapter_name == 'ref_adapter' and trainer.engine.model is model,
            'Reference or online generation did not bind the live LoRA model')
    require(args.world_size == EXP['gpus'] and args.gradient_accumulation_steps == ACCUMULATION and args.steps_per_generation == ACCUMULATION
            and args.generation_batch_size == COMPLETIONS and args.num_generations == GROUP_SIZE and args.num_iterations == 1
            and args.scale_rewards == 'group' and not args.dynamic_sample and args.loss_type == 'grpo', 'Actual GRPO grouping differs')
    initial_fp, reference_fp = fingerprint(active), fingerprint(reference)
    observer = Observer(trainer, dest, initial_fp, reference_fp)
    trainer.add_callback(observer)
    torch.cuda.reset_peak_memory_stats()
    if args.process_index == 0:
        write_json(dest / 'initialization.json', {'track': track, 'H3_adapter_sha256': ADAPTER_SHA, 'current': initial_fp, 'reference': reference_fp,
            'same_adapter_as_H3_at_tensor_level': initial_fp == reference_fp, 'resume': resumed, 'trainable_parameters': parameters, 'trainable_total': sum(parameters.values()),
            'reference_requires_grad': any(p.requires_grad for n, p in model.named_parameters() if '.ref_adapter.' in n),
            'engine_reuses_live_policy_model': True, 'prompt_batch': COMPLETIONS // GROUP_SIZE, 'completion_batch': COMPLETIONS})
        write_json(dest / 'effective_training_args.json', args.to_dict())
    del archived, policy, active, reference

    native_ref, native_loss = trainer.null_ref_context, trainer.compute_loss
    native_prepare, native_adv = trainer._prepare_batch_inputs, trainer._compute_advantages
    native_infer, native_clip = trainer._engine_infer, trainer.accelerator.clip_grad_norm_

    @contextmanager
    def reference_context():
        with native_ref():
            freeze_reference(model)
            require(model.active_adapter == 'ref_adapter', 'Reference forward picked the wrong adapter')
            yield

    def infer(infer_requests, *a, **k):
        require(trainer.engine.model is model and model.active_adapter == 'default', 'Online generation selected stale policy')
        require(all(not request.data_dict and [m['role'] for m in request.messages] == ['system', 'user']
                    and len(request.images) == 1 for request in infer_requests), 'Reward metadata or assistant text reached rollout')
        require(fingerprint(state_dict(model, 'default')) == observer.previous, 'Generation fingerprint differs from latest optimizer state')
        return native_infer(infer_requests, *a, **k)

    mask_checks = []

    def prepare(samples):
        batches = native_prepare(samples)
        mask_checks.clear()
        require(len(batches) == len(samples) == ACCUMULATION, 'Wrong local microbatch count')
        for item, sample in zip(batches, samples, strict=True):
            batch = item['grpo_batch']
            mask = batch.completion_mask
            expected = len(sample.response_token_ids)
            require(mask.ndim == 2 and mask.sum().item() == expected and 0 < expected <= FLAGS['max_completion_length']
                    and batch.old_per_token_logps.shape == batch.ref_per_token_logps.shape == mask.shape, 'Completion mask or causal logp alignment failed')
            require(sample.encoded['labels'].count(-100) >= 504 and 'pixel_values' in item['model_inputs'], 'Prompt/vision mask missing')
            old, ref = batch.old_per_token_logps[mask], batch.ref_per_token_logps[mask]
            finite(old, 'old policy log probability')
            finite(ref, 'reference log probability')
            delta = float((old - ref).abs().max())
            if trainer.state.global_step == 0:
                require(delta <= 1e-5, 'H3 forward differs from its frozen reference before any update')
            mask_checks.append({'completion_tokens': expected, 'masked_input_tokens': sample.encoded['labels'].count(-100),
                                'old_mean_logp': float(old.mean()), 'reference_mean_logp': float(ref.mean()), 'max_abs_logp_difference': delta})
        return batches

    def advantages(samples, rewards, batches):
        value = native_adv(samples, rewards, batches)
        finite(value, 'group advantage')
        local = []
        for s, mask in zip(samples, mask_checks, strict=True):
            sid, text = s.extra['sample_id'], s.messages[-1]['content']
            grade, component = score(sid, text)
            local.append({'sample_id': sid, 'request_id': s.request_id, 'completion': text, 'token_ids': s.response_token_ids,
                          'finish_reason': s.finish_reason, 'grade': grade, 'reward_components': component, **mask})
        all_rows = gather_object(local)
        require(len(all_rows) == len(value) == COMPLETIONS, 'Grouped distributed rollout size differs')
        rewards_cpu = rewards.detach().cpu().tolist()
        adv = value.detach().cpu().tolist()
        groups = []
        for offset in range(0, COMPLETIONS, GROUP_SIZE):
            chunk = all_rows[offset:offset + GROUP_SIZE]
            sid = chunk[0]['sample_id']
            require(len({x['sample_id'] for x in chunk}) == 1 and len({x['request_id'] for x in chunk}) == GROUP_SIZE, 'Prompt group crossed images or dispersed across batch')
            expected = [sum(r['reward_components'][name] * WEIGHTS[name] for name in REWARDS) for r in chunk]
            center = sum(expected) / GROUP_SIZE
            std = (sum((x - center)**2 for x in expected) / (GROUP_SIZE - 1))**.5
            for i, row in enumerate(chunk, offset):
                require(rewards_cpu[i] == [row['reward_components'][name] for name in REWARDS], 'Swift reward aggregation differs from the isolated scorer')
                target = (expected[i-offset] - center) / (std + 1e-4)
                if len(set(expected)) == 1:
                    require(abs(adv[i]) < .005, 'Material advantage in constant reward group')
                    value[i] = 0.0
                else:
                    require(abs(adv[i] - target) < 5e-5, 'Swift group standardization discrepancy')
                row.update(reward=expected[i-offset], advantage=float(value[i].item()))
            groups.append({'sample_id': sid, 'operation': LABELS[sid]['operation'], 'reward_std': std,
                           'correct': sum(r['grade']['answer'] for r in chunk), 'zero_variance': len(set(expected)) == 1,
                           'nonzero_advantage_responses': sum(r['advantage'] != 0 for r in chunk), 'responses': chunk})
        if args.process_index == 0:
            with (dest / 'online_rollouts.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps({'policy_step': trainer.state.global_step, 'upcoming_optimizer_step': trainer.state.global_step + 1,
                                      'active_tensor_fingerprint': observer.previous, 'groups': groups}, ensure_ascii=False, allow_nan=False) + '\n')
        return value

    def loss(*a, **k):
        result = native_loss(*a, **k)
        finite(result[0] if isinstance(result, tuple) else result, 'GRPO loss')
        return result

    def clip(*a, **k):
        result = native_clip(*a, **k)
        observer.norm = float(result)
        require(math.isfinite(observer.norm), 'Nonfinite pre-clip norm')
        return result

    trainer.null_ref_context, trainer._engine_infer = reference_context, infer
    trainer._prepare_batch_inputs, trainer._compute_advantages = prepare, advantages
    trainer.compute_loss, trainer.accelerator.clip_grad_norm_ = loss, clip


def launch(run, dest, track):
    label_file = 'smoke_train_manifest.json' if track == 'smoke' else 'grpo_train_manifest.json'
    bundle = run / ('smoke-data' if track == 'smoke' else 'grpo-train-data')
    manifest = read_json(run / label_file)
    lock = read_json(bundle / 'sampling_lock.json')
    require(FLAGS['temperature'] == lock['sampling']['temperature'], 'Sampling lock differs from config')
    require(lock['sampling'] == read_json(run / 'screening_policy.json')['sampling'] and sha(bundle / 'inputs.jsonl') == manifest['inputs_sha256']
            and sha(bundle / 'reward_labels.private.jsonl') == manifest['labels_sha256']
            and sha(bundle / 'sampling_lock.json') == manifest['image_index_sha256'], 'Training split or temperature drift')
    LABELS.update(by_id(read_jsonl(bundle / 'reward_labels.private.jsonl'), 'sample_id'))
    rows = read_jsonl(bundle / 'inputs.jsonl')
    require(len(rows) == len(LABELS) == manifest['rows'], 'Input/label split coverage differs')
    for row in rows:
        require(set(row) == {'sample_id', 'messages', 'images'} and len(row['messages']) == len(row['images']) == 1 and row['messages'][0]['role'] == 'user', 'Gold-free input contract failed')
        image = row['images'][0]
        file = (bundle / image).resolve()
        require(file.is_relative_to(bundle) and sha(file) == lock['image_sha256'][image] and row['sample_id'] in LABELS, 'Wrong image or private label')
        row['images'] = [str(file)]
    os.environ['SWIFT_MEDIA_ALLOWED_DIRS'] = str(bundle)
    rank = int(os.environ['RANK'])
    wire = dest / f'wire-rank{rank}.jsonl'
    write_jsonl(wire, rows)
    require(FLAGS['tuner_type'] == 'lora' and not FLAGS['use_vllm'] and not FLAGS.get('merge_lora'), 'Expected Transformers rollout with LoRA')
    flags = {key: str(v).lower() if isinstance(v, bool) else str(v) for key, v in FLAGS.items()}
    flags.update(model=str(MODEL), dataset=str(wire), adapters=str(H3), ref_adapters=str(H3),
                 output_dir=str(dest / 'checkpoints'), temperature=str(lock['sampling']['temperature']))
    argv = [v for k, value in flags.items() if value is not None for v in (f'--{k}', value)]
    argv += ['--reward_funcs', *(f'chartqa_v3_{name}' for name in REWARDS), '--reward_weights', *(str(WEIGHTS[k]) for k in REWARDS)]
    if rank == 0:
        write_json(dest / 'training_cli.json', {'command': argv, 'started_at': now(), 'manifest_sha256': sha(run / label_file),
                     'sampling': lock['sampling'], 'worker_sha256': sha(Path(__file__))})

    class AuditedGRPO(SwiftRLHF):
        def train(self, trainer):
            observe(trainer, dest, track)
            return super().train(trainer)

    AuditedGRPO(argv).main()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('mode', choices=('smoke','pilot'))
    a = p.parse_args()
    launch(a.run, a.dest, a.mode)
