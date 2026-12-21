"""Weight tokenizer-aligned arithmetic targets using Swift's shifted token loss."""

import json
import re
from itertools import islice
import os

import torch
from transformers import TrainerCallback

from chartqa.infrastructure.artifacts import read_json, require
from pathlib import Path


FIELDS = ('other', 'calculation_rhs', 'answer_content')
TARGET_SUFFIX = '<|im_end|>\n'
SCHEMA = re.compile(r'<evidence>[^\n]*</evidence>\n<calculation>(?P<calc>[^\n]+)</calculation>\n<answer>(?P<answer>[^\n]+)</answer>')


def token_layout(tokenizer, completion):
    structure = SCHEMA.fullmatch(completion)
    require(structure is not None and '<|' not in completion, 'Unexpected assistant target schema')
    encoded = tokenizer(completion + TARGET_SUFFIX, add_special_tokens=False, return_offsets_mapping=True)
    spans = {}
    calc = structure['calc']
    require(calc == 'none' or calc.count('=') == 1, 'Unrecognized arithmetic target')
    if calc != 'none':
        rhs = structure.start('calc') + calc.index('=') + 1
        spans = {2: (rhs, structure.end('calc')), 3: structure.span('answer')}
    fields, boundaries = [], []
    for start, stop in encoded['offset_mapping']:
        text = completion[start:stop]
        matched = [code for code, (a, b) in spans.items() if start < b and a < stop and text.strip()]
        if matched:
            code, = matched
            a, b = spans[code]
            crossed = (start < a and completion[start:a].strip()) or (stop > b and completion[b:stop].strip())
            if crossed:
                boundaries.append({'field': FIELDS[code - 1], 'start': start, 'stop': stop, 'text': text})
            fields.append(1 if crossed else code)
        else:
            fields.append(1)
    require(not spans or set(spans).issubset(fields), 'Arithmetic target loses a supervised field')
    return tuple(encoded['input_ids']), tuple(fields), boundaries


def field_ids(batch, token_map):
    labels = batch['labels']
    ids = batch['input_ids']
    supervised = labels.ne(-100)
    attention = batch.get('attention_mask', torch.ones_like(labels)).bool()
    require(not supervised[:, 0].any().item() and not (supervised & (~attention | ids.eq(151655))).any().item(),
            'First-token shift, visual or padding mask changed')
    result = torch.zeros_like(labels)
    for index, row in enumerate(labels):
        valid = supervised[index]
        key = tuple(row[valid].tolist())
        require(key in token_map and torch.equal(row[valid], ids[index][valid]), 'Actual assistant label IDs differ from audited tokenizer offsets')
        result[index, valid] = torch.tensor(token_map[key], device=result.device, dtype=result.dtype)
    return result


def add_scales(batches, token_map, scale, gather, device):
    local = torch.zeros((), device=device, dtype=torch.long)
    for batch in batches:
        require('loss_scale' not in batch, 'Unexpected pre-existing Swift loss weights')
        fields = field_ids(batch, token_map)
        batch['phase5_fields'] = fields
        batch['loss_scale'] = fields.ne(0).long() + (scale - 1) * fields.ge(2).long()
        local += batch['loss_scale'].sum().to(device)
    total = gather(local).sum()
    require(total.item() > 0, 'No supervised weight for the accumulated batch')
    return total


class FieldLog(TrainerCallback):
    def __init__(self, dest, rank):
        self.path = dest / f'weighted-fields-rank-{rank}.jsonl'
        self.next = []

    def on_step_end(self, args, state, control, **kwargs):
        require(len(self.next) == args.gradient_accumulation_steps, 'Unexpected number of accumulation microbatches')
        totals = torch.stack(self.next).sum(0).cpu().tolist()
        fields = {name: {'tokens': int(n), 'weight_sum': int(w), 'cross_entropy_sum': ce,
                         'cross_entropy_mean': ce / n if n else None}
                  for name, (n, w, ce) in zip(FIELDS, totals, strict=True)}
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'step': state.global_step, 'fields': fields}, allow_nan=False) + '\n')
        self.next.clear()


def install(trainer, dest, mode):
    require(mode in {'ones', 'weighted'} and not trainer.template.padding_free and trainer.template.sequence_parallel_size == 1
            and trainer.model_accepts_loss_kwargs and trainer.args.average_tokens_across_devices
            and not trainer.get_use_logits_to_keep(), 'Unexpected Swift loss path')
    token_map = {tuple(ids): fields for ids, fields in read_json(Path(os.environ['CHARTQA_PHASE5_TOKEN_MAP']))}
    scale = 2 if mode == 'weighted' else 1
    monitor = FieldLog(dest, trainer.args.process_index)
    trainer.add_callback(monitor)
    original_loss = trainer.compute_loss

    def get_batch_samples(epoch_iterator, num_batches, device):
        # Transformers' prediction_step calls _get_num_items_in_batch directly.
        # Only the training iterator attaches weights, including the first batch after evaluation.
        batches = list(islice(epoch_iterator, num_batches))
        total = add_scales(batches, token_map, scale, trainer.accelerator.gather, device) if batches else None
        return batches, total

    def compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
        fields = inputs.pop('phase5_fields', None)
        if fields is None:
            return original_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        require(model.training and num_items_in_batch is not None, 'Weighted masks must require training and a global denominator')
        weights = torch.roll(inputs['loss_scale'], -1, dims=-1)
        loss, outputs = original_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        shifted = torch.roll(fields, -1, dims=-1)
        token_loss = outputs.loss.detach().reshape_as(shifted)
        with torch.no_grad():
            totals = []
            for code in range(1, len(FIELDS) + 1):
                matches = shifted.eq(code)
                weight = scale if code >= 2 else 1
                count = matches.sum()
                totals.append(torch.stack((count, (weights * matches).sum(), (token_loss * matches).sum() / weight)))
            monitor.next.append(torch.stack(totals))
        return (loss, outputs) if return_outputs else loss

    trainer.get_batch_samples = get_batch_samples
    trainer.compute_loss = compute_loss
