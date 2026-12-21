"""Run the accepted T1 with user messages and raw completions only."""

import argparse
import re
from pathlib import Path
from time import perf_counter_ns

from chartqa.infrastructure.artifacts import read_jsonl, require, write_jsonl

from .calculator import execute
from chartqa.rewards.arithmetic import parse_expression
from chartqa.data.chart_records import PROMPT
from chartqa.evaluation.chart_metrics import STRUCTURE, answer_text, field, parse_evidence


SCALE = re.compile(r'(?i)(?:%|百分点|(?<![\w])(?:percent(?:age)?(?: points?)?|p\.p\.|pp|thousand|million|billion|trillion|[kmgbt]|usd|eur|gbp|dollars?|euros?|pounds?)(?![\w])|[$€£])')
UNRESOLVED = re.compile(r'(?i)\b(?:units?|currency|scale|using the chart.s units)\b')


def question_text(content):
    return content.removeprefix('<image>\n').removesuffix('\n' + PROMPT)


def parsed(completion):
    evidence = parse_evidence(field(completion, 'evidence'))
    formula = field(completion, 'calculation')
    answer = answer_text(completion)
    return {'evidence': {k: str(v) for k, v in evidence.items()} if evidence else None,
            'calculation': formula, 'answer': answer,
            'schema_compliant': bool(STRUCTURE.fullmatch(completion) and evidence and formula and field(completion, 'answer'))}


def tool_outcome(completion, question):
    started = perf_counter_ns()
    result = execute('T1', completion, question)
    duration = (perf_counter_ns() - started) / 1_000_000
    formula = field(completion, 'calculation')
    lhs, _, rhs = (formula or '').partition('=')
    candidate = bool(formula and formula.strip().casefold() != 'none')
    unsupported = False
    if candidate and result['status'] == 'parse_failure':
        try:
            parse_expression(lhs)
        except ValueError as error:
            unsupported = str(error).startswith('Unsupported')
        except ArithmeticError:
            pass
    suffix_present = bool(SCALE.search(rhs) or SCALE.search(answer_text(completion))) if candidate else False
    unit_context = bool(UNRESOLVED.search(question) or SCALE.search(question)) if candidate else False
    unit_diagnostic = ('explicit_model_unit_omitted' if result['status'] == 'success' and suffix_present else
                       'unit_not_explicit_in_expression' if unit_context and not suffix_present else None)
    return {**result, 'latency_ms': duration, 'has_formula_to_try': candidate, 'unsupported_expression_diagnostic': unsupported,
            'unit_diagnostic': unit_diagnostic, 'fallback': result['status'] not in ('success', 'no_arithmetic')}


def apply_file(inputs, raw, output):
    requests, completions = read_jsonl(inputs), read_jsonl(raw)
    require([r['sample_id'] for r in requests] == [r['sample_id'] for r in completions], 'T1 input sequence changed')
    rows = []
    for prompt, response in zip(requests, completions, strict=True):
        require(set(prompt) == {'sample_id', 'messages', 'images'} and len(prompt['messages']) == 1
                and prompt['messages'][0]['role'] == 'user', 'T1 expects gold-free inference requests')
        result = tool_outcome(response['completion'], question_text(prompt['messages'][0]['content']))
        rows.append({'sample_id': response['sample_id'], **result})
    write_jsonl(output, rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('raw', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    apply_file(a.inputs, a.raw, a.output)
