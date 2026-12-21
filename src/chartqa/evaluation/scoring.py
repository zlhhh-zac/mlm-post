import sys
from importlib.util import module_from_spec, spec_from_file_location
from statistics import mean

from chartqa.infrastructure.artifacts import by_id, require, sha
from chartqa.infrastructure.runtime import ROOT
from chartqa.rewards.reward_v2 import grade_row
from chartqa.tools.router import parsed
from .statistics import group
from .chart_benchmarks import official_correct
from .chart_metrics import grade_sample


def assert_signature(entry):
    path = ROOT / entry["path"]
    require(sha(path) == entry["sha256"], "Scorer artifact differs")
    return path


def count(values):
    observed = [v for v in values if v is not None]
    return {'correct': sum(observed), 'total': len(observed), 'accuracy': mean(observed) if observed else None}


def fresh_rows(gold, completions, pairs):
    by_pair = group(gold,'pair_id')
    require(set(by_pair)==set(pairs) and all(len(v)==2 and {r['variant_type'] for r in v}=={'original','counterfactual'} for v in by_pair.values()), 'Frozen pair topology differs')
    left = {p:next(r for r in items if r['variant_type']=='original') for p,items in by_pair.items()}
    replies = by_id(completions,'sample_id')
    require(replies.keys()=={r['sample_id'] for r in gold}, 'Fresh predictions absent')
    output=[]
    for g in gold:
        row = replies[g['sample_id']]
        completion = row['completion']
        mark = grade_row(g,completion)
        pair = pairs[g['pair_id']]
        require(pair['operation']==g['operation'] and pair['scope']==g['intervention_scope'] and pair['effect']==g['answer_changed'], 'Fresh pair metadata drift')
        stale = grade_row(left[g['pair_id']],completion)['answer'] if pair['effect'] and g['variant_type']=='counterfactual' else None
        failures = [k for k,v in [('answer',not mark['answer']),('format',not mark['format']),('evidence',not mark['evidence']),
                    ('operation',mark['operation'] is False),('formula_binding',mark['grounded_operands'] is False),
                    ('invalid_equation',mark['equation_valid'] is False),('calculation',mark['calculation'] is False),
                    ('inconsistent_final',mark['agrees_with_final'] is False),('unexpected_arithmetic',mark['no_arithmetic'] is False),
                    ('incompatible_numeric_answer',mark['gold_magnitude'] is not None and mark['prediction_magnitude'] is None),
                    ('stale_original_answer',stale is True),('length_limit',row.get('finish_reason')=='length')] if v]
        output.append({**row, **{k:g[k] for k in ('sample_id','pair_id','family_id','source_group_id','chart_type','source_kind',
                           'operation','variant_type','intervention_scope','supervision_unit','answer_type','question','answer','evidence','calculation','image')},
                       'prediction':parsed(completion),'grade':mark,'legacy':grade_sample(g,completion),'errors':failures,
                       'answer_effect':'changed' if pair['effect'] else 'preserved',
                       'intervention':'single_target' if pair['scope']=='single_cell' else 'complex','stale_answer':stale})
    pair_ok = {p:all(r['grade']['answer'] for r in rows) for p,rows in group(output,'pair_id').items()}
    return [{**r,'pair_correct':pair_ok[r['pair_id']]} for r in output]


def open_author(lock):
    if "anls_wheel" in lock["grading"]:
        wheel = str(assert_signature(lock["grading"]["anls_wheel"]))
        if wheel not in sys.path:
            sys.path.insert(0, wheel)
    spec = spec_from_file_location('official_chartqapro',assert_signature(lock['grading']['author_scorer']))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_predictions_chartqapro


def public_grade(split, gold, completions, pixels, official, excluded):
    by_sample = by_id(completions,'sample_id')
    require(by_sample.keys()=={r['sample_id'] for r in gold},'Public predictions absent')
    result, author_rows = [], []
    for row in gold:
        prediction = by_sample[row['sample_id']]
        decoded = parsed(prediction['completion'])
        answer = decoded['answer']
        if split=='A':
            score, expected = int(official_correct(row['answer'],answer)), row['answer']
            label = row['subset']
        else:
            official_row = {**{k:row[k] for k in ('Answer','Question Type','Year')},'prediction':answer}
            score = official([official_row])['Overall']
            author_rows.append(official_row)
            expected, label = row['Answer'][-1], row['Question Type']
        flags = [k for k,v in [('empty_extracted_answer',not answer),('below_full_official_score',score<1),
                               ('length_limit',prediction.get('finish_reason')=='length')] if v]
        result.append({**prediction,'image':row['image'],'image_cluster':pixels[row['image']],
                       'subset':label,'gold_answer':expected,'prediction':decoded,'official_score':score,
                       'gold_metrics':{'evidence':None,'formula_binding':None,'calculation':None,'pair':None},'errors':flags})
    reference = official(author_rows) if split=='C' else None
    report = {'overall':count(x['official_score'] for x in result), 'strata':{k:count(x['official_score'] for x in z) for k,z in group(result,'subset').items()},
              'full_score':sum(r['official_score']==1 for r in result),'partial_score':sum(0<r['official_score']<1 for r in result),
              'zero_score':sum(r['official_score']==0 for r in result), 'schema_compliance':count(r['prediction']['schema_compliant'] for r in result),
              'unsupported_gold_metrics':{'pair_accuracy':None,'evidence_accuracy':None,'grounded_formula_accuracy':None,'calculation_accuracy':None},
              'registered_sensitivity':count(r['official_score'] for r in result if r['sample_id'] not in excluded)}
    if reference is not None:
        require(abs(reference['Overall']-report['overall']['accuracy']) < 1e-12 and all(abs(reference[k]-v['accuracy']) < 1e-12 for k,v in report['strata'].items()),'ChartQAPro author aggregate and item grades disagree')
    return result,report
