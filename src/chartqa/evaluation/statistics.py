"""Report paired differences under the pre-registered cluster bootstrap."""

from collections import defaultdict

import numpy as np

from chartqa.infrastructure.artifacts import require


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


FRESH_METRICS = {'answer_accuracy':'answer', 'calculation_accuracy':'calculation', 'equation_valid_accuracy':'equation_valid',
                 'evidence_accuracy':'evidence', 'grounded_formula_accuracy':'grounded_operands',
                 'format_accuracy':'format', 'operation_accuracy':'operation', 'normalized_exact_accuracy':'normalized_exact'}


def paired_metric(before, after, cluster_field, policy):
    require(before.keys() == after.keys(), 'Paired metric identity mismatch')
    points = defaultdict(lambda: [0.0,0.0,0])
    changes = {'improved': [], 'regressed': [], 'unchanged': 0}
    for sid, (old, cluster) in before.items():
        new, other = after[sid]
        require((old is None) == (new is None) and cluster == other, 'Paired metric scope mismatch')
        if old is None:
            continue
        cell = points[cluster]
        cell[0] += old
        cell[1] += new
        cell[2] += 1
        if new == old:
            changes['unchanged'] += 1
        else:
            changes['improved' if new > old else 'regressed'].append(sid)
    if not points:
        return {'denominator': 0, 'clusters': 0, 'cluster_field': cluster_field, 'before': None, 'after': None,
                'delta': None, 'ci95': None, **changes}
    table = np.array([points[k] for k in sorted(points)], dtype=np.float64)
    size = len(table)
    rng = np.random.default_rng(policy['seed'])
    weights = rng.multinomial(size, np.full(size,1/size), size=policy['repeats'])
    draws = (weights @ (table[:,1] - table[:,0])) / (weights @ table[:,2])
    sums = table.sum(axis=0)
    return {'denominator': int(sums[2]), 'clusters': size, 'cluster_field': cluster_field, 'before': float(sums[0]/sums[2]),
            'after': float(sums[1]/sums[2]), 'delta': float((sums[1]-sums[0])/sums[2]),
            'ci95': list(map(float,np.quantile(draws,[.025,.975]))), **changes}


def as_pairs(rows):
    pairs = group(rows,'pair_id')
    require(all(len(p) == 2 and len({r['family_id'] for r in p}) == 1 for p in pairs.values()), 'Paired cluster is incomplete')
    return {pid:(all(r['grade']['answer'] for r in pair),pair[0]['family_id']) for pid,pair in pairs.items()}


def compare(before, after, split, policy):
    require([x['sample_id'] for x in before] == [x['sample_id'] for x in after], 'Comparison identity drift')
    identical = sum(a['completion'] == b['completion'] for a,b in zip(before,after,strict=True))
    common = {'text_identical': {'count': identical, 'rows':len(before), 'rate':identical/len(before)}}
    if split != 'B':
        records = [{r['sample_id']:(r['official_score'],r['image_cluster']) for r in x} for x in (before,after)]
        return {**common,'official_score':paired_metric(*records,'decoded_image_hash',policy)}
    scopes = {}
    for name in (None, 'share','growth','mean','above_mean','total_gap','top_gap','subtract','sum'):
        a,b = [[r for r in x if name is None or r['operation']==name] for x in (before,after)]
        result = {'pair_accuracy': paired_metric(as_pairs(a),as_pairs(b),'family_id',policy)}
        for metric,key in FRESH_METRICS.items():
            values = [{r['sample_id']:(r['grade'][key],r['family_id']) for r in x} for x in (a,b)]
            result[metric] = paired_metric(*values,'family_id',policy)
        if name is None:
            common['overall'] = result
        else:
            scopes[name] = result
    return {**common, 'arithmetic_operations':scopes}
