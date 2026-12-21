"""Allocate chart families before constructing any questions or variants."""

import random
from collections import Counter, defaultdict
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from chartqa.data.chart_interventions import STRATEGIES, allowed_values
from chartqa.data.chart_questions import TASKS
from chartqa.data.chart_spec import CHART_TYPES, synthetic_chart


PROFILES = {
    "pilot": {"sft": 2000, "validation": 200, "test": 800, "grpo_candidates": 2400, "grpo": 800},
    "formal": {"sft": 8000, "validation": 600, "test": 1600, "grpo_candidates": 6000, "grpo": 2000},
}
CHART_WEIGHTS = (30, 20, 20, 10, 10, 10)
SFT_QUESTION_WEIGHTS = (20, 10, 15, 20, 15, 10, 10)
FORMAL_SFT_ARITHMETIC_PAIRS = {"subtract": 250, "sum": 250, "mean": 300}
GRPO_QUESTION_WEIGHTS = (5, 5, 15, 25, 20, 10, 20)
SFT_EDIT_WEIGHTS = (25, 25, 20, 15, 15)
GRPO_EDIT_WEIGHTS = (30, 30, 10, 15, 15)
ROLES = ("sft", "validation", "test", "grpo_candidates")


def quota(total, labels, weights):
    denominator = sum(weights)
    quotients = [divmod(total * weight, denominator) for weight in weights]
    counts = [quotient for quotient, _ in quotients]
    left = total - sum(counts)
    for index in sorted(range(len(labels)), key=lambda i: (-quotients[i][1], i))[:left]:
        counts[index] += 1
    return dict(zip(labels, counts, strict=True))


def chart_quota(profile, role):
    return quota(PROFILES[profile][role] // 4, CHART_TYPES, CHART_WEIGHTS)


def pair_quotas(profile, role):
    pair_count = PROFILES[profile][role] // 2
    grpo = role == "grpo_candidates"
    questions = quota(pair_count, TASKS, GRPO_QUESTION_WEIGHTS if grpo else SFT_QUESTION_WEIGHTS)
    modifications = quota(pair_count, STRATEGIES, GRPO_EDIT_WEIGHTS if grpo else SFT_EDIT_WEIGHTS)
    sensitivity = quota(pair_count, (True, False), (75, 25))
    return questions, modifications, sensitivity


def source_allocation(pools, counts, fraction):
    allocation = {role: {} for role in ROLES}
    for kind in CHART_TYPES:
        capacities = [counts[role][kind] for role in ROLES]
        share = quota(min(len(pools[kind]), round(sum(capacities) * fraction)), ROLES, capacities)
        for role in ROLES:
            allocation[role][kind] = share[role]
    for role in ROLES:
        wanted = round(sum(counts[role].values()) * fraction)
        for kind in CHART_TYPES:
            capacity = min(len(pools[kind]) - sum(row[kind] for row in allocation.values()),
                           counts[role][kind] - allocation[role][kind])
            addition = max(0, min(capacity, wanted - sum(allocation[role].values())))
            allocation[role][kind] += addition
    return allocation


def allocate_families(charts, profile, seed, real_fraction):
    # Allocate the maximum counts once so pilot and formal releases preserve family membership.
    pools = defaultdict(list)
    seen = set()
    source_tables = set()
    for chart in charts:
        if chart.family_id in seen:
            raise ValueError(f"Repeated library family {chart.family_id}")
        seen.add(chart.family_id)
        source_tables.add(chart.source["table_fingerprint"])
        source_tables.add(chart.source["rendered_table_fingerprint"])
        if allowed_values(chart, chart.values):
            pools[chart.chart_type].append(chart)
    rng = random.Random(seed)
    for candidates in pools.values():
        rng.shuffle(candidates)
    formal_counts = {role: chart_quota("formal", role) for role in ROLES}
    planned_real = source_allocation(pools, formal_counts, real_fraction)
    selection = {}
    for role_index, role in enumerate(ROLES):
        planned_counts = formal_counts[role]
        pilot_counts = chart_quota(profile, role)
        picked = []
        serial = role_index * 100_000
        for kind in CHART_TYPES:
            take_real = planned_real[role][kind]
            choices = [pools[kind].pop() for _ in range(take_real)]
            synthetic = []
            for _ in range(planned_counts[kind] - take_real):
                while True:
                    serial += 1
                    chart = synthetic_chart(serial, kind, random.Random(f"{seed}:{role}:{serial}"))
                    if chart.family_id not in seen and chart.family_id.removeprefix("family_") not in source_tables:
                        break
                seen.add(chart.family_id)
                synthetic.append(chart)
            fraction = take_real / planned_counts[kind]
            keep_real = min(take_real, round(pilot_counts[kind] * fraction))
            keep_synthetic = pilot_counts[kind] - keep_real
            if keep_synthetic > len(synthetic):
                keep_synthetic = len(synthetic)
                keep_real = pilot_counts[kind] - keep_synthetic
            picked.extend(choices[:keep_real] + synthetic[:keep_synthetic])
        selection[role] = picked
    return selection


def capabilities(chart):
    return (chart.chart_type == "pie", chart.ordered, len(chart.cells) >= 5,
            any(value > 0 for row in chart.values for value in row))


def eligible(capability, task, strategy, changed):
    pie, ordered, wide, positive = capability
    if task == "trend" and not ordered or task == "ratio" and not positive:
        return False
    if strategy == "relation_flip":
        return changed and task in {"extreme", "comparison"}
    if strategy == "scale_or_shift":
        return changed and not pie and task in {"lookup", "arithmetic", "ratio", "multi_step"}
    if strategy == "trend_change":
        return changed and ordered and task in {"lookup", "arithmetic", "ratio", "trend", "multi_step"}
    if strategy == "single_value":
        return not pie
    if not changed and not wide:
        return task in {"lookup", "comparison", "arithmetic", "ratio"}
    return True


def schedule_pairs(charts, profile, role):
    questions, strategies, sensitivity = pair_quotas(profile, role)
    groups = defaultdict(list)
    for chart in charts:
        groups[capabilities(chart)].append(chart)
    keys = list(groups)
    options = [
        (key, task, strategy, changed) for key, task, strategy, changed in
        product(keys, questions, strategies, sensitivity) if eligible(key, task, strategy, changed)
    ]
    rows = (
        [{key} for key in keys] + [{key} for key in questions] + [{key} for key in strategies] + [{True}, {False}]
    )
    offsets = [0, len(keys), len(keys) + len(questions), len(rows) - 2, len(rows)]
    coefficients = np.zeros((len(rows), len(options)))
    for i, option in enumerate(options):
        for axis, value in enumerate(option):
            for row in range(offsets[axis], offsets[axis + 1]):
                coefficients[row, i] = value in rows[row]
    target = np.array([2 * len(groups[key]) for key in keys] + list(questions.values())
                      + list(strategies.values()) + [sensitivity[True], sensitivity[False]])
    # Minimize use of trend-capable charts for jobs that also fit unordered charts.
    costs = [int(key[1] and task != "trend" and strategy != "trend_change")
             for key, task, strategy, _ in options]
    result = milp(costs, integrality=np.ones(len(options)), bounds=Bounds(0, np.inf),
                  constraints=LinearConstraint(coefficients, target, target))
    if not result.success:
        availability = Counter({key: len(members) for key, members in groups.items()})
        raise ValueError(f"{role} chart capabilities cannot meet pair quotas: {availability}, {result.message}")
    assignments = defaultdict(list)
    for (key, task, strategy, changed), count in zip(options, result.x, strict=True):
        assignments[key].extend([(task, strategy, changed)] * round(count))
    return [(members, assignments[key]) for key, members in groups.items()]
