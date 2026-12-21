"""Edit values within a family's fixed geometry and verify the requested effect."""

from decimal import Decimal, ROUND_HALF_UP

from chartqa.data.chart_questions import evaluate, question_candidates, trend


STRATEGIES = ("single_value", "multiple_values", "relation_flip", "scale_or_shift", "trend_change")
TRANSFORMS = (("0.7", 0), ("0.8", 0), ("1.2", 0), ("1.3", 0),
              ("1", -15), ("1", -7), ("1", 7), ("1", 15))


def changed_cells(original, modified):
    return {(i, j) for i, row in enumerate(original) for j, value in enumerate(row) if modified[i][j] != value}


def allowed_values(chart, matrix):
    values = [value for row in matrix for value in row]
    if chart.chart_type == "pie":
        before = sum(row[0] for row in chart.values)
        after = sum(values)
        return min(values) > 0 and min(values) >= after * Decimal(".025") and after == before and (
            chart.unit != "%" or after == 100
        )
    minimum, maximum = map(lambda value: Decimal(str(value)), chart.render["axis_limits"])
    headroom = (maximum - minimum) * Decimal(".04")
    baseline = min(value for row in chart.values for value in row)
    if baseline >= 0 and min(values) < 0 or chart.unit == "%" and max(map(abs, values)) > 100:
        return False
    marks = [sum(row) for row in matrix] if chart.chart_type == "stacked_bar" else values
    if chart.chart_type == "stacked_bar" and min(values) <= 0:
        return False
    return min(marks) >= (minimum + headroom if minimum < 0 else minimum) and max(marks) <= maximum - headroom


def quantum(chart):
    values = [value.normalize() for row in chart.values for value in row]
    exponent = min(value.as_tuple().exponent for value in values)
    return Decimal(1).scaleb(min(0, exponent))


def assign(original, changes):
    matrix = [list(row) for row in original]
    for (i, j), value in changes.items():
        matrix[i][j] = value
    return tuple(tuple(row) for row in matrix)


def generate_edit(chart, question, strategy, answer_changes, rng, step):
    before = chart.values
    support = list(question.cells)
    outside = [cell for cell in chart.cells if cell not in support]
    pie = chart.chart_type == "pie"
    axis_low, axis_high = (Decimal(str(value)) for value in chart.render["axis_limits"])
    magnitude = axis_high - axis_low

    def current(cell):
        i, j = cell
        return before[i][j]

    def rounded(value):
        return value.quantize(step, rounding=ROUND_HALF_UP)

    if strategy in {"single_value", "multiple_values"}:
        available = support if answer_changes else outside
        if not available or strategy == "multiple_values" and not answer_changes and len(available) < 2:
            return None
        first = rng.choice(available)
        if strategy == "single_value":
            cells = [first]
        else:
            others = [cell for cell in available if cell != first]
            if answer_changes and (not others or rng.random() < .25):
                others = [cell for cell in chart.cells if cell != first]
            cells = [first, rng.choice(others)]
        if pie and len(cells) == 2:
            total = sum(row[0] for row in before)
            shift = rounded(total * Decimal(rng.choice((-15, -10, -7, -4, 4, 7, 10, 15))) / 100)
            return assign(before, {cells[0]: current(cells[0]) + shift, cells[1]: current(cells[1]) - shift})
        changes = {}
        for cell in cells:
            change = magnitude * Decimal(rng.choice((-25, -17, -10, -5, 5, 10, 17, 25))) / 100
            changes[cell] = rounded(current(cell) + change)
        return assign(before, changes)
    if strategy == "relation_flip":
        first, second = rng.sample(support, 2)
        return assign(before, {first: current(second), second: current(first)})
    if strategy == "scale_or_shift":
        scale, shift = rng.choice(TRANSFORMS)
        factor = Decimal(scale)
        offset = magnitude * Decimal(shift) / 100
        return assign(before, {cell: rounded(current(cell) * factor + offset) for cell in chart.cells})
    if strategy == "trend_change":
        target = rng.choice(support)
        i, j = target
        if question.operation == "trend":
            cells = support
        else:
            start = rng.randint(max(0, i - 2), min(i, len(chart.categories) - 3))
            cells = [(index, j) for index in range(start, start + 3)]
        original = list(map(current, cells))
        direction = trend(original)
        nodes = sorted(original)
        if len(set(nodes)) != len(nodes) or nodes[-1] - nodes[0] < magnitude / 12:
            delta = max(step, rounded(magnitude / 12))
            nodes = [nodes[0] + index * delta for index in range(len(nodes))]
        if direction == "increasing" or direction == "neither" and rng.random() < .5:
            nodes.reverse()
        return assign(before, dict(zip(cells, nodes, strict=True)))
    raise ValueError(f"Unknown modification {strategy}")


def validate_edit(chart, question, strategy, before, after, require_change):
    """Validate edit scope and semantics using the generated matrix."""
    changed = changed_cells(before, after)
    support = set(question.cells)
    if not changed or not allowed_values(chart, after) or bool(support & changed) != require_change:
        return False
    if strategy == "single_value":
        return len(changed) == 1
    if strategy == "multiple_values":
        return len(changed) >= 2
    if strategy == "relation_flip":
        if len(changed) != 2 or question.task not in {"extreme", "comparison"}:
            return False
        (i, j), (k, l) = sorted(changed)
        return after[i][j] == before[k][l] and after[k][l] == before[i][j]
    if strategy == "scale_or_shift":
        if len(changed) < 2 or not require_change:
            return False
        low, high = map(lambda x: Decimal(str(x)), chart.render["axis_limits"])
        step = quantum(chart)
        return any(all(
            (before[i][j] * Decimal(factor) + (high - low) * shift / 100).quantize(
                step, rounding=ROUND_HALF_UP
            ) == after[i][j]
            for i, j in chart.cells
        ) for factor, shift in TRANSFORMS)
    if strategy == "trend_change":
        columns = {j for _, j in changed}
        if not chart.ordered or len(changed) < 2 or len(columns) != 1:
            return False
        series = next(iter(columns))
        windows = ([question.cells] if question.operation == "trend" else [
            tuple((i, series) for i in range(start, start + 3)) for start in range(len(chart.categories) - 2)
        ])
        return any(
            changed <= set(window) and trend([before[i][j] for i, j in window]) !=
            trend([after[i][j] for i, j in window]) and trend([after[i][j] for i, j in window]) != "neither"
            for window in windows
        )
    return False


def construct_pair(chart, task, strategy, answer_changes, rng, used):
    step = quantum(chart)
    for question in question_candidates(chart, task, rng, compact=not answer_changes):
        if question in used:
            continue
        original = evaluate(chart, question, chart.values)
        for _ in range(24):
            modified = generate_edit(chart, question, strategy, answer_changes, rng, step)
            if modified is None or not validate_edit(chart, question, strategy, chart.values, modified, answer_changes):
                continue
            try:
                counterfactual = evaluate(chart, question, modified)
            except ValueError:
                continue
            if (original.answer != counterfactual.answer) == answer_changes:
                return question, modified, original, counterfactual
    raise ValueError(f"No feasible pair for {chart.chart_id}, {task}, {strategy}, changed={answer_changes}")
