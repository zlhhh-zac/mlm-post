"""Optional evidence-only checks for explicit order relations; no dataset or labels."""
import re
from time import perf_counter_ns
from chartqa.evaluation.chart_metrics import field, answer_text
from .adaptive import adaptive_outcome
from .calculator import checked_evidence, ToolFailure


def relation(question, evidence):
    labels = re.findall(r'"([^"\n]+)"', question)
    if len(labels) < 2 or len(labels) != len(evidence) or set(labels) != set(evidence):
        return None
    q = re.sub(r'"[^"\n]+"', '@', question).strip().casefold()
    values = [evidence[k] for k in labels]
    if re.fullmatch(r'is (?:the value for )?@ (greater|higher|larger|less|lower|smaller) than (?:the value for )?@\?(?: answer yes or no\.)?', q):
        a, b = values
        positive = a < b if re.search(r'less|lower|smaller', q) else a > b
        return "Yes" if positive else "No"
    if re.fullmatch(r'considering @(?:, @)+ in that order, is the sequence strictly increasing, strictly decreasing, or neither\?(?: answer increasing, decreasing, or neither\.)?', q):
        if all(a < b for a, b in zip(values, values[1:])):
            return "increasing"
        return "decreasing" if all(a > b for a, b in zip(values, values[1:])) else "neither"
    if len(set(values)) != len(labels):
        return None
    ordered = sorted(labels, key=evidence.__getitem__)
    if re.fullmatch(r'which (?:entry|category) has the (lowest|highest) value among @(?:, @)+\?', q):
        return ordered[0] if "lowest" in q else ordered[-1]
    if re.fullmatch(r'rank @(?:, @)+ from lowest to highest by value\. separate entries with \|\.', q):
        return " | ".join(ordered)
    return None


def verified_outcome(completion, question):
    start = perf_counter_ns()
    if (field(completion, "calculation") or "").casefold() != "none":
        return adaptive_outcome(completion, question)
    try:
        _, evidence = checked_evidence(completion)
    except ToolFailure:
        return adaptive_outcome(completion, question)
    answer = relation(question, evidence)
    if answer is None or "<" in answer or ">" in answer:
        return adaptive_outcome(completion, question)
    final = completion
    if answer.casefold() != answer_text(completion).casefold():
        final = re.sub(r"<answer>.*?</answer>", lambda _: f"<answer>{answer}</answer>", completion, flags=re.S)
    return dict(completion=final, status="success", decision="verify_order", called=True,
                display_result=answer, latency_ms=(perf_counter_ns() - start) / 1e6)
