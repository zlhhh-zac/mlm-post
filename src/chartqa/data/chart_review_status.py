"""Summarize manual decisions and explicitly waived samples."""


def waived_sample_ids(manifest, expected_ids):
    listed = manifest.get("waived_sample_ids", [])
    if not isinstance(listed, list) or any(not isinstance(key, str) for key in listed):
        raise ValueError("Waived sample IDs must be a list of strings")
    waived = set(listed)
    if len(waived) != len(listed) or not waived <= expected_ids:
        raise ValueError("Waived sample IDs differ from the review sample list")
    return waived


def review_summary(decisions, waived=(), minimum=300, threshold=.98, require_complete=True):
    if any(flag is not None and type(flag) is not bool for flag in decisions.values()):
        raise ValueError("Review decisions must be true, false or null")
    correct = sum(flag is True for flag in decisions.values())
    reviewed = correct + sum(flag is False for flag in decisions.values())
    exempt = sum(decisions[key] is None for key in waived)
    accuracy = correct / reviewed if reviewed else None
    total = len(decisions)
    target = max(total, minimum) if require_complete or waived else minimum
    if reviewed + exempt < target:
        status = "pending"
    elif accuracy is not None and accuracy < threshold:
        status = "needs_revision"
    else:
        status = "waived" if exempt else "passed"
    result = {"status": status, "reviewed": reviewed, "total": total, "correct": correct, "accuracy": accuracy}
    if waived:
        result["waived"] = exempt
    return result
