"""Select stratified pairs for manual inspection and record review coverage."""

import json
import random
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from chartqa.data.chart_records import file_hash, json_file, jsonl, read_jsonl
from chartqa.data.chart_review_status import review_summary, waived_sample_ids


SAMPLE_FIELDS = ("sample_id", "pair_id", "role", "chart_type", "question_type", "source_kind", "variant_type",
                 "question", "answer", "image", "evidence", "calculation", "modification_type", "answer_changed")


def stratified_pairs(rows, target, seed):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    grouped = defaultdict(list)
    for pair in pairs.values():
        first = pair[0]
        key = tuple(first[field] for field in (
            "role", "chart_type", "question_type", "source_kind", "answer_changed", "modification_type",
        ))
        grouped[key].append(pair)
    rng = random.Random(seed)
    keys = list(grouped)
    rng.shuffle(keys)
    for options in grouped.values():
        rng.shuffle(options)
    counts = [Counter() for _ in keys[0]]
    seen = set()
    selected = []
    for _ in range(target):
        nonempty = [key for key in keys if grouped[key]]
        if not nonempty:
            raise ValueError("Insufficient pairs for the manual review")
        chosen = min(nonempty, key=lambda key: sum(counts[i][value] for i, value in enumerate(key)))
        options = grouped[chosen]
        pick = next((i for i, pair in enumerate(options) if pair[0]["family_id"] not in seen), -1)
        pair = sorted(options.pop(pick), key=lambda row: row["variant_type"] != "original")
        selected.append(pair)
        seen.add(pair[0]["family_id"])
        for i, value in enumerate(chosen):
            counts[i][value] += 1
    return selected


def review_pages(dataset, output, pairs, pages=None):
    font = findfont(FontProperties(family="DejaVu Sans"))
    title = ImageFont.truetype(font, 22)
    text = ImageFont.truetype(font, 17)
    for page, start in enumerate(range(0, len(pairs), 4), 1):
        if pages is not None and page not in pages:
            continue
        items = pairs[start:start + 4]
        image = Image.new("RGB", (1390, 570 * len(items) + 35), "#f0f2f5")
        draw = ImageDraw.Draw(image)
        for index, (original, cf) in enumerate(items):
            y = 20 + index * 570
            draw.text((25, y), f"{original['pair_id']}   {original['role']}   {original['chart_type']}",
                      font=title, fill="#112b3a")
            draw.multiline_text((25, y + 30), textwrap.fill(original["question"], 146),
                                font=text, fill="#182f40", spacing=2)
            for x, sample in ((25, original), (705, cf)):
                with Image.open(dataset / sample["image"]) as thumbnail:
                    thumbnail.thumbnail((655, 425))
                    image.paste(thumbnail.convert("RGB"), (x, y + 87))
                draw.text((x, y + 520), f"{sample['variant_type']}  |  {sample['answer']}",
                          font=text, fill="#112b3a")
        image.save(output / f"review-{page:02d}.png")


def prepare_review(dataset, output, seed=42):
    rows = read_jsonl(dataset / "master.jsonl")
    chosen = stratified_pairs(rows, 150, seed)
    output.mkdir(parents=True, exist_ok=False)
    review_pages(dataset, output, chosen)
    examples = [{key: row[key] for key in SAMPLE_FIELDS} for pair in chosen for row in pair]
    jsonl(output / "samples.jsonl", examples)
    jsonl(output / "decisions.jsonl", ({"sample_id": row["sample_id"], "correct": None, "notes": ""}
                                      for row in examples))
    summary = {"seed": seed, "pairs": len(chosen), "samples": len(examples),
               "master_sha256": file_hash(dataset / "master.jsonl"), "status": "awaiting_manual_decisions"}
    json_file(output / "manifest.json", summary)
    return summary


def read_decisions(review, expected):
    rows = read_jsonl(review / "decisions.jsonl")
    submitted = {row["sample_id"]: row for row in rows}
    if len(rows) != len(expected) or submitted.keys() != expected:
        raise ValueError("Review decisions differ from the sampled IDs")
    return submitted


def report_review(review):
    expected = {row["sample_id"] for row in read_jsonl(review / "samples.jsonl")}
    submitted = read_decisions(review, expected)
    metadata = review / "manifest.json"
    manifest = json.loads(metadata.read_bytes()) if metadata.is_file() else {}
    result = review_summary({key: row["correct"] for key, row in submitted.items()},
                            waived_sample_ids(manifest, expected), require_complete=False)
    json_file(review / "report.json", result)
    return result


def revise_review(previous, dataset, replacements, previous_master_sha256, waive):
    manifest = json.loads((previous / "manifest.json").read_bytes())
    old_samples = read_jsonl(previous / "samples.jsonl")
    sample_ids = {row["sample_id"] for row in old_samples}
    if (manifest["master_sha256"] != previous_master_sha256 or len(sample_ids) != len(old_samples)
            or len(old_samples) != manifest["samples"] or len(old_samples) != 2 * manifest["pairs"]):
        raise ValueError("Existing review is for a different dataset revision")
    old_decisions = read_decisions(previous, sample_ids)
    waived = waived_sample_ids(manifest, sample_ids)
    prior_report = review_summary({key: row["correct"] for key, row in old_decisions.items()}, waived,
                                  require_complete=False)
    changed = set(replacements).intersection(sample_ids)
    samples = []
    pages = set()
    for index, row in enumerate(old_samples):
        key = row["sample_id"]
        if key in changed:
            row = {field: replacements[key][field] for field in SAMPLE_FIELDS}
            pages.add(index // 8 + 1)
        samples.append(row)
    decisions = [({"sample_id": key, "correct": None, "notes": ""} if key in changed else old_decisions[key])
                 for key in (row["sample_id"] for row in samples)]
    waived = waived.union(changed) if waive else waived.difference(changed)
    report = review_summary({row["sample_id"]: row["correct"] for row in decisions}, waived)
    manifest.update({"master_sha256": file_hash(dataset / "master.jsonl"), "status": report["status"],
                     "waived_sample_ids": sorted(waived), "previous_review": {
                         "master_sha256": previous_master_sha256, "report": prior_report,
                     }})
    output = dataset / "manual_review"
    output.mkdir()
    jsonl(output / "samples.jsonl", samples)
    jsonl(output / "decisions.jsonl", decisions)
    json_file(output / "manifest.json", manifest)
    json_file(output / "report.json", report)
    pairs = list(zip(samples[::2], samples[1::2], strict=True))
    if any(original["pair_id"] != edited["pair_id"] or original["variant_type"] != "original"
           or edited["variant_type"] != "counterfactual" for original, edited in pairs):
        raise ValueError("Review pair order or variants are invalid")
    review_pages(dataset, output, pairs, pages)
    return report
