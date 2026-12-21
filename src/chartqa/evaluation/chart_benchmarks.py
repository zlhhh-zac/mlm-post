"""Prepare independent official fixtures and score their saved predictions."""

import json
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from chartqa.data.chart_records import file_hash, json_file, jsonl, read_jsonl
from chartqa.data.chart_spec import sha256
from chartqa.data.chartqa_sources import (
    ARCHIVE_ROOT, CHARTQA_REVISION, CHARTQA_SHA, CHARTQAPRO_REVISION, CHARTQAPRO_SHA, member, pixel_hash, source_image,
)
from chartqa.evaluation.chart_metrics import answer_text, count_metric, read_predictions


CHARTQA_INSTRUCTION = "Give only a short answer. Write a percentage as the number without the percent sign."
PRO_INSTRUCTION = (
    "Give only the final answer. For an unanswerable question, respond unanswerable. "
    "Use square brackets for multiple answers. Keep scale abbreviations shown on the chart when needed."
)


def user_input(key, image, text):
    return {"sample_id": key, "images": [image], "messages": [{"role": "user", "content": f"<image>\n{text}"}]}


def prepare_chartqa(source, output):
    rows = []
    inputs = []
    images = {}
    folder = output / "images"
    folder.mkdir(parents=True)
    with ZipFile(source) as archive:
        for subset in ("human", "augmented"):
            questions = json.loads(archive.read(f"{ARCHIVE_ROOT}/test/test_{subset}.json"))
            if len(questions) != 1250:
                raise ValueError(f"Expected 1,250 official ChartQA {subset} test questions")
            for index, row in enumerate(questions):
                name = row["imgname"]
                if name != PurePosixPath(name).name or "\\" in name:
                    raise ValueError(f"Invalid ChartQA source image name {name}")
                if name not in images:
                    original = archive.read(member("test", "png", name))
                    source_image(original)
                    (folder / name).write_bytes(original)
                    images[name] = sha256(original)
                key = f"chartqa_{subset}_{index:04d}"
                image = f"images/{name}"
                inputs.append(user_input(key, image, row["query"] + "\n" + CHARTQA_INSTRUCTION))
                rows.append({"sample_id": key, "image": image, "subset": subset, "question": row["query"],
                             "answer": row["label"], "image_sha256": images[name]})
    jsonl(output / "cases.jsonl", rows)
    jsonl(output / "inputs.jsonl", inputs)
    return {"revision": CHARTQA_REVISION, "rows": len(rows), "images": len(images),
            "subsets": dict(Counter(row["subset"] for row in rows))}


def pro_prompt(case):
    questions, answers = case["Question"], case["Answer"]
    if len(questions) != len(answers) or not questions:
        raise ValueError("Invalid ChartQAPro dialogue")
    pieces = [case["Paragraph"].strip()] if case["Paragraph"] else []
    if case["Question Type"] == "Conversational":
        pieces.append("\n".join(f"Q: {question}\nA: {answer}"
                                for question, answer in zip(questions[:-1], answers[:-1], strict=True)))
    pieces.append(questions[-1])
    if case["Question Type"] == "Fact Checking":
        pieces.append("Judge the statement as true, false, or unanswerable.")
    elif case["Question Type"] == "Multi Choice":
        pieces.append("Give the correct option.")
    pieces.append(PRO_INSTRUCTION)
    return "\n\n".join(pieces)


def prepare_pro(source, output):
    from pyarrow.parquet import ParquetFile

    folder = output / "images"
    folder.mkdir(parents=True)
    rows, inputs, images = [], [], {}
    unique_pixels = set()
    for batch in ParquetFile(source).iter_batches(batch_size=24):
        for case in batch.to_pylist():
            raw = case.pop("image")
            digest = sha256(raw)
            if digest not in images:
                from io import BytesIO

                with Image.open(BytesIO(raw)) as image:
                    ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif"}[image.format]
                name = f"{digest}.{ext}"
                (folder / name).write_bytes(raw)
                images[digest] = f"images/{name}"
                unique_pixels.add(pixel_hash(source_image(raw)))
            key = f"chartqapro_{len(rows):04d}"
            inputs.append(user_input(key, images[digest], pro_prompt(case)))
            rows.append({"sample_id": key, "image": images[digest], "image_sha256": digest, **case})
    if len(rows) != 1948:
        raise ValueError(f"Wrong ChartQAPro test count: {len(rows)}")
    jsonl(output / "cases.jsonl", rows)
    jsonl(output / "inputs.jsonl", inputs)
    return {"revision": CHARTQAPRO_REVISION, "rows": len(rows), "encoded_images": len(images),
            "unique_pixels": len(unique_pixels), "question_types": dict(Counter(row["Question Type"] for row in rows))}


def prepare_benchmarks(archive, pro, output):
    if file_hash(archive) != CHARTQA_SHA or file_hash(pro) != CHARTQAPRO_SHA:
        raise ValueError("Public evaluation sources differ from the pinned author releases")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".benchmarks-", dir=output.parent) as temp:
        staging = Path(temp) / "benchmarks"
        summary = {"chartqa": prepare_chartqa(archive, staging / "chartqa"),
                   "chartqapro": prepare_pro(pro, staging / "chartqapro")}
        json_file(staging / "manifest.json", summary)
        staging.rename(output)
    return summary


def official_number(text):
    try:
        return float(text[:-1]) / 100 if text.endswith("%") else float(text)
    except ValueError:
        return None


def official_correct(gold, prediction):
    target, actual = official_number(gold), official_number(prediction)
    if target and actual is not None:
        return abs(actual - target) / abs(target) <= .05
    return gold.lower() == prediction.lower()


def score_chartqa(fixture, predictions):
    cases = read_jsonl(fixture / "cases.jsonl")
    replies, run = read_predictions(predictions, cases, fixture / "inputs.jsonl")
    results = [(row["subset"], official_correct(row["answer"], answer_text(replies[row["sample_id"]]))) for row in cases]
    return {"run": run, "overall": count_metric(result for _, result in results), "subsets": {
        split: count_metric(result for subset, result in results if subset == split)
        for split in ("human", "augmented")
    }}


def chartqapro_predictions(fixture, predictions):
    cases = read_jsonl(fixture / "cases.jsonl")
    replies, _ = read_predictions(predictions, cases, fixture / "inputs.jsonl")
    return [{**{key: row[key] for key in ("Answer", "Question Type", "Year")},
             "prediction": answer_text(replies[row["sample_id"]])} for row in cases]
