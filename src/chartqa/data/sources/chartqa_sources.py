"""Read and quality-screen the authors' annotated ChartQA training archive."""

import csv
import io
import json
import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageColor

from chartqa.data.chart_spec import clean_label, label_key, make_chart, parse_number, sha256, table_key


ARCHIVE_ROOT = "ChartQA Dataset"
CHARTQA_REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
CHARTQA_SHA = "1bf310e5a51101681495c4a24f4f29d22c4f70b52df24e2e4feb0d79cae3c160"
CHARTQAPRO_REVISION = "e27c2874825874d6767d2bbc538ed4f0dc2c64c2"
CHARTQAPRO_SHA = "feb03a5579e49114b45350b75aed7f674e285f795a425c83e22f400095c91489"
SOURCE_TYPE = {"v_bar": "bar", "h_bar": "horizontal_bar", "line": "line", "pie": "pie"}
PERCENT = re.compile(r"%|\bpercent(?:age)?\b|\bper cent\b", re.I)
UNIT = re.compile(
    r"\b(?:(?:thousands?|millions?|billions?|trillions?)\s+(?:of\s+)?)?"
    r"(?:U\.S\. dollars?|USD|US dollars?|dollars?|euros?|pounds?|tonnes?|tons?|liters?|"
    r"litres?|kWh|MWh|GWh|TWh|kilograms?|kilometers?|years?|hours?)\b", re.I,
)


class Rejected(ValueError):
    """A source chart has insufficient or conflicting evidence for admission."""


def member(split, directory, filename):
    return f"{ARCHIVE_ROOT}/{split}/{directory}/{filename}"


def names_in(archive, split, directory, suffix):
    prefix = member(split, directory, "")
    return sorted(path.name for name in archive.namelist() if name.startswith(prefix)
                  and (path := PurePosixPath(name)).suffix == suffix and path.parent.as_posix() == prefix[:-1])


def read_table(content):
    rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    if len(rows) < 2 or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
        raise Rejected("malformed_csv")
    category_axis, *series = map(clean_label, rows[0])
    categories = [clean_label(row[0]) for row in rows[1:]]
    raw = [row[1:] for row in rows[1:]]
    values = [[parse_number(value) for value in row] for row in raw]
    if any(value is None for row in values for value in row):
        raise Rejected("missing_or_unparsed_number")
    if not all(map(label_key, categories + series)) or (
        len(set(map(label_key, categories))) != len(categories) or len(set(map(label_key, series))) != len(series)
    ):
        raise Rejected("ambiguous_label")
    return category_axis, categories, series, values, raw


def source_image(content):
    with Image.open(io.BytesIO(content)) as original:
        original.load()
        rgba = original.convert("RGBA")
    image = Image.new("RGB", rgba.size, "white")
    image.paste(rgba, mask=rgba.getchannel("A"))
    return image


def pixel_hash(image):
    return sha256(f"{image.width}x{image.height}:".encode() + image.tobytes())


def annotation_label(parent, key):
    item = parent.get(key) or {}
    return clean_label(item.get("text") or "") if isinstance(item, dict) else ""


def box_tuple(box):
    result = tuple(float(box[key]) for key in ("x", "y", "w", "h"))
    if not all(map(math.isfinite, result)):
        raise Rejected("invalid_bbox")
    return result


def diagram_models(annotation, kind):
    raw = annotation.get("models")
    if not isinstance(raw, list) or not raw or any(not isinstance(model, dict) for model in raw):
        raise Rejected("missing_annotation_models")
    if kind == "pie":
        names = [clean_label(model.get("name") or model.get("text_label") or "") for model in raw]
        return [("", names, [model.get("value") for model in raw], raw)]
    return [
        (clean_label(model.get("name") or model.get("label") or ""),
         [clean_label(label) for label in model.get("x") or []], model.get("y") or [], model)
        for model in raw
    ]


def align_table(categories, series, values, models):
    model_categories = tuple(map(label_key, models[0][1]))
    if (len(model_categories) < 4 or len(set(model_categories)) != len(model_categories) or
            any(set(map(label_key, labels)) != set(model_categories) for _, labels, _, _ in models)):
        raise Rejected("ambiguous_annotation_categories")
    model_series = [label_key(name) for name, _, _, _ in models]
    category_index = {label_key(value): i for i, value in enumerate(categories)}
    series_index = {label_key(value): j for j, value in enumerate(series)}
    if set(category_index) != set(model_categories) or len(series) != len(models):
        raise Rejected("annotation_table_shape")
    if len(series) == 1:
        order = [0]
    elif len(set(model_series)) == len(series) and set(series_index) == set(model_series):
        order = [series_index[key] for key in model_series]
    else:
        raise Rejected("unmatched_legend")
    row_order = [category_index[key] for key in model_categories]
    for (_, labels, annotated, _), j in zip(models, order, strict=True):
        if len(labels) != len(annotated) or any(
            parse_number(value) != values[category_index[label_key(label)]][j]
            for label, value in zip(labels, annotated, strict=True)
        ):
            raise Rejected("annotation_table_value_mismatch")
    return [categories[i] for i in row_order], [series[j] for j in order], [
        [values[i][j] for j in order] for i in row_order
    ]


def fit_geometry(values, pixels, direction):
    values = np.asarray(values, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    span = float(np.ptp(pixels))
    if len(set(values)) < 2 or span < 7:
        raise Rejected("no_independent_visual_scale")
    centered = values - values.mean()
    slope = np.dot(centered, pixels - pixels.mean()) / np.dot(centered, centered)
    residuals = pixels - pixels.mean() - slope * centered
    if slope * direction <= 0 or max(abs(residuals)) > max(4.0, .045 * span):
        raise Rejected("plot_geometry_value_mismatch")


def box_has_color(image, box, color):
    x, y, width, height = box
    x1, y1 = max(0, math.floor(x)), max(0, math.floor(y))
    x2, y2 = min(image.shape[1], math.ceil(x + width)), min(image.shape[0], math.ceil(y + height))
    if x2 <= x1 or y2 <= y1:
        return False
    crop = image[y1:y2:max(1, (y2-y1)//60), x1:x2:max(1, (x2-x1)//100)]
    return np.any(np.max(np.abs(crop.astype(np.int16) - color), axis=2) <= 22)


def verify_cartesian(image, kind, models):
    marks = []
    axis_pixels = []
    centers = []
    starts = []
    for (_, labels, annotated, model) in models:
        boxes = [box_tuple(box) for box in model.get("bboxes") or []]
        is_line = kind == "line"
        if len(boxes) != len(labels) - int(is_line):
            raise Rejected("missing_mark_geometry")
        colors = model.get("colors") or [model.get("color")] * len(boxes)
        if len(colors) != len(boxes):
            raise Rejected("missing_mark_color")
        values = [float(parse_number(value)) for value in annotated]
        for index, (box, color) in enumerate(zip(boxes, colors, strict=True)):
            x, y, width, height = box
            if min(x, y, width, height) < -2 or x + width > image.shape[1] + 3 or y + height > image.shape[0] + 3:
                raise Rejected("mark_outside_source_image")
            # SVG segments can be perfectly flat and zero-valued bars can collapse into the axis.
            probe = (x - 1, y - 1, width + 2, height + 2) if is_line else box
            if (is_line or values[index] != 0) and not box_has_color(image, probe, ImageColor.getrgb(color)[:3]):
                raise Rejected("mark_color_missing_in_image")
        if is_line:
            for i, (x, y, width, height) in enumerate(boxes):
                if values[i] <= values[i + 1]:
                    ordered_values = (values[i + 1], values[i])
                else:
                    ordered_values = (values[i], values[i + 1])
                marks.extend(ordered_values)
                axis_pixels.extend((y, y + height))
        elif kind == "horizontal_bar":
            marks.extend(abs(value) for value in values)
            axis_pixels.extend(box[2] for box in boxes)
        else:
            marks.extend(abs(value) for value in values)
            axis_pixels.extend(box[3] for box in boxes)
            centers.append([x + width / 2 for x, _, width, _ in boxes])
            starts.append([y + height for _, y, _, height in boxes])
    fit_geometry(marks, axis_pixels, -1 if kind == "line" else 1)
    if kind == "bar" and len(models) > 1:
        stacked = max(np.ptp(np.asarray(centers), axis=0)) <= 4
        grouped = max(np.ptp(np.asarray(starts), axis=0)) <= 5
        if stacked:
            return "stacked_bar"
        if grouped:
            return "grouped_bar"
        raise Rejected("ambiguous_bar_layout")
    return kind


def verify_pie(image, models, figure, values):
    segments = models[0][3]
    colors = [ImageColor.getrgb(model["color"])[:3] for model in segments]
    if len(set(colors)) != len(colors) or min(values) <= 0:
        raise Rejected("ambiguous_pie_color_or_value")
    x, y, width, height = box_tuple(figure["figure_info"]["bbox"])
    rows = image[max(0, round(y)):round(y + height):2, max(0, round(x)):round(x + width):2]
    counts = [np.count_nonzero(np.all(rows == color, axis=2)) for color in colors]
    pixels = sum(counts)
    total = sum(values)
    if not pixels or min(counts) < 10 or any(
        abs(count / pixels - float(value / total)) > .024 for count, value in zip(counts, values, strict=True)
    ):
        raise Rejected("sector_area_value_mismatch")


def select_readable_window(kind, categories, series, values, key):
    limit = {"line": 10, "horizontal_bar": 10, "grouped_bar": 7, "stacked_bar": 7, "pie": 8}.get(kind, 9)
    series_limit = 3 if kind in {"line", "grouped_bar"} else 4
    categories_ok = [0 < len(label) <= 38 and not re.search(r'[<>|"\\]', label) for label in categories]
    series_ok = [0 < len(label) <= (102 if len(series) == 1 else 26) and not re.search(r'[<>|"\\]', label)
                 for label in series]
    columns = [i for i, safe in enumerate(series_ok) if safe][:series_limit]
    needed = 2 if kind in {"grouped_bar", "stacked_bar"} or len(series) > 1 else 1
    if len(columns) < needed:
        raise Rejected("unreadable_legend")
    if kind == "pie":
        if len(categories) > limit or not all(categories_ok):
            raise Rejected("unreadable_pie_labels")
        return categories, series, values
    for width in range(min(len(categories), limit), 3, -1):
        windows = [
            (start, start + width) for start in range(len(categories) - width + 1)
            if all(categories_ok[start:start+width])
            and len({value for row in values[start:start+width] for j, value in enumerate(row) if j in columns}) >= 3
        ]
        if windows:
            start, stop = windows[key % len(windows)]
            return categories[start:stop], [series[j] for j in columns], [
                [row[j] for j in columns] for row in values[start:stop]
            ]
    raise Rejected("unreadable_categories")


def verified_chart(archive, chart_id, public_ids, public_pixels, public_tables):
    image_path = member("train", "png", f"{chart_id}.png")
    annotation_path = member("train", "annotations", f"{chart_id}.json")
    table_path = member("train", "tables", f"{chart_id}.csv")
    if chart_id in public_ids:
        raise Rejected("public_or_official_validation_id")
    table_content = archive.read(table_path)
    category_axis, categories, series, values, raw = read_table(table_content)
    if max(len(categories), len(series)) > 80 or min(len(categories), len(series)) > 8:
        raise Rejected("dense_chart")
    signature = table_key(categories, series, values)
    if signature in public_tables:
        raise Rejected("public_or_official_validation_table")
    annotation_content = archive.read(annotation_path)
    annotation = json.loads(annotation_content)
    kind = SOURCE_TYPE.get(annotation.get("type"))
    if not kind:
        raise Rejected("unsupported_chart_type")
    models = diagram_models(annotation, kind)
    if len(models) > 8 or kind == "horizontal_bar" and len(models) > 1:
        raise Rejected("unsupported_series_layout")
    try:
        categories, series, values = align_table(categories, series, values, models)
    except Rejected as error:
        if error.args[0] != "annotation_table_shape":
            raise
        categories, series, values = align_table(series, categories, list(map(list, zip(*values))), models)
        category_axis = ""
    figure = annotation.get("general_figure_info") or {}
    figure_x, figure_y = figure.get("x_axis") or {}, figure.get("y_axis") or {}
    legend = (figure.get("legend") or {}).get("items") or []
    legend_names = {label_key(annotation_label(item, "label")) for item in legend}
    if len(series) > 1 and not set(map(label_key, series)) <= legend_names:
        raise Rejected("unmatched_legend")
    value_axis = annotation_label(figure_y, "label") or (series[0] if len(series) == 1 else "Value")
    category_axis = annotation_label(figure_x, "label") or category_axis
    flattened = [value for row in values for value in row]
    if (len(set(flattened)) < 3 or any(abs(v) > 10_000_000 or v != v.quantize(parse_number("0.001"))
                                       for v in flattened)):
        raise Rejected("unsupported_numeric_precision_or_range")
    table_percent = any(str(value).strip().endswith("%") for row in raw for value in row)
    annotation_percent = any(str(v).strip().endswith("%") for _, _, values, _ in models for v in values)
    is_percent = table_percent or annotation_percent or bool(PERCENT.search(value_axis))
    if is_percent and max(map(abs, flattened)) > 100:
        raise Rejected("unsupported_percentage_range")
    unit_match = UNIT.search(value_axis)
    if unit_match and is_percent:
        raise Rejected("conflicting_axis_units")
    unit = "%" if is_percent else (unit_match.group() if unit_match else "")
    if kind == "pie" and (
        min(flattened) <= 0 or min(flattened) < sum(flattened) / 40 or is_percent and sum(flattened) != 100
    ):
        raise Rejected("invalid_pie_composition")
    png = archive.read(image_path)
    original = source_image(png)
    pixel_digest = pixel_hash(original)
    if pixel_digest in public_pixels:
        raise Rejected("public_or_official_validation_image")
    if kind == "pie":
        verify_pie(np.asarray(original), models, figure, flattened)
    else:
        kind = verify_cartesian(np.asarray(original), kind, models)
    chart_seed = int(sha256(png)[:8], 16)
    shown_categories, shown_series, shown_values = select_readable_window(kind, categories, series, values, chart_seed)
    if kind == "stacked_bar" and min(value for row in shown_values for value in row) <= 0:
        raise Rejected("unsupported_stack_component")
    subset_signature = table_key(shown_categories, shown_series, shown_values)
    if subset_signature in public_tables:
        raise Rejected("public_or_official_validation_table")
    subset = len(categories) != len(shown_categories) or len(series) != len(shown_series)
    title = value_axis if value_axis.casefold() != "value" else (
        f"Values by {category_axis}" if category_axis else "Chart values"
    )
    if len(title) > 112:
        title = title[:110].rsplit(" ", 1)[0] + "…"
    source = {
        "kind": "chartqa", "revision": CHARTQA_REVISION, "split": "train", "original_chart_id": chart_id,
        "image": image_path, "image_sha256": sha256(png), "pixels_sha256": pixel_digest,
        "csv": table_path, "csv_sha256": sha256(table_content),
        "annotation": annotation_path, "annotation_sha256": sha256(annotation_content),
        "original_chart_type": annotation["type"], "category_axis": figure_x, "value_axis": figure_y,
        "original_title": annotation_label(figure, "title"), "rendered_subset": subset,
        "unit_signals": {"csv_percent": table_percent, "annotation_percent": annotation_percent},
        "original_image_size": list(original.size), "table_fingerprint": signature,
        "rendered_table_fingerprint": subset_signature,
        "verification": "CSV and annotation cells matched, plot geometry and source pixels checked",
    }
    chart = make_chart(f"chartqa_{chart_id}", kind, source, title, shown_categories, shown_series, shown_values,
                       unit, category_axis, value_axis, chart_seed)
    return replace(chart, family_id=f"family_{signature}")


def reference_fingerprints(archive, pro_file):
    identifiers, pixels, tables = set(), set(), set()
    for split in ("val", "test"):
        for name in names_in(archive, split, "png", ".png"):
            identifiers.add(PurePosixPath(name).stem)
            pixels.add(pixel_hash(source_image(archive.read(member(split, "png", name)))))
        for name in names_in(archive, split, "tables", ".csv"):
            try:
                _, categories, series, values, _ = read_table(archive.read(member(split, "tables", name)))
                tables.add(table_key(categories, series, values))
            except (UnicodeError, ValueError, csv.Error):
                continue
    if pro_file is not None:
        from pyarrow.parquet import ParquetFile

        encoded = set()
        for batch in ParquetFile(pro_file).iter_batches(batch_size=32, columns=["image"]):
            for content in batch.column(0).to_pylist():
                key = sha256(content)
                if key not in encoded:
                    pixels.add(pixel_hash(source_image(content)))
                    encoded.add(key)
    return identifiers, pixels, tables


def ingest(archive_path, pro_file, output):
    counts = Counter()
    reasons = Counter()
    seen = [set(), set(), set()]
    with ZipFile(archive_path) as archive:
        names = names_in(archive, "train", "annotations", ".json")
        if not names:
            raise ValueError("An annotated ChartQA archive is required")
        fingerprints = reference_fingerprints(archive, pro_file)
        with (output / "charts.jsonl").open("w", encoding="utf-8") as accepted, (
            output / "rejections.jsonl"
        ).open("w", encoding="utf-8") as rejected:
            for index, name in enumerate(names, 1):
                chart_id = PurePosixPath(name).stem
                try:
                    chart = verified_chart(archive, chart_id, *fingerprints)
                    keys = (chart.family_id, chart.source["rendered_table_fingerprint"],
                            chart.source["pixels_sha256"])
                    if any(key in keys_seen for key, keys_seen in zip(keys, seen, strict=True)):
                        raise Rejected("duplicate_train_family")
                except Rejected as error:
                    reason = error.args[0]
                except (ValueError, TypeError, KeyError, OSError, AttributeError, csv.Error):
                    reason = "malformed_source_artifact"
                else:
                    for key, keys_seen in zip(keys, seen, strict=True):
                        keys_seen.add(key)
                    accepted.write(json.dumps(chart.as_dict(), ensure_ascii=False) + "\n")
                    counts[chart.chart_type] += 1
                    reason = None
                if reason is not None:
                    rejected.write(json.dumps({"original_chart_id": chart_id, "reason": reason}) + "\n")
                    reasons[reason] += 1
                if index % 1000 == 0:
                    print(f"Checked {index}/{len(names)} annotated training charts, accepted {sum(counts.values())}",
                          flush=True)
    manifest = {
        "source_revision": CHARTQA_REVISION, "scanned": len(names), "accepted": dict(counts),
        "rejected": dict(reasons), "public_reference_counts": list(map(len, fingerprints)),
        "chartqapro_checked": pro_file is not None,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
