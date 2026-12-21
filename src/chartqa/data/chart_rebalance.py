"""Rebalance the published formal SFT data in place after checking staged files."""

import json
import os
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from chartqa.data.chart_build import balance_arithmetic, export_sft, replace_samples
from chartqa.data.chart_plan import FORMAL_SFT_ARITHMETIC_PAIRS
from chartqa.data.chart_records import file_hash, json_file, jsonl, read_jsonl
from chartqa.data.chart_review import revise_review
from chartqa.data.chart_validate import dataset_specs, verify


FIXED_FILES = ("chart_specs.jsonl", "image_index.jsonl", "source_images.jsonl", "sft_dev.jsonl", "grpo_dev.jsonl",
               "test_inputs.jsonl", "grpo_candidates.jsonl")
TRAINING_FILES = ("master.jsonl", "sft_train.jsonl", "experiments/E1/sft_train.jsonl", "experiments/E2/sft_train.jsonl",
                  "controls/original_questions.jsonl", "controls/real_vs_redraw.jsonl")


def link_for_verification(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def refresh_hashes(source, stage, previous_master):
    old = (source / "manual_review/dataset_files.sha256").read_text(encoding="ascii")
    entries = [tuple(line.split("  ", 1)) for line in old.splitlines()]
    masters = [PurePosixPath(name) for digest, name in entries
               if digest == previous_master and PurePosixPath(name).name == "master.jsonl"]
    if len(masters) != 1:
        raise ValueError("The existing dataset hash list does not identify this master file")
    prefix = masters[0].parent
    updated = []
    for digest, name in entries:
        path = PurePosixPath(name)
        if path.is_relative_to(prefix):
            relative = path.relative_to(prefix).as_posix()
            if relative in TRAINING_FILES:
                digest = file_hash(stage / relative)
        updated.append(f"{digest}  {name}\n")
    (stage / "manual_review/dataset_files.sha256").write_bytes("".join(updated).encode("ascii"))


def publish_files(stage, dataset, filenames, original_hashes):
    change = [name for name in filenames if file_hash(stage / name) != original_hashes.get(name)]
    backup_root = stage.parent / "backup"
    backup_root.mkdir()
    for index, name in enumerate(change):
        target = dataset / name
        if target.is_symlink() or not target.parent.resolve(strict=True).is_relative_to(dataset):
            raise ValueError(f"File outside dataset: {target}")
        current = file_hash(target) if target.is_file() else None
        if current != original_hashes.get(name):
            raise ValueError(f"Dataset was edited during rebalancing: {target}")
        if current is not None:
            shutil.copy2(target, backup_root / str(index))

    applied = []
    try:
        for index, name in enumerate(change):
            target = dataset / name
            os.replace(stage / name, target)
            applied.append((target, backup_root / str(index)))
    except BaseException:
        for target, backup in reversed(applied):
            if backup.is_file():
                os.replace(backup, target)
            else:
                target.unlink()
        raise
    return change


def rebalance_formal(dataset, waive_review=False):
    dataset = Path(dataset).resolve(strict=True)
    meta = json.loads((dataset / "manifest.json").read_bytes())
    if meta["profile"] != "formal":
        raise ValueError("Arithmetic rebalancing applies to the formal dataset")
    archive = dataset / "manual_review"
    editable = (*TRAINING_FILES, "manifest.json", "automatic_validation.json")
    originals = {name: file_hash(dataset / name) for name in editable if (dataset / name).is_file()}
    if archive.is_dir():
        originals.update((f"manual_review/{path.name}", file_hash(path)) for path in archive.iterdir()
                         if path.is_file())
    rows = read_jsonl(dataset / "master.jsonl")
    training = [row for row in rows if row["role"] == "sft"]
    controls = read_jsonl(dataset / "controls/original_questions.jsonl")
    specs = {key: chart for key, (chart, role) in dataset_specs(dataset).items() if role == "sft"}
    changes, extra = balance_arithmetic(specs, training, controls, meta["seed"])
    counts = {op: 2 * count for op, count in FORMAL_SFT_ARITHMETIC_PAIRS.items()}
    if not changes and not extra and meta["groups"]["sft"].get("arithmetic_operations") == counts:
        return {"changed_files": [], "sft_arithmetic_operations": counts}

    with TemporaryDirectory(prefix=".arithmetic-", dir=dataset.parent) as temporary:
        scratch = Path(temporary).resolve(strict=True)
        if scratch.parent != dataset.parent:
            raise ValueError(f"Invalid dataset staging directory: {scratch}")
        stage = scratch / "dataset"
        stage.mkdir()
        for name in FIXED_FILES:
            link_for_verification(dataset / name, stage / name)
        for name in ("images", "source_images"):
            shutil.copytree(dataset / name, stage / name, copy_function=link_for_verification)

        jsonl(stage / "master.jsonl", replace_samples(rows, changes))
        export_sft(stage, replace_samples(training, changes), replace_samples(controls, extra))
        contrasts = read_jsonl(dataset / "controls/real_vs_redraw.jsonl")
        for row in contrasts:
            replacement = changes.get(row["sample_id"])
            if replacement is not None:
                row.update(question=replacement["question"], answer=replacement["answer"])
        jsonl(stage / "controls/real_vs_redraw.jsonl", contrasts)

        meta["groups"]["sft"]["arithmetic_operations"] = counts
        review = None
        changed_review_files = []
        if archive.is_dir() and changes:
            review = revise_review(archive, stage, changes, originals["master.jsonl"], waive_review)
            meta["human_review"]["status"] = review["status"]
        if (archive / "dataset_files.sha256").is_file():
            (stage / "manual_review").mkdir(exist_ok=True)
            refresh_hashes(dataset, stage, originals["master.jsonl"])
        if (stage / "manual_review").is_dir():
            changed_review_files = [path.relative_to(stage).as_posix() for path in sorted((stage / "manual_review").iterdir())]
        json_file(stage / "manifest.json", meta)
        print("Checking staged formal SFT and unchanged chart assets", flush=True)
        validation = verify(stage)
        json_file(stage / "automatic_validation.json", validation)
        published = publish_files(stage, dataset, (*editable, *changed_review_files), originals)

    return {"sft_arithmetic_operations": counts, "revised_pairs": len(changes) // 2, "revised_controls": len(extra),
            "human_review": review, "changed_files": published}
