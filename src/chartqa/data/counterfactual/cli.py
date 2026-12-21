"""Build and validate the counterfactual ChartQA dataset."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


SOURCE = Path("data/chartqa-source")
ARCHIVE = SOURCE / "ChartQA Dataset.zip"
CHARTQAPRO = SOURCE / "ChartQAPro-test.parquet"
LIBRARY = SOURCE / "library"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="Screen the official ChartQA training archive")
    ingest.add_argument("--archive", type=Path, default=ARCHIVE)
    ingest.add_argument("--chartqapro", type=Path, default=CHARTQAPRO)
    ingest.add_argument("--output", type=Path, default=LIBRARY)

    build = commands.add_parser("build", help="Allocate, generate, render and validate a dataset")
    build.add_argument("--profile", required=True, choices=("pilot", "formal"))
    build.add_argument("--archive", type=Path, default=ARCHIVE)
    build.add_argument("--library", type=Path, default=LIBRARY)
    build.add_argument("--output", type=Path)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--real-fraction", type=float, default=.8)
    build.add_argument("--workers", type=int)
    build.add_argument("--plan-only", action="store_true")

    verify = commands.add_parser("verify", help="Replay and check a built dataset")
    verify.add_argument("dataset", type=Path)

    rebalance = commands.add_parser("rebalance-arithmetic", help="Update arithmetic subtypes in a formal dataset")
    rebalance.add_argument("dataset", type=Path)
    rebalance.add_argument("--waive-review", action="store_true", help="Record an explicit waiver for revised sampled questions")

    benchmarks = commands.add_parser("benchmarks", help="Prepare the ChartQA and ChartQAPro official test fixtures")
    benchmarks.add_argument("--archive", type=Path, default=ARCHIVE)
    benchmarks.add_argument("--chartqapro", type=Path, default=CHARTQAPRO)
    benchmarks.add_argument("--output", type=Path, default=Path("data/chartqa-benchmarks"))

    review = commands.add_parser("review", help="Prepare 300 stratified samples for manual inspection")
    review.add_argument("dataset", type=Path)
    review.add_argument("--output", type=Path)
    review.add_argument("--seed", type=int, default=42)
    review_report = commands.add_parser("report-review", help="Summarize recorded manual decisions")
    review_report.add_argument("review", type=Path)

    infer = commands.add_parser("infer", help="Run gold-free evaluation or eight SFT candidate rollouts")
    infer.add_argument("--inputs", type=Path, required=True)
    infer.add_argument("--image-root", type=Path, required=True)
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--adapter", type=Path)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--mode", choices=("greedy", "grpo"), default="greedy")
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--shard", type=int, default=0)
    infer.add_argument("--shards", type=int, default=1)
    infer.add_argument("--batch-size", type=int, default=4)
    infer.add_argument("--engine-batch-size", type=int, default=1,
                       help="Number of requests decoded together by the Transformers engine")

    for name, description in (
        ("score-pairs", "Score the independent counterfactual test"),
        ("score-chartqa", "Score the official ChartQA human and augmented tests"),
        ("export-chartqapro-predictions", "Format predictions for the authors' ChartQAPro scorer"),
    ):
        scoring = commands.add_parser(name, help=description)
        scoring.add_argument("dataset", type=Path)
        scoring.add_argument("--predictions", type=Path, nargs="+", required=True)
        scoring.add_argument("--output", type=Path, required=True)

    controls = commands.add_parser("grpo-original-candidates", help="Prepare separate original-only GRPO controls")
    controls.add_argument("dataset", type=Path)
    controls.add_argument("--output", type=Path)
    select = commands.add_parser("select-grpo", help="Apply difficulty and task quotas to measured rollouts")
    select.add_argument("dataset", type=Path)
    select.add_argument("--rollouts", type=Path, nargs="+", required=True)
    select.add_argument("--control-pool", type=Path)
    select.add_argument("--control-rollouts", type=Path, nargs="+", default=[])
    select.add_argument("--output", type=Path)

    args = parser.parse_args()
    if args.command == "ingest":
        from chartqa.data.chart_records import file_hash
        from chartqa.data.chartqa_sources import CHARTQA_SHA, CHARTQAPRO_SHA, ingest

        if file_hash(args.archive) != CHARTQA_SHA or file_hash(args.chartqapro) != CHARTQAPRO_SHA:
            parser.error("Input does not match the pinned authors' data release.")
        output = args.output.resolve()
        if output.exists():
            parser.error(f"Library destination already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ingest-", dir=output.parent) as temp:
            staging = Path(temp) / "library"
            staging.mkdir()
            result = ingest(args.archive, args.chartqapro, staging)
            staging.rename(output)
    elif args.command == "build":
        from chartqa.data.chart_build import build

        if not 0 <= args.real_fraction <= 1 or args.workers is not None and args.workers < 1:
            parser.error("Expected a fraction from 0 to 1 and a positive worker count.")
        output = args.output or Path(f"data/chartqa-cf-{args.profile}")
        result = build(args.library, args.archive, output, args.profile, args.seed, args.real_fraction,
                       args.workers, args.plan_only)
    elif args.command == "verify":
        from chartqa.data.chart_validate import verify

        result = verify(args.dataset)
    elif args.command == "rebalance-arithmetic":
        from chartqa.data.chart_rebalance import rebalance_formal

        result = rebalance_formal(args.dataset, args.waive_review)
    elif args.command == "benchmarks":
        from chartqa.evaluation.chart_benchmarks import prepare_benchmarks

        result = prepare_benchmarks(args.archive, args.chartqapro, args.output)
    elif args.command in {"review", "report-review"}:
        from chartqa.data.chart_review import prepare_review, report_review

        result = (prepare_review(args.dataset, args.output or args.dataset / "manual_review", args.seed)
                  if args.command == "review" else report_review(args.review))
    elif args.command == "infer":
        from chartqa.training.chart_policy import infer

        result = infer(args.inputs, args.image_root, args.model, args.adapter, args.output, args.mode,
                       args.seed, args.shard, args.shards, args.batch_size, args.engine_batch_size)
    elif args.command in {"score-pairs", "score-chartqa", "export-chartqapro-predictions"}:
        from chartqa.data.chart_records import json_file
        from chartqa.evaluation.chart_benchmarks import chartqapro_predictions, score_chartqa
        from chartqa.evaluation.chart_metrics import score_pairs

        score = {"score-pairs": score_pairs, "score-chartqa": score_chartqa,
                 "export-chartqapro-predictions": chartqapro_predictions}[args.command]
        metrics = score(args.dataset, args.predictions)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        json_file(args.output, metrics)
        result = {"report": str(args.output), "metrics": metrics.get("metrics", metrics.get("subsets"))
                  if isinstance(metrics, dict) else {"exported": len(metrics)}}
    elif args.command == "grpo-original-candidates":
        from chartqa.training.chart_grpo import write_original_control_pool

        result = write_original_control_pool(args.dataset, args.output or args.dataset / "controls/grpo_original")
    else:
        from chartqa.training.chart_grpo import select

        result = select(args.dataset, args.rollouts, args.output or args.dataset / "grpo_selection",
                        args.control_pool, args.control_rollouts)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
