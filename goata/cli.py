"""Command-line entry point for the gait analyzer."""

import argparse
import sys
from pathlib import Path

from goata.analyze import analyze_video, format_readout, validate_models_dir
from goata.label import run_label_tool
from goata.preview import show_preview


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="goata")
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="Score walks in one or more videos")
    analyze.add_argument("videos", metavar="VIDEO", type=Path, nargs="+")
    analyze.add_argument("--show", action="store_true", help="Replay the first walk with live scores")
    analyze.add_argument("--source", choices=("recorded", "live"), default="recorded")
    analyze.add_argument("--trusted", action="store_true", help="Create records for trusted labeling")
    analyze.add_argument(
        "--group", default="", metavar="G",
        help="Public made-up code for a consenting walker, e.g. p01 (required with --trusted)",
    )
    analyze.add_argument("--dataset", type=Path, default=Path("dataset"))
    analyze.add_argument("--private", type=Path, default=Path("private"))
    analyze.add_argument("--models", type=Path, default=Path("models"))
    label = commands.add_parser("label", help="Review walks and save labels")
    label.add_argument("dataset", metavar="DATASET", type=Path, nargs="?", default=Path("dataset"))
    label.add_argument("--private", type=Path, default=Path("private"))
    training = commands.add_parser("train", help="Train a model and compare it against the rules")
    training.add_argument("dataset", metavar="DATASET", type=Path, nargs="?", default=Path("dataset"))
    training.add_argument("--models", type=Path, default=Path("models"))
    report = commands.add_parser("report", help="Show dataset coverage and calibration results")
    report.add_argument("dataset", metavar="DATASET", type=Path, nargs="?", default=Path("dataset"))
    report.add_argument("--models", type=Path, default=Path("models"))
    rescoring = commands.add_parser("rescore", help="Score walks saved under older rules again")
    rescoring.add_argument("dataset", metavar="DATASET", type=Path, nargs="?", default=Path("dataset"))
    args = parser.parse_args(argv)

    if args.command == "report":
        from goata.record import iter_metas
        from goata.report import build_report
        from goata.rescore import rules_problem

        try:
            metas = list(iter_metas(args.dataset))
            if problem := rules_problem(metas, args.dataset):
                print(problem)
            print(build_report(metas, args.models))
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        return 0

    if args.command == "train":
        from goata.model import save_result, train
        from goata.record import iter_metas
        from goata.rescore import rules_problem

        try:
            validate_models_dir(args.models, args.dataset)
            metas = list(iter_metas(args.dataset))
            if problem := rules_problem(metas, args.dataset):
                raise ValueError(problem)
            result = train(metas)
            save_result(result, args.models)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        print(f"Eligible training walks: {result.n_train}")
        if result.evaluation is not None:
            evaluation = result.evaluation
            print(
                f"On {evaluation['n_heldout']} held-out trusted walks, "
                f"model accuracy {evaluation['model_acc']:.1%}, "
                f"rules accuracy {evaluation['rules_acc']:.1%}, "
                f"rules coverage {evaluation['rules_coverage']:.1%}."
            )
        if result.message:
            print(result.message)
        if result.top_features:
            print("Top features by training-set permutation importance")
            for name, importance in result.top_features:
                print(f"  {name}: {importance:.3f}")
        if result.model is None and (args.models / "model.joblib").exists():
            print("Kept the previously saved model and its report.")
        return 0

    if args.command == "rescore":
        from goata.rescore import rescore

        try:
            result = rescore(args.dataset)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        walks = "1 walk" if result.updated == 1 else f"{result.updated} walks"
        were = "was" if result.current == 1 else "were"
        print(f"Rescored {walks}. {result.current} {were} already current.")
        if result.relabel:
            walks = "walk" if result.relabel == 1 else "walks"
            target = "" if args.dataset == Path("dataset") else f' "{args.dataset}"'
            print(
                f"{result.relabel} hand-labelled {walks} lost labels for renamed laws. "
                f"Add them again with: uv run goata label{target}"
            )
        for failure in result.failures:
            print(failure, file=sys.stderr)
        return int(bool(result.failures))

    if args.command == "label":
        try:
            run_label_tool(args.dataset, args.private)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        return 0

    failed = False
    for video in args.videos:
        try:
            records = analyze_video(
                video, args.dataset, args.private, args.models,
                source=args.source, trusted=args.trusted, group=args.group,
            )
            if not records:
                print(f"No walk found in {video.name}")
            for record in records:
                print(format_readout(record))
            if args.show and records:
                show_preview(video, records[0].track)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            failed = True
    return int(failed)
