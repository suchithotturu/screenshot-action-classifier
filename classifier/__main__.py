"""Prepare labeled data, fit the two experiments, evaluate, or classify a folder."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .features import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Audit and freeze data before fitting")
    prepare.add_argument("--team", required=True)
    prepare.add_argument("--public", required=True)
    prepare.add_argument("--metadata")
    prepare.add_argument("--output", required=True)
    train = commands.add_parser("train", help="Cross-validate A and B on team development rows")
    train.add_argument("study")
    evaluate = commands.add_parser("evaluate", help="Score the frozen models on reserved data")
    evaluate.add_argument("study")
    evaluate.add_argument("--publish", action="store_true", help="Install a classifier and record the deployment decision")
    evaluate.add_argument("--deploy", choices=["validation", "A_team_only", "B_team_plus_public"],
                          default="validation", help="Explicit deployment override used with --publish")
    evaluate.add_argument("--deployment-reason", default="")
    predict = commands.add_parser("predict", help="Classify an image folder")
    predict.add_argument("folder")
    predict.add_argument("--model")
    predict.add_argument("--output")
    app = commands.add_parser("app")
    app.add_argument("--port", type=int, default=8514)
    args = parser.parse_args()
    if args.command == "app":
        os.chdir(ROOT)
        raise SystemExit(subprocess.call([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.address", "127.0.0.1", "--server.port", str(args.port)]))
    if args.command == "prepare":
        from .data import prepare
        manifest = prepare(args.team, args.public, args.metadata, args.output)
        print(json.dumps({"manifest": str(Path(args.output)/"manifest.json"),
                          "rows": len(manifest["rows"])}))
    elif args.command == "train":
        from .experiment import train
        print("Validation-selected experiment:", train(args.study))
    elif args.command == "evaluate":
        from .experiment import evaluate
        evaluate(args.study, publish=args.publish, deployment=args.deploy, reason=args.deployment_reason)
    else:
        from .production import predict_folder
        from .data import save_json
        result = predict_folder(args.folder, args.model)
        if args.output:
            save_json(args.output, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
