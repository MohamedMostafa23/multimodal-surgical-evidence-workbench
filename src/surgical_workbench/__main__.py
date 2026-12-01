"""Local demo and manifest checks."""

import argparse
from pathlib import Path

from . import cholect50
from .contracts import Manifest
from .sample_review import write_review
from .research_cli import register, run


def main() -> None:
    parser = argparse.ArgumentParser(prog="sew")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the synthetic demo on loopback")
    demo.add_argument("--port", type=int, default=8000)

    validate = commands.add_parser("validate", help="Validate a v1 procedure manifest")
    validate.add_argument("manifest", type=Path)

    ingest = commands.add_parser("ingest-cholect50", help="Check an authorized fold 1 sample")
    ingest.add_argument("root", type=Path)
    ingest.add_argument("video_id")
    ingest.add_argument("--challenge-pilot", action="store_true")
    ingest.add_argument("--output", type=Path, required=True)

    ingest.add_argument("--review-html", type=Path, help="Write a local sampled-frame selector")
    register(commands)

    args = parser.parse_args()
    if args.command == "demo":
        import uvicorn

        uvicorn.run("surgical_workbench.api:app", host="127.0.0.1", port=args.port)
        return

    try:
        if args.command in {"build-index", "research", "search-index", "profile-index"}:
            run(args)
            return
        if args.command == "validate":
            manifest = Manifest.model_validate_json(args.manifest.read_bytes())
        else:
            manifest = cholect50.load_procedure(args.root, args.video_id, challenge_pilot=args.challenge_pilot)
            if args.review_html:
                if args.review_html.resolve() == args.output.resolve():
                    raise ValueError("Manifest and review must use different output paths")
                if args.review_html.exists():
                    raise FileExistsError(args.review_html)
                args.review_html.parent.mkdir(parents=True, exist_ok=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(manifest.model_dump_json(indent=2) + "\n")
            if args.review_html:
                write_review(args.root, args.video_id, manifest, args.review_html)
    except (ValueError, OSError, KeyError, TypeError, IndexError, ImportError) as error:
        parser.exit(1, f"{error}\n")

    print(f"{manifest.procedure.id}: {len(manifest.frames)} frames, {len(manifest.clips)} clips")


if __name__ == "__main__":
    main()
