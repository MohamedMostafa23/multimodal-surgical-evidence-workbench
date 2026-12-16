"""Research commands, loaded only when the optional research environment is used."""

import base64
import json
from pathlib import Path

from .research_contracts import ResearchQuery, TextAbstentionPolicy


PROFILE_MODES = ("text", "image", "cached_reference", "fusion_upload", "fusion_cached")


def register(commands) -> None:
    build = commands.add_parser("build-index", help="Cache frozen SigLIP2 frame embeddings")
    build.add_argument("--config", type=Path, required=True)
    build.add_argument("--sources", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--device", choices=["cpu", "cuda"], default="cpu")

    serve = commands.add_parser("research", help="Serve a local research index with text/image search")
    serve.add_argument("--index", type=Path, required=True)
    serve.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    serve.add_argument("--port", type=int, default=8001)
    serve.add_argument("--text-abstention-report", type=Path, help="Bounded study report for this exact index")

    search = commands.add_parser("search-index", help="Save a raw cosine ranking from a local index")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--text")
    modality = search.add_mutually_exclusive_group()
    modality.add_argument("--image", type=Path)
    modality.add_argument("--reference-frame")
    search.add_argument("--fusion-text-weight", type=float, help="Combine text and image scores on the same candidates")
    search.add_argument("--image-procedure-id")
    search.add_argument("--procedure-id")
    search.add_argument("--pooling", choices=["center", "mean"], default="mean")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    search.add_argument("--output", type=Path)
    search.add_argument("--text-abstention-report", type=Path, help="Apply the matching study threshold to a text query")

    profile = commands.add_parser("profile-index", help="Measure a small text/image runtime pilot")
    profile.add_argument("--index", type=Path, required=True)
    profile.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    profile.add_argument("--repetitions", type=int, default=20)
    profile.add_argument("--modality", choices=PROFILE_MODES,
                         help="Run one mode in isolation for first-query timing")
    profile.add_argument("--output", type=Path, required=True)


def run(args) -> None:
    from .retrieval import RetrievalIndex

    if args.command == "build-index":
        from .indexing import build_index

        print(json.dumps(build_index(args.config, args.sources, args.output, args.device), indent=2))
        return

    if args.command == "profile-index":
        from .profiling import profile_index

        if not 1 <= args.repetitions <= 1000:
            raise ValueError("Repetitions must be between 1 and 1000")
        if args.output.exists():
            raise FileExistsError(args.output)
        report = profile_index(args.index, args.device, args.repetitions, args.modality)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return

    index = RetrievalIndex.load(args.index)
    policy = None
    if args.text_abstention_report:
        report = json.loads(args.text_abstention_report.read_bytes())
        policy = TextAbstentionPolicy(index_version=report["index_version"],
                                      threshold=report["settings"]["text_threshold"])
        if policy.index_version != index.index_version or index.config.window_frames != 1:
            raise ValueError("The study report must match this frame index")
    if args.command == "research":
        import uvicorn

        from .encoder import SiglipEncoder
        from .research_api import create_app

        encoder = SiglipEncoder(index.config, args.device)
        uvicorn.run(create_app(index, encoder, text_policy=policy), host="127.0.0.1", port=args.port)
        return

    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    image = None
    if args.image:
        if args.image.stat().st_size > 6_000_000:
            raise ValueError("Query image exceeds 6 MB")
        image = base64.b64encode(args.image.read_bytes()).decode("ascii")
    query = ResearchQuery(
        text=args.text, image_frame_id=args.reference_frame, image_base64=image,
        image_procedure_id=args.image_procedure_id, procedure_id=args.procedure_id,
        fusion_text_weight=args.fusion_text_weight,
        pooling=args.pooling, top_k=args.top_k,
        abstain_low_score=policy is not None,
    )
    encoder = None
    if query.text or query.image_base64:
        from .encoder import SiglipEncoder

        encoder = SiglipEncoder(index.config, args.device)
    result = index.search(query, encoder, text_policy=policy).model_dump_json(indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(result + "\n")
    else:
        print(result)
