# Surgical Evidence Workbench · Project brief

Target repository `MohamedMostafa23/multimodal-surgical-evidence-workbench`.

Build a flagship multimodal medical AI portfolio project for medical AI PhD and industry applications. Deliver a working research system, a controlled experiment, and a polished demo. The scope is local, retrospective laparoscopic cholecystectomy review for research and education.

## Workbench behavior

- Search with text, for example “Show me where the clip applier is used on the cystic duct.” Return ranked intervals with preview frames.
- Use a still frame to find visually or semantically similar actions in other procedures.
- Combine a reference image and action query, then measure whether the combination improves retrieval.
- Seek to a result's start time and show its interval, predicted action, confidence, and the evidence behind its short description.
- Explicitly abstain when evidence is insufficient or the query is ambiguous.

## Research question

Does a temporal transformer improve fine-grained surgical action retrieval and timestamp localization over a frame-based Vision Transformer when both see the same frames?

Use cases where a single frame can mislead, such as the same instrument performing different actions or acting on different targets. Compare a center frame, unordered mean pooling, an ordered temporal transformer, and the same temporal model with frames shuffled at evaluation. Match the frame count, candidates, and visual backbone for the multi-frame comparisons. A reproducible study that identifies when temporal context helps, hurts, or makes little difference meets the research goal.

## Data and evaluation design

- Start with [CholecT50](https://github.com/CAMMA-public/cholect50), whose instrument–verb–target annotations are sampled at 1 fps. Verify access, terms, and timestamp alignment before using native video. If sampled frames are the available asset, label playback as 1 fps and evaluate coarse temporal localization at annotation resolution. Check [CholecT45](https://github.com/CAMMA-public/cholect45) as a fallback and name the changed protocol explicitly.
- Use an official procedure split. Develop with one fold and hold out its test procedures. Keep every clip, frame, and derivative within its procedure's partition. Audit procedure overlap before adding datasets. [CAMMA overlap audit](https://github.com/CAMMA-public/camma_dataset_overlaps)
- Build within-video localization in a selected procedure and cross-video retrieval across held-out procedures.
- Train with action templates and training annotations. Author and review a separate held-out query set, targeting 100–150 queries if data support it. Include natural paraphrases, rare actions, multiple valid intervals, and unanswerable queries. Distinguish dataset labels from independently reviewed judgments.
- Use image queries from a different procedure than the scored candidates. Check near-duplicates and define relevance by annotated action.
- Include same-instrument negatives with different verbs or targets. Freeze candidate generation, interval matching, and metrics before test evaluation.
- Use original synthetic fixtures in the public demo and authorized surgical media locally. Review terms for each dataset, model, checkpoint, and derived artifact before publishing. CholecT50 is distributed under CC BY-NC-SA 4.0. [Release terms](https://github.com/CAMMA-public/cholect50/blob/master/LICENSE)

## Model and system architecture

| Component | Implementation |
| --- | --- |
| Image encoder | Start with a frozen SigLIP2 vision transformer. Cache per-frame embeddings and use the same encoder for still-image queries. |
| Text encoder | Use the matching SigLIP2 text transformer. Establish zero-shot text-to-frame and text-to-clip baselines before training. |
| Video encoder | Train a small temporal transformer on ordered frame embeddings with positional information. Use an objective supporting multiple relevant clips per action. Compare with mean pooling over the same frames. |
| Multimodal fusion | Start with simple score fusion. Test a query-conditioned reranker over top candidates and measure its accuracy and latency contribution. |
| Temporal grounding | Score overlapping windows, merge supported neighbors, and attach stable evidence IDs to the resulting intervals. Retain raw rankings and grounding outputs for evaluation. |
| Language generation | Ship templates first. Then test a compact instruction-tuned decoder with LoRA over retrieved action predictions and interval IDs. Validate the schema and evidence IDs and measure claim support against the cited clips. |
| Serving and UI | Use Python, PyTorch, Hugging Face Transformers, local FastAPI, and a React video timeline. Start with exact cosine search over cached embeddings and record model and index versions in every result. |

Pin the [SigLIP2](https://huggingface.co/docs/transformers/model_doc/siglip2) checkpoint revision after a feasibility test. A surgical-domain comparison such as [SurgVLP](https://github.com/CAMMA-public/SurgVLP) can follow a review of terms and evaluation provenance.

## Measurements

- **Retrieval** — Recall@1/5/10 and mAP, with separate text and image results and breakdowns by action frequency and same-instrument confusions.
- **Localization** — Temporal Recall@K at interval IoU thresholds such as 0.3 and 0.5. Report annotation granularity and review a subset for boundary errors.
- **Abstention** — Freeze confidence thresholds on validation. Report coverage on answerable queries and confident evidence returned for unanswerable queries.
- **Descriptions** — Report claim-level support, citation accuracy, and unsupported claims for the learned decoder and template baseline.
- **Performance** — Report index build time, storage, peak GPU memory, p50/p95 query latency, and reranker overhead on named hardware.
- **Failure analysis** — Show misses involving blur, dropped frames, similar actions, or incorrect timestamps. Estimate uncertainty at procedure level to account for correlations among adjacent clips.

## Release plan

| Milestone | Deliverable | Completion criterion |
| --- | --- | --- |
| F0 · Data feasibility | Repo scaffold, procedure manifest, timestamp validation, synthetic fixture | Fresh checkout runs CPU tests. Ingest a small authorized local sample and align annotations to playback times. While access is pending, keep the synthetic path working and document the dependency. |
| F1 · Search baseline | Local text and still-image search with frozen encoders | Both query types seek to ranked results. Baseline metrics and latency regenerate from a pinned config. |
| F2 · Temporal study | Trained temporal transformer and controlled comparisons | One pipeline compares center-frame, mean pooling, ordered temporal, and shuffled-frame runs. Report grounding metrics and hard negatives. |
| F3 · Flagship v1.0 | Multimodal reranking, abstention, evidence-linked descriptions, and polished review UI | Synthetic demo runs with one documented launch command. Validate API responses and timestamps. Release a locked report, failure gallery, and short walkthrough. |
| F4 · Research extension | One additional experiment | Let v1 results determine whether to run all folds, add an external dataset with verified procedure separation, or test parameter-efficient visual backbone adaptation. |

Budget 120–190 focused development hours for F0–F3 and track data access and GPU runtime separately. Cache frozen embeddings before temporal training. Profile a small pilot for storage, embedding throughput, and peak memory before larger runs.

## GitHub deliverables

Include a README with demo and architecture diagram, pinned environments, CPU smoke test, GitHub Actions, data acquisition instructions, versioned configs, and reproducible evaluation commands. Tie released figures to their exact split, checkpoint, and code revision. Include a concise research report with the question, methods, results, ablations, and representative failures.

Begin with F0 and the first vertical slice. Inspect the workspace, scaffold the local Python package, tests, and README, and document the initial procedure, frame, clip, query, and evidence contracts. Build and validate a timestamped synthetic procedure, return a result, and seek to its start. Verify which CholecT50 assets are accessible and whether the first research prototype can use native video or sampled frames. Keep the synthetic path runnable while access is resolved and preserve this brief for future implementation decisions.
