# Project ToDo

Track implementation against the [project brief](docs/project-brief.md). Check an item when its completion criteria have been verified and its configuration and results are reproducible.

## Current release target · Bounded portfolio v1

Follow the [revised v1 scope](docs/v1-scope.md). The first release uses the public five-procedure archive with a named custom split. The original F1–F3 checklist below tracks the broader research roadmap.

- [x] **2026-12-01** Audit the archive's 1,318 PNG files against annotations and image decoding. Record eligible frames, action coverage, sparse gaps, and exclusions.
- [x] **2026-12-01** Freeze the bounded protocol with VID68/VID70 for development, VID73 for validation, and VID74/VID75 held out. Implement protocol-aware ingestion and indexing before evaluating the new split.
- [x] **2026-12-01** Expand the frozen-encoder index to the eligible subset and profile its actual runtime and storage.
- [x] **2026-12-01** Author 36 action prompts and six unsupported controls for evaluation against dataset labels. Freeze candidate generation, relevance, duplicate checks, and metrics before held-out evaluation.
- [x] **2026-12-01** Run text and cross-procedure image retrieval. Compare image-only, text-only, and simple score fusion using validation-selected settings.
- [x] **2026-12-01** Evaluate abstention using validation-selected thresholds and report the small procedure counts alongside the results.
- [x] **2026-12-13** Serve optional text abstention using the matching bounded study report. Expose the decision in the local UI, API, and CLI.
- [x] **2026-12-01** Generate reproducible retrieval, modality-comparison, action-coverage, and latency plots from saved outputs.
- [x] **2026-12-01** Add a synthetic demo recording, timestamped success/failure gallery, results tables, and a concise report to the README.

### Release checks through 2026-12-20

- [x] **2026-12-13** Audit the checklist against the shipped workbench, [study report](docs/bounded-study.md), [results](docs/bounded-results.json), and demo assets. Record the remaining release checks here.
- [x] **2026-12-14** Show the source and availability of dataset action annotations when reviewing a retrieved frame.
- [x] **2026-12-15** Verify text, image, fusion, and abstention in Chrome using the recorded bounded index. Document [timestamp checks and a fusion error](docs/bounded-study.md#browser-verification--2026-12-15).
- [x] **2026-12-16** Record [first-query latency alongside warm query measurements](docs/bounded-study.md#first-and-warm-queries) on the named hardware, with model loading reported separately.
- [x] **2026-12-17** [Replay validation and held-out evaluation](docs/bounded-study.md#frozen-replay) from the frozen settings and verify the figure inputs against the recorded run.
- [x] **2026-12-18** [Verify a fresh installation](README.md#verify-the-installation) of `7696bea` on Windows with Python 3.12.3. All 18 CPU tests passed. Chrome confirmed the 00:17 seek, 1 fps playback, automatic stop at 00:22, restart, pause, artery search and abstention.
- [x] **2026-12-19** Check the [walkthrough timestamps](README.md#synthetic-walkthrough) against the recording and reconcile the README and [study report](docs/bounded-study.md) with the saved metrics and procedure split.
- [x] **2026-12-20** Complete the [bounded portfolio release](docs/v1-scope.md), verify the README split table against the audit, and check the published commit and [Windows and Ubuntu CPU jobs](https://github.com/MohamedMostafa23/multimodal-surgical-evidence-workbench/actions/workflows/cpu.yml).

### External follow-up

- [ ] Obtain independent clinical review of the queries and relevance judgments before making broader claims. The bounded report uses dataset labels and records the review as pending.

## F1 · SigLIP2 search baseline

The two-procedure sparse pilot now runs real frozen-encoder text/image search with timeline review. See the [baseline guide](docs/research-baseline.md) for reproduction. Full-dataset evaluation and the temporal study remain open.

- [ ] Obtain the authorized CholecT50 release and validate sampled-frame timing on training and validation procedures under the configured official fold 1 split.
- [x] **2026-12-01** Run a small frozen SigLIP2 image/text encoder pilot. Record checkpoint terms, exact revision, preprocessing, hardware, embedding throughput, storage, and peak memory before scaling.
- [x] **2026-12-01** Cache versioned frame embeddings and implement exact cosine search for text and still-image queries. Connect ranked intervals and preview frames to timeline seeking.
- [ ] Establish center-frame and mean-pooled clip baselines. Pin frame sampling, candidate windows, and index configuration in reproducible commands.
- [ ] Implement within-video localization and cross-video retrieval evaluation. Keep image-query procedures separate from scored candidate procedures and check near-duplicates.
- [ ] Author and independently review eligible held-out queries, targeting 100–150 with paraphrases, rare actions, multiple valid intervals, unanswerable queries, and same-instrument confusions. Record dataset labels and reviewed judgments separately.
- [ ] Freeze candidate generation, relevance judgments, interval matching, and metrics before test evaluation. Report text/image Recall@1/5/10, mAP, temporal Recall@K at IoU 0.3/0.5, and query latency from a pinned run.

## V2 · Seven-day temporal pilot

- [x] **2026-12-30** [Audit gap-free windows and label changes](docs/v2-temporal.md) on training and validation procedures.
- [x] **2026-12-31** Freeze the [pilot protocol](docs/v2-temporal.md#frozen-pilot-protocol--2026-12-31) and build 105 training and 52 validation windows from cached embeddings.
- [x] **2027-01-01** Implement the positional transformer and multi-positive objective. Verify the [synthetic direction control](docs/v2-temporal.md#synthetic-direction-control--2027-01-01) for all three seeds.
- [ ] **2027-01-02** Run a seeded training pilot and record diagnostics.
- [ ] **2027-01-03** Compare center, mean, ordered and shuffled rankings on matched candidates.
- [ ] **2027-01-04** Plot results and inspect same-instrument errors and order sensitivity.
- [ ] **2027-01-05** Publish the report, README and CV wording, then verify reproducibility and CI.

## F2 · Temporal-transformer experiment

- [ ] Train a small temporal transformer over cached ordered frame embeddings with positional information and an objective supporting multiple relevant clips per action.
- [ ] Compare center-frame, unordered mean pooling, ordered temporal transformer, and the same temporal model with frames shuffled at evaluation. Match the vision backbone, frame count, sampled frames, and candidate intervals for the multi-frame comparisons.
- [ ] Retain raw rankings and grounding outputs. Report retrieval and localization metrics, action-frequency breakdowns, same-instrument hard negatives, reviewed boundary errors, and uncertainty estimated at procedure level.
- [ ] Write the research report with methods, results, ablations, representative failures, and explicit findings about where temporal context helps, hurts, or makes little difference. Tie figures to the split, checkpoint, and code revision.

## F3 · Multimodal retrieval and flagship demo

- [x] **2026-12-05** Add image-plus-text score fusion to the local UI, API, and CLI. Compare image-only, text-only, and combined queries on the same eligible candidates in the bounded study.
- [x] **2026-12-05** Measure inference latency for combined queries on a named device.
- [ ] Implement a query-conditioned reranker over top candidates. Measure its incremental retrieval benefit and p50/p95 latency overhead on named hardware.
- [ ] Calibrate abstention thresholds on validation and freeze them before testing. Report answerable-query coverage and confident evidence returned for unanswerable queries.
- [ ] Extend evidence-linked template descriptions to model predictions. Validate the output schema, citation IDs, and claim support. Compare a compact LoRA decoder against templates once the baseline is established.
- [ ] Deliver the React review timeline with text/image inputs, ranked previews, interval seeking, confidence, provenance, and explicit abstention. Preserve the runnable public synthetic demo.
- [ ] Release reproducible evaluation commands, the locked report, failure gallery, performance measurements, and a short walkthrough after checking asset terms.

## CV update after implementation and evaluation

- [ ] Add SigLIP2 and PyTorch/Hugging Face experience once encoder integration and retrieval evaluation are complete.
- [ ] Add a multimodal-retrieval bullet with measured image-plus-text results once fusion and reranking have been evaluated.
- [ ] Add a temporal-transformer research bullet with the controlled comparison and measured findings once the F2 report is complete.
