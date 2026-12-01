# Project ToDo

Track implementation against the [project brief](docs/project-brief.md). Check an item when its completion criteria have been verified and its configuration and results are reproducible.

## F1 · SigLIP2 search baseline

The two-procedure sparse pilot now runs real frozen-encoder text/image search with timeline review. See the [baseline guide](docs/research-baseline.md) for reproduction. Full-dataset evaluation and the temporal study remain open.

- [ ] Obtain the authorized CholecT50 release and validate sampled-frame timing on training and validation procedures under the configured official fold 1 split.
- [x] Run a small frozen SigLIP2 image/text encoder pilot. Record checkpoint terms, exact revision, preprocessing, hardware, embedding throughput, storage, and peak memory before scaling.
- [x] Cache versioned frame embeddings and implement exact cosine search for text and still-image queries. Connect ranked intervals and preview frames to timeline seeking.
- [ ] Establish center-frame and mean-pooled clip baselines. Pin frame sampling, candidate windows, and index configuration in reproducible commands.
- [ ] Implement within-video localization and cross-video retrieval evaluation. Keep image-query procedures separate from scored candidate procedures and check near-duplicates.
- [ ] Author and independently review eligible held-out queries, targeting 100–150 with paraphrases, rare actions, multiple valid intervals, unanswerable queries, and same-instrument confusions. Record dataset labels and reviewed judgments separately.
- [ ] Freeze candidate generation, relevance judgments, interval matching, and metrics before test evaluation. Report text/image Recall@1/5/10, mAP, temporal Recall@K at IoU 0.3/0.5, and query latency from a pinned run.

## F2 · Temporal-transformer experiment

- [ ] Train a small temporal transformer over cached ordered frame embeddings with positional information and an objective supporting multiple relevant clips per action.
- [ ] Compare center-frame, unordered mean pooling, ordered temporal transformer, and the same temporal model with frames shuffled at evaluation. Match the vision backbone, frame count, sampled frames, and candidate intervals for the multi-frame comparisons.
- [ ] Retain raw rankings and grounding outputs. Report retrieval and localization metrics, action-frequency breakdowns, same-instrument hard negatives, reviewed boundary errors, and uncertainty estimated at procedure level.
- [ ] Write the research report with methods, results, ablations, representative failures, and explicit findings about where temporal context helps, hurts, or makes little difference. Tie figures to the split, checkpoint, and code revision.

## F3 · Multimodal retrieval and flagship demo

- [ ] Add image-plus-text score fusion. Compare image-only, text-only, and combined queries on the same eligible candidates and report accuracy and latency.
- [ ] Implement a query-conditioned reranker over top candidates. Measure its incremental retrieval benefit and p50/p95 latency overhead on named hardware.
- [ ] Calibrate abstention thresholds on validation and freeze them before testing. Report answerable-query coverage and confident evidence returned for unanswerable queries.
- [ ] Extend evidence-linked template descriptions to model predictions. Validate the output schema, citation IDs, and claim support. Compare a compact LoRA decoder against templates once the baseline is established.
- [ ] Deliver the React review timeline with text/image inputs, ranked previews, interval seeking, confidence, provenance, and explicit abstention. Preserve the runnable public synthetic demo.
- [ ] Release reproducible evaluation commands, the locked report, failure gallery, performance measurements, and a short walkthrough after checking asset terms.

## CV update after implementation and evaluation

- [ ] Add SigLIP2 and PyTorch/Hugging Face experience once encoder integration and retrieval evaluation are complete.
- [ ] Add a multimodal-retrieval bullet with measured image-plus-text results once fusion and reranking have been evaluated.
- [ ] Add a temporal-transformer research bullet with the controlled comparison and measured findings once the F2 report is complete.
