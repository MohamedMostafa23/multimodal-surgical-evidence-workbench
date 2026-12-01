# Bounded portfolio v1

The v1 release targets a reproducible retrieval study on the public CholecT50 Challenge Validation archive, a working local review system, and a visual README. This scope replaces full-dataset evaluation and temporal-model training as prerequisites for the first portfolio release. The original [project brief](project-brief.md) remains the research-extension specification.

## Dataset and protocol

The archive listing checked on 2026-12-01 contains 1,318 PNG files across five procedures. This is the available image count. The usable labeled count must be established by matching image filenames to annotation keys, decoding files, and recording exclusions.

| Procedure | Available PNG files | Proposed bounded-study role |
| --- | --- | --- |
| VID68 | 266 | Development |
| VID70 | 287 | Development |
| VID73 | 176 | Validation |
| VID74 | 448 | Held-out evaluation |
| VID75 | 141 | Held-out evaluation |

Use the protocol name `cholect50-challenge-val-bounded-v1`. These five procedures belong to the training partition of the previously configured official fold 1. This bounded study therefore has its own procedure split and must be reported with that name. Results apply to this subset and its eligible actions.

VID68 and VID70 have already been inspected for development. Freeze the proposed assignments before tuning or evaluating further procedures. Keep every frame and derivative within its procedure's role. Develop candidate generation and queries using development data, choose fusion weights and any abstention thresholds on validation, and freeze the evaluation rules before opening held-out results.

The archive includes sparse observations. Preserve source-clock timestamps and mark gaps in playback. Evaluate frame retrieval first. Add temporal interval metrics only for verified contiguous, annotated spans with a documented matching rule. Image queries must come from a different procedure than scored candidates, with exact-duplicate checks and near-duplicate review.

Source access and non-commercial attribution/share-alike requirements remain applicable. Keep clinical media and cached derivatives local. The public runnable demo continues to use original synthetic fixtures. Public clinical illustrations require a documented terms check, attribution, and appropriate asset licensing. [Official archive and terms](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md)

## Experiments for the release

- Evaluate frozen SigLIP2 text retrieval and cross-procedure image retrieval using exact cosine search.
- Compare image-only, text-only, and simple image-plus-text score fusion on identical eligible candidates. Tune the fusion weight using validation.
- Target 30–50 reviewed text queries if eligible labels and action diversity support them. Include paraphrases, multiple relevant results, same-instrument confusions, and unsupported actions. Report label-derived relevance separately from independent review.
- Report Recall@1/5/10 and mAP with per-procedure and per-action results. Use action counts to show coverage and identify cases with too little evidence for a conclusion.
- Report confidence coverage and false evidence for unanswerable queries only after a validation-based threshold is frozen. Include the small validation/evaluation procedure counts when explaining uncertainty.
- Measure index build time, embedding size, peak allocated GPU memory, and warm/cold query latency on the named local hardware.

Frozen embeddings are cached once. This bounds repeated retrieval experiments and avoids retraining the vision backbone. The 12-frame GPU pilot provides feasibility evidence; profile the complete eligible subset before estimating its final runtime.

## README and demonstration

The release README should include the architecture diagram, original synthetic demo screenshot or recording, dataset/protocol table, retrieval metrics chart, modality-comparison plot, query-latency plot, and representative successes and failures with timestamps. Generate figures from saved run outputs and tie each to its code revision, checkpoint, split, and config.

Use a short research report to explain the question, protocol, results, errors, and limitations. Keep one documented command for the synthetic demo and separate reproducible commands for acquiring and evaluating the authorized local subset.

## Research extensions

The original temporal-transformer question remains an extension. In the inspected development labels, VID68 has 60 and VID70 has 45 complete consecutive four-frame windows at stride one, with overlapping windows counted separately. This audit alone does not establish a sufficiently diverse temporal training/evaluation set. Revisit ordered versus mean versus shuffled comparisons after checking eligible contiguous spans and procedure-level coverage.

Full official folds, additional surgical datasets, learned reranking, a LoRA description decoder, and visual-backbone adaptation can follow the bounded release when their benefit warrants the work.
