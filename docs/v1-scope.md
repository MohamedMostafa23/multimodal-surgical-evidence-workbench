# Bounded portfolio v1

The v1 release includes a reproducible retrieval study on the public CholecT50 Challenge Validation archive, a working local review system, and a visual README. This scope replaces full-dataset evaluation and temporal-model training as prerequisites for the first portfolio release. The original [project brief](project-brief.md) remains the research-extension specification.

The bounded study, local search and review flows, and public synthetic walkthrough are available. The [study report](bounded-study.md) records the completed experiment and its limits. The [release checklist](../TODO.md#release-checks-through-2026-12-20) tracks result inspection, verification, reproducibility, and final review.

## Dataset and protocol

The archive audit retained 1,128 labeled, decodable frames from 1,318 PNG files across five procedures. The [aggregate results](bounded-results.json) record the counts and exclusions for each procedure.

| Procedure | Available PNG files | Retained frames | Bounded study role |
| --- | ---: | ---: | --- |
| VID68 | 266 | 243 | Development |
| VID70 | 287 | 164 | Development |
| VID73 | 176 | 160 | Validation |
| VID74 | 448 | 441 | Held-out evaluation |
| VID75 | 141 | 120 | Held-out evaluation |

Use the protocol name `cholect50-challenge-val-bounded-v1`. These five procedures belong to the training partition of the previously configured official fold 1. This bounded study therefore has its own procedure split and must be reported with that name. Results apply to this subset and its eligible actions.

The study used VID68 and VID70 for development and image references, selected the fusion weight and text abstention threshold on VID73, and evaluated the fixed settings on VID74 and VID75. Keep every frame and derivative within its procedure's role when reproducing the run.

The archive includes sparse observations. Preserve source-clock timestamps and mark gaps in playback. Evaluate frame retrieval first. Add temporal interval metrics only for verified contiguous, annotated spans with a documented matching rule. Image queries must come from a different procedure than scored candidates, with exact-duplicate checks and near-duplicate review.

Source access and non-commercial attribution/share-alike requirements remain applicable. Keep clinical media and cached derivatives local. The public runnable demo continues to use original synthetic fixtures. Public clinical illustrations require a documented terms check, attribution, and appropriate asset licensing. [Official archive and terms](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md)

## Experiments for the release

- Evaluate frozen SigLIP2 text retrieval and cross-procedure image retrieval using exact cosine search.
- Compare image-only, text-only, and simple image-plus-text score fusion on identical eligible candidates. Tune the fusion weight using validation.
- Use the 36 action prompts and six unsupported controls in the frozen query set. The study grades relevance against dataset triplets. Independent clinical review remains pending.
- Report Recall@1/5/10 and mAP with per-procedure and per-action results. Use action counts to show coverage and identify cases with too little evidence for a conclusion.
- Report confidence coverage and false evidence for unanswerable queries only after a validation-based threshold is frozen. Include the small validation/evaluation procedure counts when explaining uncertainty.
- Measure index build time, embedding size, peak allocated GPU memory, and warm/cold query latency on the named local hardware.

Frozen embeddings are cached once. This bounds repeated retrieval experiments and avoids retraining the vision backbone. The [runtime report](bounded-study.md#first-and-warm-queries) covers the 561-frame held-out index. The earlier 12-frame GPU pilot measured feasibility only.

## README and demonstration

The release README should include the architecture diagram, original synthetic demo screenshot or recording, dataset/protocol table, retrieval metrics chart, modality-comparison plot, query-latency plot, and representative successes and failures with timestamps. Generate figures from saved run outputs and tie each to its code revision, checkpoint, split, and config.

Use a short research report to explain the question, protocol, results, errors, and limitations. Keep one documented command for the synthetic demo and separate reproducible commands for acquiring and evaluating the authorized local subset.

## Research extensions

The original temporal-transformer question remains an extension. In the inspected development labels, VID68 has 60 and VID70 has 45 complete consecutive four-frame windows at stride one, with overlapping windows counted separately. This audit alone does not establish a sufficiently diverse temporal training/evaluation set. Revisit ordered versus mean versus shuffled comparisons after checking eligible contiguous spans and procedure-level coverage.

Full official folds, additional surgical datasets, learned reranking, a LoRA description decoder, and visual-backbone adaptation can follow the bounded release when their benefit warrants the work.
