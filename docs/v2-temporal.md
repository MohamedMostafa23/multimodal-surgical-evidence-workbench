# V2 · Does frame order help surgical action retrieval?

## Feasibility audit · 2026-12-30

Use the existing [bounded split](bounded-study.md#data-and-procedure-split) and frozen SigLIP2 cache for an exploratory pilot. From the repository root with the package installed and the development manifests prepared, run `python scripts/audit_temporal.py`. This check reads only the training and validation manifests. It requires neither a GPU nor a new download.

| Procedure | Role | Frames | Windows | Max disjoint | Persistent | Distinct persistent triplets | Changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VID68 | Train | 243 | 60 | 20 | 56 | 7 | 7 |
| VID70 | Train | 164 | 45 | 14 | 39 | 7 | 8 |
| VID73 | Validation | 160 | 52 | 17 | 38 | 7 | 8 |

Each window contains four consecutive 1 fps observations at stride one. Missing seconds break a sequence. Max disjoint counts windows that share no frames within a procedure. Adjacent windows can still be correlated. Persistent means at least one complete instrument–verb–target triplet occurs in all four frames. Changed means the set of complete triplets varies within the window. Both can occur when a second action starts or stops. Null verbs and targets contribute to neither set.

**Decision.** The two training procedures yield 105 overlapping windows, at most 34 disjoint windows and only 15 windows with a label change. Label changes alone cannot establish that an action requires motion to recognize. Use this sample to test the pipeline and measure order sensitivity. Include a synthetic control where reversing the same frames changes the correct answer. Keep its results separate from surgical retrieval. A convincing estimate of generalization requires more contiguous procedures.

Preserve VID73 for validation and keep VID74 and VID75 out of development until the protocol is frozen. The latter two were already evaluated for v1, so a V2 replay on them is exploratory. Independent clinical review remains pending. The [official release page](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md) lists a request form for full CholecT50 access. No additional contiguous subset or aligned native video was verified for this audit.
