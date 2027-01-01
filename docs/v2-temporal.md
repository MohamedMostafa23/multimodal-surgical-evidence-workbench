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

## Frozen pilot protocol · 2026-12-31

[Settings](../configs/temporal-v2.json) · [Candidate builder](../src/surgical_workbench/temporal_data.py) · [Evaluation prompts](../configs/bounded-queries.json)

Run `python -m surgical_workbench.temporal_data` from the repository root in the research environment after building the [v1 development index](bounded-study.md#reproduce-the-study). The loader checks the cached vectors and metadata, preserves procedure boundaries and orders candidates by procedure ID and start time. It uses no test cache by default. Each example contains four chronological 768-dimensional unit vectors. Intervals are half-open, from the first observed second through the end of the fourth. Reuse the same cached frames for every comparison.

| Split | Procedures | Windows | With a persistent action | Distinct persistent actions |
| --- | --- | ---: | ---: | ---: |
| Training | VID68, VID70 | 105 | 95 | 12 |
| Validation | VID73 | 52 | 38 | 7 |

Verified on development index `siglip2-401ef858769567f99904`. VID74 and VID75 remain reserved for the final exploratory comparison. Never fit on validation. Do not select settings or seeds using the test gallery.

**Relevance.** Rank every complete window, including those with no persistent action. A positive requires the exact complete triplet on all four samples. A partial appearance is a negative for sustained retrieval. Count a same-instrument hard negative only when the query triplet is absent throughout and some complete triplet uses its instrument with another verb or target. Labels are used for supervision and scoring only.

**Training.** Generate one text per distinct persistent training action using `{instrument} {verb} {target}` with underscores replaced by spaces. Use frozen SigLIP2 text vectors and the v1 prompt wrapper. Keep evaluation paraphrases out of the loss. For each training action, average negative log softmax over all its positive windows, normalizing the softmax over the entire training gallery. Average equally over actions. Use one full-batch update per epoch and the final checkpoint of every configured seed. Record validation diagnostics without early stopping.

**Comparisons.** Rank by descending cosine with stable ties. Compare the second frame, normalized four-frame mean, and a positional transformer with a learned residual added to the mean before normalization. Evaluate the identical trained checkpoint again after permuting each window's input frames while leaving positional slots fixed. Use NumPy default_rng with the configured shuffle seed in candidate order, redrawing identity permutations. Share permutations across queries and training seeds. The ordered versus shuffled contrast probes order sensitivity. Ordered versus mean also changes supervision and capacity.

**Reporting.** Use the 36 action prompts from v1 and exclude its six unrelated controls. Rank across the combined held-out gallery and separately within each procedure. For every comparison report counts of prompts with and without positives. Average full-ranking AP, fraction of relevant windows retrieved at K, first-hit rate and first-result hard-negative rate over the same answerable prompts. Report per-seed values and their mean for trained models. Report an empty denominator as unavailable. Keep stable clip IDs, scores and ranks locally. Treat correlated windows as descriptive evidence only. This pilot measures sustained-action retrieval on fixed windows. It cannot establish boundary accuracy or clinical utility.

**Synthetic control.** Separately test opposite temporal directions with identical frame multisets and opposite labels. Mean pooling must tie within numerical tolerance. Report whether the ordered model can distinguish the directions on new synthetic examples. Never pool these results with surgical metrics.

## Synthetic direction control · 2027-01-01

The [temporal transformer](../src/surgical_workbench/temporal.py) projects each frame to 64 features, adds a learned position for each of four time slots and applies one four-head encoder layer. A zero-initialized output projection starts the model at normalized mean pooling. The training loss gives each action equal weight even when actions have different numbers of positive windows.

To reproduce the control from the repository root in the [research environment](research-baseline.md#environment-and-checkpoint), run `python scripts/temporal_control.py`. The lightweight demo installation skips the four PyTorch tests. Run `python -m unittest discover -s tests -v` with PyTorch installed for the full suite.

Each seed generates 32 training pairs and 64 new evaluation pairs of noisy 16-dimensional sequences. One coordinate increases across four frames. Reversing the sequence preserves all frames and switches the correct direction. Two fixed orthogonal query vectors represent the directions. A pair scores a success only if each query ranks its own direction strictly above the reverse.

| Seed | Pairs correct in both directions | Largest absolute difference between normalized means |
| ---: | ---: | ---: |
| 17 | 64/64 | 1.19 × 10⁻⁷ |
| 29 | 64/64 | 1.19 × 10⁻⁷ |
| 43 | 64/64 | 1.19 × 10⁻⁷ |

CPU run with PyTorch 2.7.0 and one thread. Mean pooling tied within the 10⁻⁶ tolerance. This checks whether the implementation can learn a deliberately simple order cue. Surgical retrieval performance remains unmeasured for V2.
