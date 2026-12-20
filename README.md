# Multimodal Surgical Evidence Workbench

Search laparoscopic cholecystectomy footage with text, a still image, or both. Select a result to inspect the timestamp, source frame and dataset annotations. This local workbench is for retrospective research and education.

[Run the synthetic demo](#run-the-demo) · [Read the study](docs/bounded-study.md) · [Inspect the results](docs/bounded-results.json) · [Reproduce the experiment](docs/bounded-study.md#reproduce-the-study)

![Synthetic review with cystic duct evidence selected](docs/demo.png)

### Synthetic walkthrough

[Watch the 27-second recording](docs/synthetic-demo.webm). The public demo matches a fixed vocabulary against original schematic labels. It runs locally without surgical media or model weights.

| Recording time | What to look for |
| --- | --- |
| 00:09 | **Clip · duct** returns two intervals, 00:06–00:10 and 00:17–00:20 on the procedure clock. |
| 00:15 | Selecting the second card seeks to procedure frame 17. Three frames support this interval. |
| 00:26 | “Where was the liver sutured?” clears the results and displays an insufficient-evidence message. |

## Five-procedure study

**Does adding a reference image improve text retrieval?** The [research service](docs/research-baseline.md) uses frozen SigLIP2 encoders and exact cosine search. The study compared text, image and equal-weight fusion on identical eligible candidates.

The custom split `cholect50-challenge-val-bounded-v1` retained **1,128 labeled frames** from 1,318 PNGs in the CholecT50 Challenge Validation archive. Each procedure belongs to one study partition.

| Study role | Procedures | Retained frames | Use |
| --- | --- | ---: | --- |
| Development | VID68, VID70 | 407 | Choose reference images and write prompts |
| Validation | VID73 | 160 | Select the fusion weight and text threshold |
| Held-out evaluation | VID74, VID75 | 561 | Rank frames with the frozen settings |

The comparison covers 30 answerable prompts across ten actions, with one reference image per action. The [frozen replay](docs/bounded-study.md#frozen-replay) traces the plotted results to the [encoder configuration](configs/siglip2-pilot-v1.json), [query set](configs/bounded-queries.json) and [recorded run](docs/bounded-results.json).

| Input | Held-out mAP | Recall@10 | Hit@1 |
| --- | ---: | ---: | ---: |
| Text | 12.94% | 2.01% | 16.67% |
| Image | 13.30% | 5.05% | 20.00% |
| Image + text | **14.65%** | **6.40%** | 20.00% |

Fusion raised mean average precision by **1.71 percentage points** over text. Its first result matched the requested action for **6 of 30 prompts**, tied with image search and one ahead of text. Recall@10 measures the fraction of all relevant frames recovered in ten results, averaged across prompts.

![Held-out retrieval scores by modality and eligible frame counts by procedure](docs/figures/bounded-retrieval.png)

### Where retrieval failed

Two phrasings of the same gallbladder retraction request produced different first results. One found retraction at **VID74 04:10**. The other found a grasper holding a specimen bag at **VID75 31:21**, with a relevant frame second. [Compare the exact prompts](docs/bounded-study.md#timestamped-inspection).

The text threshold accepted 24 of 30 supported prompts and **4 of 12 unsupported prompts**. A high score alone cannot establish that the action occurred. These exploratory results use dataset labels on two held-out procedures. Independent clinical review is pending. Sparse samples support frame retrieval here. The [temporal transformer study](docs/project-brief.md) remains future work.

### Local performance

![Warm query latency by input, including live text and PNG encoding](docs/figures/bounded-latency.png)

The chart uses the original warm profile on an RTX 4060 Laptop GPU. A [separate five-mode benchmark](docs/bounded-study.md#first-and-warm-queries) measures model loading, first queries and warm latency for uploaded and cached images, including fusion.

## Run the demo

Use Python 3.12.3. Create a virtual environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e .
sew demo
```

Open [the local workbench](http://127.0.0.1:8000). Select **Clip · duct** and click the second result to seek to **00:17**. The timeline marks both matching intervals. Each card shows its preview, interval, supporting-frame count, and evidence ID. **Clip · artery** exercises a same-instrument distractor. **Try an unsupported query** exercises abstention. Playback advances at one schematic frame per second.

### Verify the installation

Press Ctrl+C to stop the server. In the same environment, validate the fixture and install the two extra packages used by the CPU tests. The demo runs without them, but the retrieval and profiling tests will skip.

```sh
sew validate src/surgical_workbench/demo.json
python -m pip install numpy==2.2.2 pillow==11.1.0
python -m pip check
python -m unittest discover -s tests -v
```

Expect `demo-01: 22 frames, 4 clips` and a passing test suite with no skips. No GPU, checkpoint or surgical media is required.

## Architecture

```mermaid
flowchart LR
    Fixture["Original schematic fixture"] --> Contract["Versioned procedure manifest"]
    Contract --> Search["Fixture-label search"]
    Search --> API["FastAPI evidence response"]
    API --> UI["Browser results and timeline"]
    UI -->|seek to start_ms| Media["Synthetic frame resolver"]
    Local["Authorized CholecT50 files"] --> Ingest["Local ingest and validation"]
    Ingest --> Pilot["Local manifest and optional sample review"]
    Pilot --> Encoder["Pinned frozen SigLIP2"]
    Encoder --> Cache["Per-frame embedding cache"]
    Cache -->|gallery| Cosine["Fixed windows and exact cosine retrieval"]
    Queries["Text and/or uploaded image"] --> Encoder
    Encoder -->|query vectors| Cosine
    Cache -->|indexed reference| Cosine
    Cosine --> Scores["Single score or weighted fusion"]
    Scores --> Review["Ranked frames or optional text abstention"]
    Review --> ResearchUI["FastAPI and local research timeline"]
```

## Data contract

The [procedure and demo contracts](src/surgical_workbench/contracts.py) define the conventions below. The [research contracts](src/surgical_workbench/research_contracts.py) also cover uploaded images, fusion weights, similarity scores and text abstention. [Local OpenAPI](http://127.0.0.1:8000/docs) exposes the request and response schemas.

| Entity | v1.0 convention |
| --- | --- |
| Procedure | Dataset/protocol, stable ID, one partition, duration in milliseconds, playback mode, and annotation period. |
| Frame | Stable procedure-scoped ID, source index, sample timestamp in integer milliseconds, and zero or more instrument–verb–target annotations. A gap represents an unobserved sample. An empty action list represents an observed frame with zero triplets. |
| Clip | Stable procedure-scoped candidate ID, half-open interval `[start_ms, end_ms)`, and ordered, unique in-interval frame IDs. Candidates may overlap. |
| Query | Text, a reference frame ID, or both, with an optional procedure scope. F0 uses a fixed vocabulary and explicitly abstains for image and combined inputs. |
| Evidence | Stable ID, clip, action, provenance, supporting frame IDs, preview frame ID, description, and optional confidence. Fixture confidence is null. The response includes model and index versions, ordered evidence, and an abstention reason where applicable. |

The fixture serves an SVG by frame ID. A local CholecT50 manifest resolves PNGs by procedure and zero-padded source index. Full sampled playback uses a 1 fps clock. The sparse pilot exposes observed samples at their original indices. See the [data feasibility record](docs/data-feasibility.md) for acquisition, fold 1, and timing assumptions.

See the [v1 scope](docs/v1-scope.md) for the five-procedure release, the [checklist](TODO.md) for dated progress and the [project brief](docs/project-brief.md) for the planned center-frame, mean-pooling, ordered and shuffled temporal comparisons.
