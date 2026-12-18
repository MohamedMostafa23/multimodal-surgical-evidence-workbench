# Surgical Evidence Workbench

Local research and education software for retrospective laparoscopic cholecystectomy review. F0 uses original schematic frames and a deterministic fixture-label matcher.

![Synthetic review with cystic duct evidence selected](docs/demo.png)

[Watch the synthetic walkthrough](docs/synthetic-demo.webm). The recording shows a search, a jump to 00:17, and the response to an unsupported query.

F1 now includes a local frozen-SigLIP2 research path for text and still-image retrieval, versioned frame caches, and center-frame/mean-pooling comparisons. Follow the [research baseline guide](docs/research-baseline.md) to build the authorized two-procedure pilot and open its review UI.

The local workbench also supports text and a reference image together. Switch among text score, image score, and equal-weight fusion while keeping the same eligible candidates.

## Five-procedure study

**1,128 labeled frames** across five public CholecT50 Challenge Validation procedures. Two procedures supplied image references, one set the fusion weight and abstention threshold, and two held-out procedures supplied the 561-frame retrieval gallery.

| Input | Held-out mAP | Recall@10 | Hit@1 |
| --- | ---: | ---: | ---: |
| Text | 12.94% | 2.01% | 16.67% |
| Image | 13.30% | 5.05% | 20.00% |
| Image + text | **14.65%** | **6.40%** | 20.00% |

![Held-out retrieval scores by modality and eligible frame counts by procedure](docs/figures/bounded-retrieval.png)

![Warm query latency by input, including live text and PNG encoding](docs/figures/bounded-latency.png)

The same gallbladder retraction request ranked a matching frame first at **VID74 04:10** in one phrasing. Another phrasing ranked a grasper holding a specimen bag first at **VID75 31:21**, with a match second. Across the gallery, the validation-selected threshold also accepted four of 12 unsupported prompts. The results describe frame retrieval on this subset using dataset labels. The [study report](docs/bounded-study.md) gives the protocol, reproduction commands, and local visual gallery. [Aggregate results](docs/bounded-results.json)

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
    Cache --> Cosine["Fixed windows and exact cosine retrieval"]
    Queries["Text or still-image query"] --> Encoder
    Cosine --> ResearchUI["Local research timeline"]
```

## Data contract

The types live in [contracts.py](src/surgical_workbench/contracts.py). [Local OpenAPI](http://127.0.0.1:8000/docs) exposes the request and response schemas.

| Entity | v1.0 convention |
| --- | --- |
| Procedure | Dataset/protocol, stable ID, one partition, duration in milliseconds, playback mode, and annotation period. |
| Frame | Stable procedure-scoped ID, source index, sample timestamp in integer milliseconds, and zero or more instrument–verb–target annotations. A gap represents an unobserved sample. An empty action list represents an observed frame with zero triplets. |
| Clip | Stable procedure-scoped candidate ID, half-open interval `[start_ms, end_ms)`, and ordered, unique in-interval frame IDs. Candidates may overlap. |
| Query | Text, a reference frame ID, or both, with an optional procedure scope. F0 uses a fixed vocabulary and explicitly abstains for image and combined inputs. |
| Evidence | Stable ID, clip, action, provenance, supporting frame IDs, preview frame ID, description, and optional confidence. Fixture confidence is null. The response includes model and index versions, ordered evidence, and an abstention reason where applicable. |

The fixture serves an SVG by frame ID. A local CholecT50 manifest resolves PNGs by procedure and zero-padded source index. Full sampled playback uses a 1 fps clock. The sparse pilot exposes observed samples at their original indices. See the [data feasibility record](docs/data-feasibility.md) for acquisition, fold 1, and timing assumptions.

The [complete project brief](docs/project-brief.md) defines the center-frame, mean-pooling, ordered temporal, and shuffled-frame comparisons, with metrics and release criteria. The [project ToDo list](TODO.md) tracks implementation and evaluation work for F1–F3 and the corresponding CV updates. F0 exercises data and playback mechanics.
