# Surgical Evidence Workbench

Local research and education software for retrospective laparoscopic cholecystectomy review. F0 uses original schematic frames and a deterministic fixture-label matcher.

![Synthetic review with cystic duct evidence selected](docs/demo.png)

F1 now includes a local frozen-SigLIP2 research path for text and still-image retrieval, versioned frame caches, and center-frame/mean-pooling comparisons. Follow the [research baseline guide](docs/research-baseline.md) to build the authorized two-procedure pilot and open its review UI.

The [bounded v1 scope](docs/v1-scope.md) targets the public five-procedure subset, reproducible retrieval experiments, and a visual results report. Full-dataset evaluation and temporal-model training are research extensions.

## Run the demo

Use Python 3.12.3. Create a virtual environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e .
sew demo
```

Open [the local workbench](http://127.0.0.1:8000). Select **Clip · duct** and click the second result to seek to **00:17**. The timeline marks both matching intervals. Each card shows its preview, interval, supporting-frame count, and evidence ID. **Clip · artery** exercises a same-instrument distractor. **Try an unsupported query** exercises abstention. Playback advances at one schematic frame per second.

```sh
python -m unittest discover -s tests -v
sew validate src/surgical_workbench/demo.json
```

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
