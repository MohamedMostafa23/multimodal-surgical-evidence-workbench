# F1 feasibility pilot results

The frozen SigLIP2 path successfully indexed 12 observed frames from two procedures and served text and image searches with timestamp navigation. This run establishes a working retrieval and playback path. Full-dataset retrieval accuracy, calibrated abstention, and temporal benefit remain to be evaluated.

## Run identity

| Field | Value |
| --- | --- |
| Run date | 2026-12-01 |
| Code revision | `458405aa807233832e1e6f2c9141943801126896`, clean working tree during indexing |
| Protocol | `cholect50-challenge-val-pilot`, using procedures assigned to training under official CholecT50 cross-validation fold 1 |
| Procedures and source indices | VID68 at 16, 23, 33, 40, 47, 54; VID70 at 8, 16, 23, 30, 81, 135 |
| Checkpoint | `google/siglip2-base-patch16-224` |
| Checkpoint revision | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` |
| Config | `configs/siglip2-pilot-v1.json`, one frame per candidate, stride one |
| Index version | `siglip2-b0e98b89c509839bfeb5` |
| Embedding-file SHA-256 | `5346deaa1b930a4e250c4f6d5b6f61a5892ef3933705c960f4108b2d51a2c2eb` |
| Runtime | Python 3.12.3, PyTorch 2.7.0+cu126, Transformers 4.51.3, float32 |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM, Windows 11 |

The downloaded PNG/JSON pairs, source hashes, complete local index, and raw latency samples remain in the ignored `data/` and `artifacts/` folders. Follow the [baseline guide](research-baseline.md) to reproduce them. CAMMA's public challenge archive supplies the research sample under CC BY-NC-SA 4.0. [CAMMA release](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md) · [Nwoye et al., Rendezvous](https://arxiv.org/abs/2109.03223)

## Build measurements

| Measurement | Observed value |
| --- | --- |
| Frame count / candidate count | 12 / 12 |
| Model load time during indexing | 9.42 s |
| Frame encoding time | 0.63 s |
| Frame encoding throughput | 18.95 frames/s |
| Cached embeddings | 36,864 bytes, 12 × 768 float32 values |
| Index files including metadata | 48,930 bytes |
| Peak CUDA allocated memory in the index builder | 1,540,994,560 bytes, approximately 1.44 GiB |

This tiny build includes initial inference overhead. Throughput needs a larger pilot before estimating full-dataset runtime. Peak allocated memory measures tensors in the builder process. An idle research-server instance also remained resident on the GPU during this run.

## Warm query measurements

Each modality used one warm-up query and 20 measured repetitions. Latencies cover encoding or cache lookup, exact cosine ranking, filtering, and response construction through the recorded timer. HTTP transport, browser rendering, checkpoint download, and model loading are excluded.

| Input | p50 | p95 |
| --- | --- | --- |
| Text encoded live | 9.67 ms | 12.03 ms |
| PNG decoded and encoded live | 22.85 ms | 25.35 ms |
| Already indexed reference embedding | 0.066 ms | 0.084 ms |

The text probe was “a grasper retracting the gallbladder.” Image probes used the observed VID68 frame at 16 s and excluded all VID68 candidates. Latency measurements use repeated inputs and a small in-memory index. First requests and larger indices can take longer.

## Functional verification and limits

Browser verification exercised natural text, indexed image queries, PNG upload, source-procedure exclusion, result selection, and seeking from a VID70 result at 81 s to source frame `000081.png`. Seeking to 82 s showed an explicit missing-observation message. The CPU suite has 14 tests covering the original synthetic path, candidate gaps, matched center/mean candidates, ranking, query validation, image provenance, and cache/media corruption.

The center and mean implementations share candidates, but one-frame pilot windows give them identical visual inputs. A controlled comparison needs contiguous multi-frame samples, the frozen evaluation protocol, and independent query review. Exact file duplicates are filtered for image retrieval. Near-duplicate screening remains open. Similarity scores remain uncalibrated and provide no action-confidence estimate.
