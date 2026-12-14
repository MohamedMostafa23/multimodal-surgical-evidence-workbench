# F1 frozen-encoder retrieval

The research service encodes natural text and still images with frozen SigLIP2 towers, caches each frame once, and ranks complete candidate windows by exact cosine similarity. Both center-frame and mean-pooling representations use the same candidates. The original synthetic demo is available through `sew demo`.

The [F1 pilot results](pilot-results.md) record the tested code revision, checkpoint, index identity, runtime measurements, and current evaluation limits.

## Environment and checkpoint

Activate the Python 3.12.3 environment from the README. Install PyTorch for the intended hardware, then the research lockfile and package.

```sh
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-research.lock
python -m pip install --no-build-isolation --no-deps -e .
```

For the GPU pilot, replace the first command with `python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126` and use `--device cuda` on research commands. CPU operation uses `--device cpu`, the default.

The checkpoint is `google/siglip2-base-patch16-224` at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. Its model card declares Apache 2.0. The code loads safetensors, disables remote code, freezes parameters, and uses evaluation mode with float32 features. It uses the pinned processor's 224-pixel fixed-resolution preprocessing, lowercase text, the prompt `this is a photo of {text}.`, and padding/truncation to 64 tokens. Raw query text beyond that token budget is truncated. Each index records the processor configuration, runtime package versions, source hashes, model revision, and build measurements. [Model card](https://huggingface.co/google/siglip2-base-patch16-224) · [Versioned Transformers documentation](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/siglip2)

## Reproduce the two-procedure pilot

The downloader fetches six observed PNG samples from each of VID68 and VID70, their labels, and the accompanying README/license from CAMMA's public Challenge Validation archive using HTTP byte ranges. Both procedures belong to the configured fold 1 training partition. This sparse archive remains identified as a separate pilot protocol. Keep downloaded media, manifests, indices, and rankings in the ignored local folders. [Official archive and terms](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md)

```sh
python scripts/download_pilot.py
sew ingest-cholect50 data/challenge-pilot VID68 --challenge-pilot --output data/challenge-pilot/manifest.json
sew ingest-cholect50 data/challenge-pilot VID70 --challenge-pilot --output data/challenge-pilot/manifest-VID70.json
sew build-index --config configs/siglip2-pilot-v1.json --sources configs/cholect50-pilot-sources.json --output artifacts/siglip2-pilot-v1 --device cuda
sew research --index artifacts/siglip2-pilot-v1 --device cuda
```

If a manifest was already generated during F0, reuse it. Index builds and CLI ranking outputs require a new destination. A failed build leaves the destination unpublished. Completed indices include metadata and embedding checksums and verify media hashes before serving a frame.

Open [the local research workbench](http://127.0.0.1:8001). Search for an action in text, then click a result to seek to its source-clock start. Switch to **Indexed reference frame** to retrieve across the other procedure. **Still image** accepts a local PNG/JPEG and its source procedure ID. Use the complete procedure ID shown in the index when the source belongs to it.

Image searches exclude every candidate from the reference procedure and candidates containing an exact copy of the query file. Near-duplicate screening and independently reviewed relevance judgments remain prerequisites for the research evaluation. Text queries can search within a selected procedure or across all indexed procedures.

## Candidates and pooling

`siglip2-pilot-v1.json` uses one observed frame per candidate so gaps in the sparse archive retain their original times. Each candidate covers one annotation period. The viewer explicitly shows missing observations between samples.

`siglip2-windows-v1.json` specifies four consecutive samples per window and a stride of two samples. Only complete windows within contiguous 1 fps runs are eligible. It uses no padding and creates no windows across gaps. The center baseline takes the earlier middle frame for an even-sized window. Mean pooling averages the individually L2-normalized embeddings over the same sampled frames and normalizes the resulting vector again. Both baselines rank by cosine against an L2-normalized query.

Candidate construction and similarity scoring use frame IDs, timestamps, and embeddings. Dataset action annotations are retained in the manifest for later evaluation and remain separate from retrieval predictions. The service returns a cosine score, stable interval ID, sampled frame IDs, preview ID, model/index versions, and a description prompting visual review.

Cosine scores are uncalibrated. A ranking does not establish that the queried action is present. Choose **Text + indexed reference frame** or **Text + uploaded image** to run equal-weight score fusion. In either mode, select **Text score** or **Image score** to rerank the same candidates. Both component scores appear on each result. The local workbench filters the image's source procedure and exact file duplicates. The bounded study also used perceptual duplicate screening, as described in the [study report](bounded-study.md).

## Save raw rankings and runtime measurements

```sh
sew search-index --index artifacts/siglip2-pilot-v1 --text "a grasper retracting the gallbladder" --pooling mean --device cuda --output artifacts/text-ranking.json
sew search-index --index artifacts/siglip2-pilot-v1 --reference-frame cholect50-challenge-val-pilot.VID68.f000016 --pooling center --output artifacts/image-ranking.json
sew search-index --index artifacts/siglip2-pilot-v1 --image data/challenge-pilot/videos/VID68/000016.png --image-procedure-id cholect50-challenge-val-pilot.VID68 --device cuda --output artifacts/upload-ranking.json
sew search-index --index artifacts/siglip2-pilot-v1 --text "a grasper retracting the gallbladder" --reference-frame cholect50-challenge-val-pilot.VID68.f000016 --fusion-text-weight 0.5 --device cuda --output artifacts/fusion-ranking.json
sew profile-index --index artifacts/siglip2-pilot-v1 --device cuda --repetitions 20 --output artifacts/pilot-profile.json
```

The profile records raw repeated latencies and p50/p95 for live text encoding, live PNG encoding, and lookup of an already cached reference embedding. It excludes HTTP, browser rendering, and downloads. Model load time, frame throughput, embedding storage, peak allocated GPU memory, and named hardware are recorded separately. Small-pilot timings serve feasibility planning. Retrieval accuracy and temporal benefit require the full evaluation protocol and reviewed query set.

A follow-up profile of equal-weight fusion used the 561-frame held-out index (`siglip2-bcbfc430ec22911bf7ea`) on the RTX 4060 Laptop GPU. Each input used one warm-up and 20 timed calls. The reference came from one indexed procedure, so candidates from that procedure were excluded. Rerun `sew profile-index --index artifacts/bounded-test --device cuda --repetitions 20 --output artifacts/fusion-profile.json` to reproduce the measurements.

| Combined input | Warm p50 | Warm p95 |
| --- | ---: | ---: |
| Text + uploaded PNG | 26.39 ms | 30.28 ms |
| Text + cached reference | 7.38 ms | 8.18 ms |

### Inspect dataset annotations

Select a search result or move the timeline to see the action triplets recorded for the current sample. The panel names the CholecT50 protocol and source frame index. It distinguishes a sampled frame with no recorded triplets from a timestamp without a sample. The panel displays source labels alongside the media, while retrieval ranks independent model scores.

### Optional text abstention

Attach the [bounded study report](bounded-results.json) to serve the validation-selected threshold with the recorded held-out index. Use the corresponding summary created by `scripts/summarize_bounded.py` for a reproduced index, since each index has its own identifier.

```sh
sew research --index artifacts/bounded-test --device cuda --port 8002 --text-abstention-report docs/bounded-results.json
```

In the workbench, select **Text** and **All indexed procedures**, then turn on **Withhold low-scoring text results**. The workbench shows the top cosine score and threshold when it withholds results. The option applies to text over the entire matching frame index. In the [bounded study](bounded-study.md), the threshold still accepted four of 12 unsupported prompts. Treat its decision as an experimental filter.

To apply it in the CLI, pass `--text-abstention-report docs/bounded-results.json` to `sew search-index` with `--text` and the matching index. In the API, attach the report when starting the service and set `abstain_low_score: true` in the search request. The response includes the decision scores and returns status `abstained` with an empty result list when the top score is below the threshold.
