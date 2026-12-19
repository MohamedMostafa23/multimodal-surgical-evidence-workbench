# Five-procedure retrieval study

Does a reference image improve text retrieval when all methods rank the same eligible frames?

On 561 held-out frames, combining frozen SigLIP2 text and image scores reached **14.65% mAP**, compared with **12.94%** for text and **13.30%** for images. Equal-weight fusion improved ranking on this subset by 1.71 percentage points over text. Only two procedures contributed to held-out evaluation, so the results are descriptive.

## Data and procedure split

The public CholecT50 Challenge Validation archive contained 1,318 PNG entries. The study retained 1,128 decodable PNGs with canonical filenames and matching annotation keys. It excluded 95 noncanonical filenames and 95 canonical images without annotation keys. Every annotated sample had a matching canonical image. Source indices remain on the 1 fps clock, including gaps. [CAMMA release and terms](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md)

| Study role | Procedures | Retained frames |
| --- | --- | ---: |
| Development and image references | VID68, VID70 | 407 |
| Validation | VID73 | 160 |
| Held-out evaluation | VID74, VID75 | 561 |

This custom split is named `cholect50-challenge-val-bounded-v1`. All five procedures are training procedures under CholecT50 cross-validation fold 1. Evaluation ranks observed frames and uses their timestamps for inspection. The study leaves interval overlap and temporal modeling for contiguous data.

## Queries and scoring

The [query set](../configs/bounded-queries.json) contains three authored phrasings for each of 12 exact instrument–verb–target triplets and six out-of-vocabulary controls. Prompts came from development action coverage and were fixed before scoring the validation and test galleries. Relevance comes from the dataset triplet labels. The query set and relevance judgments have had no independent clinical review.

Each action uses the first labeled reference frame in the development index. The matched comparison ranks the same gallery candidates for image alone, text alone, and fused scores. It excludes identical files and images within four bits of the reference's 64-bit grayscale difference hash. The held-out filter found zero matches at that threshold. Visually similar frames can still pass it.

Validation selected the text weight from 0.25, 0.50, and 0.75 by mAP. It also selected a maximum-text-cosine threshold by maximizing the difference between supported and unsupported query acceptance. Both settings were saved before the held-out index was evaluated. Recall@K is the fraction of all relevant gallery frames found in the first K results. AP uses the full ranking. Hit@1 is the proportion of prompts with a relevant first result.

## Held-out results

Thirty prompts across ten actions had relevant held-out frames. Six action prompts had no labeled positive in the held-out gallery and joined the six out-of-vocabulary controls for the supported-versus-unsupported analysis. The image reference repeats across each action's three text phrasings, so the matched comparison uses ten distinct image references for its 30 scored prompts.

| Input | mAP | Recall@1 | Recall@5 | Recall@10 | Hit@1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text | 12.94% | 0.27% | 1.05% | 2.01% | 16.67% |
| Image | 13.30% | 0.51% | 2.94% | 5.05% | 20.00% |
| Image + text | 14.65% | 0.61% | 3.58% | 6.40% | 20.00% |

Fusion and image search each placed a relevant frame first for 6 of 30 prompts. Text did so for 5 of 30. Fusion improved average precision while leaving the number of first-place matches unchanged relative to image search. The [browser example](#browser-verification--2026-12-15) shows a case where adding text displaced a correct image match.

Within-procedure text mAP was 13.72% for VID74 (30 answerable prompts) and 16.72% for VID75 (27). The eligible prompts differ between procedures.

![Text retrieval average precision by action, with absent actions marked](figures/bounded-actions.png)

### Abstention

The validation threshold of 0.1691 accepted 24 of 30 supported prompts and 4 of 12 unsupported prompts. Acceptance measures whether the best score crossed the threshold. Accurate top-ranked evidence is measured separately by Hit@1. With one validation procedure and two held out, the threshold is exploratory.

## Index performance

The 561-frame held-out index encoded in 11.19 seconds on a Windows machine with an RTX 4060 Laptop GPU. Model load took 9.07 seconds. The cache occupied 2.13 MB including metadata, with peak allocated GPU memory of 1.44 GiB during index building. The [original warm-query plot](figures/bounded-latency.png) uses 20 calls per input type after a warm-up. It measures local processing through ranking and excludes HTTP, browser rendering, and downloads. The [aggregate results](bounded-results.json) record the exact checkpoint, index build revision, archive checksum, and index IDs.

## First and warm queries

On 2026-12-16 we ran each mode in a fresh Python process on Windows 11 with an AMD Ryzen 7 7840HS and NVIDIA GeForce RTX 4060 Laptop GPU. Each process loaded the same 561-frame VID74/VID75 index and locally cached SigLIP2 checkpoint. The [timing samples](query-timings.json) include the Git source tree ID (`git rev-parse HEAD:src` at this revision), checkpoint and index ID. This follow-up leaves the original study plot unchanged.

| Mode | Index load (ms) | Model load (s) | First query (ms) | Warm p50 (ms) | Warm p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text` | 63.2 | 10.00 | 648.39 | 20.70 | 24.50 |
| `image` | 29.7 | 7.53 | 706.46 | 59.64 | 68.49 |
| `cached_reference` | 31.4 | 6.98 | 1.30 | 0.34 | 0.55 |
| `fusion_upload` | 39.5 | 7.47 | 573.25 | 66.70 | 79.00 |
| `fusion_cached` | 35.1 | 7.14 | 332.94 | 19.53 | 21.65 |

The first query is one observation after loading. Warm percentiles use the next 20 calls with identical inputs. Operating system caches remained available. Timings exclude imports, file reading for the query PNG, request construction, network and rendering. Uploaded images include decoding and vision inference. Cached references reuse an embedding and need no vision inference, although the harness always loads the model. Fusion weights text and image equally.

To repeat with the local checkpoint and a fresh output directory, run in PowerShell with the research environment active.

```powershell
$env:HF_HUB_OFFLINE = '1'
foreach ($mode in 'text','image','cached_reference','fusion_upload','fusion_cached') {
    sew profile-index --index artifacts/bounded-test --device cuda --repetitions 20 --modality $mode --output "artifacts/timings/$mode.json"
}
```

## Timestamped inspection

| Query | Top result | Dataset label and outcome |
| --- | --- | --- |
| The gallbladder held under traction with a grasper | VID74 at 04:10 | Gallbladder retraction with a grasper. The first result matches. |
| A grasper pulling the gallbladder out of the way | VID75 at 31:21 | A grasper holds a specimen bag. The instrument matches, but the action and target differ. A relevant result appears second. |

The two phrasings refer to the same triplet and yield different top results. The local gallery generator pairs both timestamps with the original samples for inspection. Exact labels can miss plausible visual matches, and the five-procedure archive covers only a limited range of actions.

## Reproduce the study

Set up the [research environment](research-baseline.md) from the repository root. Download the [official Challenge Validation ZIP](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md#cholect50-challenge-validation-set) to `data/bounded-v1/archive.zip`. Use a fresh output directory for each index and evaluation result. Switch `--device cuda` to `--device cpu` on a CPU-only machine.

```sh
python scripts/prepare_bounded.py data/bounded-v1/archive.zip data/bounded-v1/development --phase development
sew build-index --config configs/siglip2-pilot-v1.json --sources data/bounded-v1/development/sources.json --output artifacts/bounded-development --device cuda
python scripts/evaluate_bounded.py artifacts/bounded-development artifacts/bounded-development artifacts/bounded-validation.json --device cuda

python scripts/prepare_bounded.py data/bounded-v1/archive.zip data/bounded-v1/test --phase test
sew build-index --config configs/siglip2-pilot-v1.json --sources data/bounded-v1/test/sources.json --output artifacts/bounded-test --device cuda
python scripts/evaluate_bounded.py artifacts/bounded-development artifacts/bounded-test artifacts/bounded-test.json --settings artifacts/bounded-validation.json --device cuda
sew profile-index --index artifacts/bounded-test --device cuda --repetitions 20 --output artifacts/bounded-profile.json
python scripts/summarize_bounded.py --output artifacts/bounded-results.json

python -m pip install matplotlib==3.10.8
python scripts/plot_bounded.py artifacts/bounded-results.json artifacts/figures
```

Open `artifacts/bounded-gallery.html` in a browser to inspect the two examples. To interact with all held-out samples after evaluation, run `sew research --index artifacts/bounded-test --device cuda`. The public demo uses original synthetic media and runs with `sew demo`.

## Frozen replay

On 2026-12-17, the evaluator at `7814c06` reran validation on VID73 using the existing embeddings. It reproduced the text weight (0.5) and abstention threshold (0.16909541189670563). We applied those settings unchanged to VID74 and VID75. All 36 prompt rows per split matched the recorded reports exactly, including stored rankings and scores. The held-out matched comparison covers 30 prompts with positives. Text, image and fusion mAP remained 0.1294, 0.1330 and 0.1465.

The verifier rebuilt the public summary from the replay, archive audits, held-out index and original warm profile. Only the evaluator's variable `text_query_ms` field was excluded. The latency figure uses the original profile, separate from the December 16 timings. All three PNGs matched byte for byte with Matplotlib 3.10.8 on Windows. Rendering differences on other platforms can fail the byte check even when the data matches.

With the original local runs, audits, checkpoint and indexes available, use fresh output names to preserve the recorded evidence.

```sh
python scripts/evaluate_bounded.py artifacts/bounded-development artifacts/bounded-development artifacts/replay-validation.json --device cuda
python scripts/evaluate_bounded.py artifacts/bounded-development artifacts/bounded-test artifacts/replay-test.json --settings artifacts/replay-validation.json --device cuda
python scripts/verify_bounded.py artifacts/replay-validation.json artifacts/replay-test.json
```

The verifier prints SHA-256 hashes for the matched files. With Matplotlib 3.10.8 and NumPy installed, regenerate just the figures from public data with `python scripts/plot_bounded.py docs/bounded-results.json artifacts/figures`.

## Browser verification · 2026-12-15

Tested in Chrome at revision `9a1b31e` with index `siglip2-bcbfc430ec22911bf7ea`. To replay locally with the recorded index and threshold, run

```sh
sew research --index artifacts/bounded-test --device cuda --text-abstention-report docs/bounded-results.json
```

Select all procedures and mean pooling. Use “The gallbladder held under traction with a grasper” for text and VID74 at 00:06 for the indexed image. Click the first result after each search and compare its start with the player and dataset annotations.

| Search | Observed first result | Dataset action at the selected sample |
| --- | --- | --- |
| Text with withholding enabled | VID74 04:10, cosine 0.177 | grasper / retract / gallbladder |
| Indexed image | VID75 11:21, cosine 0.970 | grasper / retract / gallbladder |
| Equal-weight text and image | VID75 30:24, score 0.568 | grasper / grasp / specimen bag and grasper / pack / gallbladder |

All three clicks sought to the displayed start. Seeking to VID74 00:00 cleared the action list and showed that the sample was missing. Both image-based searches excluded VID74 from all five results. With text withholding enabled, “A needle driver placing a skin suture” cleared the previous results and returned no intervals (0.1601 below 0.1691).

The fused result illustrates a same-instrument error. Its text score of 0.170 and image score of 0.966 put a packing scene ahead of the retraction match found by image alone. This is a post-evaluation interface check against dataset labels, separate from the frozen metrics and pending independent review.
