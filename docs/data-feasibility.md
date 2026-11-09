# F0 data feasibility · 2026-11-09

| Asset | Verified availability | F0 use |
| --- | --- | --- |
| CholecT50 full release | CAMMA uses a request form. The documented layout pairs 1 fps PNG sequences with per-procedure JSON. No full release was available locally. | First research protocol is CholecT50 cross-validation fold 1 with sampled playback. |
| CholecT50 Challenge Validation | CAMMA's public ZIP responded and its file listing contained VID68, VID70, VID73, VID74, and VID75. | Use six PNGs and corresponding labels from VID68 for an ingest-only pilot. |
| Native video | CAMMA distributes native 25 fps Cholec80 separately. CAMMA's SurgLatentGraph project also mentions native CholecT50 assets. No authorized native pair with verified triplet-to-video timing was available for this project. | Native playback requires authorization and alignment verification. |
| CholecT45 | The request-gated release covers 45 overlapping procedures and publishes 1 fps PNGs with separate frame-indexed text annotation tables. | If selected, record the protocol as **CholecT45 cross-validation fold 1**, implement its own adapter, and regenerate all evaluation artifacts. |

[CholecT50 downloads](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md) · [CholecT50 format](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Format.md) · [CAMMA datasets](https://camma.unistra.fr/datasets/) · [SurgLatentGraph asset note](https://github.com/CAMMA-public/SurgLatentGraph#datasetannotation-downloads) · [CholecT45](https://github.com/CAMMA-public/cholect45#download-dataset)

## Acquisition and isolation

Use the request form on the official download page for the full release. Keep the archive, extracted media, annotations, and generated manifests under the ignored `data/` directory or in a separate local research folder. CAMMA releases CholecT50 under CC BY-NC-SA 4.0 and requests attribution to the associated publications. The repository's synthetic demo has its own original fixtures. Review terms for any model, dataset, checkpoint, and derived artifact before release. [Dataset license](https://github.com/CAMMA-public/cholect50/blob/master/LICENSE) · [Dataset publication](https://arxiv.org/abs/2109.03223)

[fold1.json](../src/surgical_workbench/fold1.json) pins the official loader's fold-1 assignment with 35 train, 5 validation, and 10 test procedures. The F0 importer accepts train and validation IDs only. All five IDs listed in the public challenge archive fall in the train partition under this research split. The challenge archive and the full research release remain separately identified. CholecT50 overlaps Cholec80 and other CAMMA datasets, so any new asset must be audited against the exact configured partitions before use. [Official splits](https://arxiv.org/abs/2204.05235) · [CAMMA overlap audit](https://github.com/CAMMA-public/camma_dataset_overlaps)

## Reproduce the local check

For the public pilot, use the Challenge Validation ZIP on the download page. Extract `labels/VID68.json` and the six `videos/VID68/` PNG members named `000016`, `000023`, `000033`, `000040`, `000047`, and `000054` under `data/challenge-pilot/`. Keep CAMMA's accompanying license and README with the sample.

```sh
sew ingest-cholect50 data/challenge-pilot VID68 --challenge-pilot --output data/challenge-pilot/manifest.json --review-html data/challenge-pilot/review.html
sew validate data/challenge-pilot/manifest.json
```

Open the generated `review.html` locally. Select **33 s** to load `000033.png` with the triplet from JSON key `33`. The pilot retains the six source indices at 16, 23, 33, 40, 47, and 54 seconds on the 1 fps sample clock. It shows the observed frames at those positions. Gaps remain unobserved, and sparse pilot rows produce no clip or localization labels. The sample duration ends at the final extracted sample plus one second and is specific to this partial manifest.

For a complete authorized export, run the same command without `--challenge-pilot` and point it at the extracted release root and a fold 1 training or validation ID. The complete importer checks procedure ID, 1 fps metadata, frame filename format, image signature, zero-based continuity, and equality of the frame indices and annotation keys. Its strict full-release shape has been exercised with generated fixtures. The six-frame public pilot exercises the sparse adapter with actual PNG/JSON pairs.

## Timing decision

Use coarse localization at 1-second annotation resolution after the full dataset is available. Pair each source index with its JSON key and map it to the sampled clock as `timestamp_ms = source_index * 1000`. Any native-video path needs documented media provenance, presentation timestamps, offsets or edits, and corresponding sampled-frame checks near the beginning, middle, and end. Record any discrepancy before admitting a procedure into that protocol.
