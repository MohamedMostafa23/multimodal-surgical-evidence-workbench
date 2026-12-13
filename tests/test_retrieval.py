import base64
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError

from surgical_workbench.contracts import Manifest
from surgical_workbench.research_contracts import EncoderConfig, ResearchQuery, TextAbstentionPolicy

try:
    import numpy as np
    from PIL import Image

    from surgical_workbench.research_api import create_app
    from surgical_workbench.retrieval import RetrievalIndex, candidates
except ImportError:
    np = None


def procedure(procedure_id, times):
    return Manifest.model_validate({
        "schema_version": "1.0",
        "procedure": {
            "id": procedure_id, "dataset": "generated", "partition": "train",
            "duration_ms": times[-1] + 1000, "playback": "sampled_frames",
            "annotation_period_ms": 1000,
        },
        "frames": [{
            "id": f"{procedure_id}.f{time}", "procedure_id": procedure_id,
            "source_index": time // 1000, "timestamp_ms": time, "actions": [],
        } for time in times],
    })


class ResearchQueryTests(unittest.TestCase):
    def test_requires_one_modality_and_image_provenance(self):
        for data in ({}, {"text": "clip", "image_frame_id": "ref"},
                     {"image_base64": "AAAA"}, {"text": "clip", "top_k": 0},
                     {"text": "clip", "fusion_text_weight": 0.5},
                     {"text": "clip", "image_frame_id": "ref", "fusion_text_weight": 1.1}):
            with self.subTest(data=data), self.assertRaises(ValidationError):
                ResearchQuery.model_validate(data)


@unittest.skipIf(np is None, "Install the research math dependencies numpy and pillow")
class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.config = EncoderConfig(revision="a" * 40, window_frames=2, stride_frames=1)
        self.first = procedure("first", [0, 1000, 2000, 5000])
        self.second = procedure("second", [0, 1000])
        self.vectors = np.array([
            [1, 0], [0, 1], [-1, 0], [0, -1], [1, 0], [0, 1],
        ], dtype=np.float32)
        self.index = RetrievalIndex([self.first, self.second], self.vectors, self.config, "generated-v1")

    def test_windows_do_not_bridge_missing_samples(self):
        clips = candidates(self.first, self.config)
        self.assertEqual([(clip.start_ms, clip.end_ms) for clip in clips], [(0, 2000), (1000, 3000)])
        self.assertTrue(all(len(clip.frame_ids) == 2 for clip in clips))
        sparse = procedure("sparse", [16000, 23000, 33000])
        self.assertEqual(candidates(sparse, self.config), [])

    def test_mean_and_center_share_candidates_but_rank_differently(self):
        class Encoder:
            def text(self, text):
                return np.array([0, 1], dtype=np.float32)

        center = self.index.search(ResearchQuery(text="arbitrary", pooling="center"), Encoder())
        mean = self.index.search(ResearchQuery(text="arbitrary", pooling="mean"), Encoder())
        self.assertEqual(center.results[0].clip.start_ms, 1000)
        self.assertAlmostEqual(center.results[0].score, 1.0)
        self.assertAlmostEqual(mean.results[0].score, 2 ** -0.5, places=6)
        self.assertEqual({hit.clip.id for hit in center.results}, {hit.clip.id for hit in mean.results})
        self.assertEqual(mean.calibration, "uncalibrated")
        # Changing dataset labels cannot change ranking or candidate construction.
        changed = self.first.model_dump(mode="json")
        changed["frames"][0]["actions"] = [{"instrument": "invented", "verb": "invented", "target": "invented"}]
        changed_index = RetrievalIndex(
            [Manifest.model_validate(changed), self.second], self.vectors, self.config, "generated-v1",
        )
        changed_scores = changed_index.search(ResearchQuery(text="arbitrary"), Encoder())
        self.assertEqual(changed_scores.results, mean.results)

    def test_image_query_excludes_entire_reference_procedure(self):
        query = ResearchQuery(image_frame_id="first.f0")
        result = self.index.search(query)
        self.assertTrue(result.results)
        self.assertEqual({hit.clip.procedure_id for hit in result.results}, {"second"})
        result = self.index.search(ResearchQuery(image_frame_id="first.f0", procedure_id="first"))
        self.assertEqual(result.status, "empty")
        self.assertEqual(result.reason, "no_eligible_candidates")
        self.assertEqual(result.results, ())

    def test_fusion_api_compares_same_candidates_at_each_weight(self):
        class Encoder:
            def text(self, text):
                return np.array([0, 1], dtype=np.float32)

        with TestClient(create_app(self.index, Encoder())) as client:
            for weight in (0, 0.5, 1):
                with self.subTest(weight=weight):
                    response = client.post("/api/v1/research/search", json={
                        "text": "action", "image_frame_id": "second.f0",
                        "pooling": "center", "fusion_text_weight": weight,
                    })
                    self.assertEqual(response.status_code, 200)
                    result = response.json()
                    self.assertEqual(result["fusion_text_weight"], weight)
                    self.assertEqual({hit["clip"]["start_ms"] for hit in result["results"]}, {0, 1000})
                    self.assertEqual({hit["clip"]["procedure_id"] for hit in result["results"]}, {"first"})
                    self.assertEqual(result["results"][0]["clip"]["start_ms"], 1000 if weight == 1 else 0)
                    for hit in result["results"]:
                        self.assertEqual(hit["score_type"], "weighted_cosine_similarity")
                        parts = hit["modality_scores"]
                        self.assertAlmostEqual(hit["score"], weight * parts["text"] + (1 - weight) * parts["image"])

    def test_text_abstention_is_optional_and_bound_to_the_frame_index(self):
        class Encoder:
            def text(self, text):
                return np.array([1, 0] if text == "strong" else [0.6, 0.8], dtype=np.float32)

        config = EncoderConfig(revision="a" * 40, window_frames=1, stride_frames=1)
        index = RetrievalIndex([procedure("first", [0])], np.array([[1, 0]]), config, "frame-index")
        policy = TextAbstentionPolicy(index_version="frame-index", threshold=1)
        endpoint = "/api/v1/research/search"
        with TestClient(create_app(index, Encoder(), text_policy=policy)) as client:
            raw = client.post(endpoint, json={"text": "weak"}).json()
            self.assertEqual(raw["status"], "ranked")
            withheld = client.post(endpoint, json={"text": "weak", "abstain_low_score": True}).json()
            self.assertEqual(withheld["status"], "abstained")
            self.assertEqual(withheld["reason"], "below_text_threshold")
            self.assertEqual(withheld["results"], [])
            self.assertAlmostEqual(withheld["text_abstention"]["top_score"], 0.6)
            accepted = client.post(endpoint, json={"text": "strong", "abstain_low_score": True}).json()
            self.assertEqual(accepted["status"], "ranked")
            self.assertEqual(accepted["text_abstention"]["top_score"], 1)
            for extra in ({"procedure_id": "first"}, {"image_frame_id": "first.f0", "fusion_text_weight": 0.5}):
                invalid = client.post(endpoint, json={"text": "weak", "abstain_low_score": True, **extra})
                self.assertEqual(invalid.status_code, 422)
        for unavailable in (None, TextAbstentionPolicy(index_version="other-index", threshold=1)):
            with TestClient(create_app(index, Encoder(), text_policy=unavailable)) as client:
                self.assertEqual(client.post(endpoint, json={
                    "text": "weak", "abstain_low_score": True,
                }).status_code, 422)

    def write_index(self, root):
        np.save(root / "frames.npy", self.vectors, allow_pickle=False)
        png = io.BytesIO()
        Image.new("RGB", (4, 4), "red").save(png, format="PNG")
        media_path = root / "frame.png"
        media_path.write_bytes(png.getvalue())
        media_hash = hashlib.sha256(png.getvalue()).hexdigest()
        metadata = {
            "schema_version": "1.0", "config": self.config.model_dump(mode="json"),
            "manifests": [manifest.model_dump(mode="json") for manifest in (self.first, self.second)],
            "embeddings_sha256": hashlib.sha256((root / "frames.npy").read_bytes()).hexdigest(),
            "media": [{"frame_id": frame.id, "path": str(media_path), "sha256": media_hash}
                      for frame in self.index.frames],
        }
        metadata["index_version"] = "siglip2-" + hashlib.sha256(
            json.dumps(metadata, sort_keys=True).encode()
        ).hexdigest()[:20]
        (root / "index.json").write_text(json.dumps(metadata), encoding="utf-8")
        return media_path

    def test_api_query_to_seek_and_cache_corruption(self):
        class Encoder:
            def text(self, text):
                return np.array([0, 1], dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media_path = self.write_index(root)
            index = RetrievalIndex.load(root)
            with TestClient(create_app(index, Encoder())) as client:
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/api/v1/research/session").status_code, 200)
                response = client.post("/api/v1/research/search", json={"text": "retract", "pooling": "center"})
                self.assertEqual(response.status_code, 200)
                hit = response.json()["results"][0]
                self.assertEqual(hit["clip"]["start_ms"], 1000)
                self.assertEqual(hit["preview_frame_id"], "first.f1000")
                self.assertEqual(client.get("/api/v1/research/frames/first.f1000").content, media_path.read_bytes())
                self.assertEqual(client.get("/api/v1/research/frames/unknown").status_code, 404)
                bad = client.post("/api/v1/research/search", json={
                    "image_base64": "invalid!", "image_procedure_id": "external",
                })
                self.assertEqual(bad.status_code, 422)
                media_path.write_bytes(b"changed")
                self.assertEqual(client.get("/api/v1/research/frames/first.f1000").status_code, 409)
            with (root / "frames.npy").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                RetrievalIndex.load(root)

    def test_uploaded_image_and_exact_duplicate_exclusion(self):
        class Encoder:
            def images(self, images):
                return np.array([[1, 0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_index(root)
            index = RetrievalIndex.load(root)
            query = ResearchQuery(
                image_base64=base64.b64encode(path.read_bytes()).decode(),
                image_procedure_id="external",
            )
            result = index.search(query, Encoder())
            self.assertEqual(result.status, "empty")

    def test_uploaded_image_is_encoded_and_only_other_procedures_are_ranked(self):
        class Encoder:
            def images(self, images):
                self.image_size = images[0].size
                return np.array([[1, 0]], dtype=np.float32)

        png = io.BytesIO()
        Image.new("RGB", (4, 4), "blue").save(png, format="PNG")
        encoder = Encoder()
        result = self.index.search(ResearchQuery(
            image_base64=base64.b64encode(png.getvalue()).decode(),
            image_procedure_id="first",
        ), encoder)
        self.assertEqual(encoder.image_size, (4, 4))
        self.assertEqual({hit.clip.procedure_id for hit in result.results}, {"second"})

    def test_invalid_embedding_cache_is_rejected(self):
        for vectors in (self.vectors[:-1], np.zeros_like(self.vectors), np.full_like(self.vectors, np.nan)):
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                RetrievalIndex([self.first, self.second], vectors, self.config, "generated-v1")
