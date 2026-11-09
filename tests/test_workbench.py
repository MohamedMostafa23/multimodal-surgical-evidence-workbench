import copy
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError

from surgical_workbench import demo
from surgical_workbench.api import app
from surgical_workbench.cholect50 import FOLD, PNG_SIGNATURE, load_procedure
from surgical_workbench.contracts import Manifest


class WorkbenchSmoke(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_search_to_playback(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        manifest = Manifest.model_validate(self.client.get("/api/v1/demo/manifest").json())
        response = self.client.post("/api/v1/search", json={
            "text": demo.EXAMPLES[0], "procedure_id": manifest.procedure.id,
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "matched")
        self.assertEqual(body["model_version"], "fixture-exact-v1")
        evidence = body["evidence"]
        self.assertEqual([row["clip"]["start_ms"] for row in evidence], [6000, 17000])
        self.assertEqual([row["clip"]["end_ms"] for row in evidence], [10000, 20000])
        for row in evidence:
            self.assertEqual(row["action"]["target"], "cystic duct")
            self.assertIsNone(row["confidence"])
            frame = next(frame for frame in manifest.frames if frame.id == row["preview_frame_id"])
            self.assertEqual(frame.timestamp_ms, row["clip"]["start_ms"])
            self.assertIn(frame.id, row["supporting_frame_ids"])
            image = self.client.get(f"/api/v1/demo/frames/{frame.id}")
            self.assertEqual(image.headers["content-type"], "image/svg+xml")
            self.assertIn(f"FRAME {frame.source_index:02d}", image.text)

    def test_abstention_and_input_validation(self):
        for query, reason in (
            ({"text": "Do not clip the cystic duct"}, "unsupported_query"),
            ({"text": "Use the clip applier"}, "unsupported_query"),
            ({"image_frame_id": "demo-01.f6"}, "unsupported_modality"),
            ({"text": "clip the cystic duct", "procedure_id": "another"}, "no_matching_interval"),
        ):
            with self.subTest(query=query):
                result = self.client.post("/api/v1/search", json=query).json()
                self.assertEqual(result["status"], "abstained")
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["evidence"], [])
        self.assertEqual(self.client.post("/api/v1/search", json={}).status_code, 422)
        self.assertEqual(self.client.get("/api/v1/demo/frames/missing").status_code, 404)

    def test_manifest_rejects_invalid_temporal_relationships(self):
        data = demo.MANIFEST.model_dump(mode="json")
        for field, value in (("end_ms", 4000), ("end_ms", 23000), ("procedure_id", "other"),
                             ("frame_ids", ["demo-01.f5"]), ("frame_ids", ["demo-01.f3", "demo-01.f2"])):
            with self.subTest(field=field, value=value):
                invalid = copy.deepcopy(data)
                invalid["clips"][0][field] = value
                with self.assertRaises(ValidationError):
                    Manifest.model_validate(invalid)
        data["frames"][1]["timestamp_ms"] = 0
        with self.assertRaises(ValidationError):
            Manifest.model_validate(data)


class IngestSmoke(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "labels").mkdir()
        self.images = self.root / "videos" / "VID68"
        self.images.mkdir(parents=True)

    def write_fixture(self, indices):
        for index in indices:
            (self.images / f"{index:06}.png").write_bytes(PNG_SIGNATURE)
        (self.root / "labels" / "VID68.json").write_text(json.dumps({
            "video": 68, "fps": 1, "num_frames": len(indices),
            "categories": {"triplet": {"17": "grasper,retract,gallbladder"}},
            "annotations": {str(index): [[17], [17], [-1]] for index in indices},
        }), encoding="utf-8")

    def test_complete_procedure_clock(self):
        self.write_fixture([0, 1, 2])
        manifest = load_procedure(self.root, "VID68")
        self.assertEqual(manifest.procedure.partition, "train")
        self.assertEqual(manifest.procedure.duration_ms, 3000)
        self.assertEqual([frame.timestamp_ms for frame in manifest.frames], [0, 1000, 2000])
        self.assertEqual(len(manifest.frames[1].actions), 1)
        self.assertEqual(manifest.frames[1].actions[0].target, "gallbladder")
        (self.images / "000001.png").unlink()
        with self.assertRaisesRegex(ValueError, "complete"):
            load_procedure(self.root, "VID68")

    def test_sparse_challenge_sample_keeps_source_time(self):
        self.write_fixture([16, 23, 33])
        manifest = load_procedure(self.root, "VID68", challenge_pilot=True)
        self.assertEqual(manifest.procedure.dataset, "cholect50-challenge-val-pilot")
        self.assertEqual([frame.timestamp_ms for frame in manifest.frames], [16000, 23000, 33000])
        self.assertEqual(manifest.clips, ())

    def test_fold_is_disjoint_and_test_is_held_out(self):
        partitions = FOLD["partitions"]
        self.assertEqual([len(partitions[name]) for name in ("train", "validation", "test")], [35, 5, 10])
        self.assertEqual(len(set(sum(partitions.values(), []))), 50)
        with self.assertRaisesRegex(ValueError, "train or validation"):
            load_procedure(self.root, "VID79", challenge_pilot=True)
