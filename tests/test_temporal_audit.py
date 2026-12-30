import unittest

from scripts.audit_temporal import audit
from surgical_workbench.contracts import Manifest


def fixture(seconds, role="train", offset=0):
    return Manifest.model_validate({
        "schema_version": "1.0",
        "procedure": {"id": "p", "dataset": "fixture", "partition": role,
                      "duration_ms": 20000, "playback": "sampled_frames",
                      "annotation_period_ms": 1000},
        "frames": [
            {"id": f"f{i}", "procedure_id": "p", "source_index": i,
             "timestamp_ms": i * 1000 + offset,
             "actions": [{"instrument": "grasper", "verb": "null_verb", "target": "null_target"}]
             + ([{"instrument": "grasper", "verb": "grasp", "target": "liver"}] if i < 4 else [])}
            for i in seconds
        ],
    })


class TemporalAuditTests(unittest.TestCase):
    def test_overlap_changes_and_missing_seconds(self):
        result = audit(fixture([0, 1, 2, 3, 4, 6, 7, 8, 9]))
        self.assertEqual(result, dict(frames=9, windows=3, disjoint=2, persistent_windows=1,
                                      distinct_persistent_actions=1, changed_windows=1))

    def test_adjacent_disjoint_windows(self):
        self.assertEqual(audit(fixture(range(8)))["disjoint"], 2)

    def test_reject_test_partition_and_offset(self):
        with self.assertRaisesRegex(ValueError, "held-out"):
            audit(fixture(range(4), role="test"))
        with self.assertRaisesRegex(ValueError, "timestamp"):
            audit(fixture(range(4), offset=100))
