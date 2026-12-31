import unittest

from surgical_workbench.cholect50 import BOUNDED_PROTOCOL
from surgical_workbench.contracts import Manifest
from surgical_workbench.research_contracts import EncoderConfig

try:
    import numpy as np
    from surgical_workbench.temporal_data import REVISION, RetrievalIndex, build_splits
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "PIL"}:
        raise
    np = None


def procedure(video, role, offset=0):
    pid = f"{BOUNDED_PROTOCOL}.{video}"
    action = dict(instrument="grasper", verb="grasp", target="liver")
    unknown = dict(instrument="hook", verb="null_verb", target="null_target")
    return Manifest.model_validate({
        "schema_version": "1.0",
        "procedure": dict(id=pid, dataset=BOUNDED_PROTOCOL, partition=role,
                          playback="sampled_frames", annotation_period_ms=1000, duration_ms=11000),
        "frames": [dict(id=f"{pid}.f{i}", procedure_id=pid, timestamp_ms=i*1000+offset,
                        source_index=i, actions=[unknown] + ([action] if i < 4 else []))
                   for i in [0, 1, 2, 3, 4, 6, 8, 9]],
    })


def cache(*manifests):
    return RetrievalIndex(list(manifests), np.eye(sum(len(m.frames) for m in manifests)),
                          EncoderConfig(revision=REVISION, window_frames=1, stride_frames=1), "fixture")


@unittest.skipIf(np is None, "Install NumPy and Pillow")
class TemporalDataTests(unittest.TestCase):
    def setUp(self):
        self.a = procedure("VID68", "train")
        self.b = procedure("VID70", "train")
        self.v = procedure("VID73", "validation")

    def test_alignment_and_gap_safe_order(self):
        index = cache(self.v, self.b, self.a)
        splits = build_splits(index)
        train = splits["train"]
        self.assertEqual(train.features.shape, (4, 4, 24))
        self.assertEqual(len(splits["validation"].windows), 2)
        self.assertEqual([w.clip.start_ms for w in train.windows], [0, 1000, 0, 1000])
        np.testing.assert_array_equal(train.features.argmax(-1),
                                      [[16,17,18,19], [17,18,19,20], [8,9,10,11], [9,10,11,12]])
        self.assertEqual(train.windows[0].clip.end_ms, 4000)
        self.assertEqual(index.config.window_frames, 1)

    def test_partial_match_is_neither_persistent_nor_hard_negative(self):
        first, partial = build_splits(cache(self.a, self.b, self.v))["validation"].windows
        self.assertEqual(first.persistent, {"grasper/grasp/liver"})
        self.assertFalse(partial.persistent)
        self.assertFalse(partial.hard_negative("grasper/grasp/liver"))
        self.assertTrue(partial.hard_negative("grasper/retract/liver"))
        self.assertFalse(partial.hard_negative("hook/dissect/liver"))

    def test_partition_and_clock_guards(self):
        with self.assertRaisesRegex(ValueError, "split"):
            build_splits(cache(self.a, self.b, procedure("VID73", "train")))
        with self.assertRaisesRegex(ValueError, "aligned"):
            build_splits(cache(self.a, self.b, procedure("VID73", "validation", 1)))
        fake_test = cache(procedure("VID74", "test"), procedure("VID75", "test"))
        with self.assertRaisesRegex(ValueError, "split"):
            build_splits(fake_test)
        self.assertEqual(set(build_splits(fake_test, test=True)), {"test"})
