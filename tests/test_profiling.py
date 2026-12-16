"""Exercise the profiler without downloading a model or requiring a GPU."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from surgical_workbench.research_cli import PROFILE_MODES

try:
    from surgical_workbench.profiling import profile_index
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "PIL"}:
        raise
    profile_index = None


@unittest.skipIf(profile_index is None, "Install NumPy and Pillow for research tests")
class ProfileTests(unittest.TestCase):
    def measure(self, mode=None):
        index = MagicMock()
        index.frames = [SimpleNamespace(id="demo.f1", procedure_id="demo")]
        index.frame_path.return_value.read_bytes.return_value = b"fixture"
        index.search.side_effect = [
            SimpleNamespace(query_ms=ms) for ms in (500, 2, 4) * len(PROFILE_MODES)
        ]
        modules = {"torch": MagicMock(), "surgical_workbench.encoder": MagicMock()}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, modules),
            patch("surgical_workbench.profiling.RetrievalIndex.load", return_value=index),
        ):
            report = profile_index(Path(directory), "cpu", 2, mode)
        return report["queries"], index.search.call_args_list

    def test_isolated_fusion_excludes_first_query_from_warm_percentiles(self):
        queries, calls = self.measure("fusion_upload")
        self.assertEqual(list(queries), ["fusion_upload"])
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[0].args[0].image_base64)
        self.assertEqual(calls[0].args[0].fusion_text_weight, 0.5)
        timing = queries["fusion_upload"]
        self.assertTrue(timing["first_in_process"])
        self.assertEqual(timing["first_query_ms"], 500)
        self.assertEqual(timing["samples_ms"], [2, 4])
        self.assertEqual(timing["p50_ms"], 3)
        self.assertAlmostEqual(timing["p95_ms"], 3.9)

    def test_shared_process_marks_only_first_mode_as_cold(self):
        queries, _ = self.measure()
        self.assertEqual(tuple(queries), PROFILE_MODES)
        self.assertEqual([k for k, v in queries.items() if v["first_in_process"]], ["text"])
