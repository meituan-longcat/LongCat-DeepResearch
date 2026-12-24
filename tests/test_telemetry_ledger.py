import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from longcat_deepresearch import telemetry


class TelemetryLedgerTest(unittest.TestCase):
    @patch.dict(os.environ, {"DR_USAGE_TELEMETRY": "on"})
    def test_unicode_separators_do_not_split_json_records(self):
        with tempfile.TemporaryDirectory() as directory:
            for separator in ("\u0085", "\u2028", "\u2029"):
                with telemetry.scope(run_dir=directory, trajectory_id=f"a{separator}b"):
                    telemetry.record_tool_batch(
                        [{"id": "one", "function": {"name": "web_search"}}],
                        allowed_call_ids={"one"},
                    )

            path = Path(directory) / "telemetry" / "events.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write('null\n{"event":')

            summary = telemetry.write_summary(directory)
            self.assertEqual(summary["totals"]["search_calls"], 3)

    def test_no_events(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = telemetry.write_summary(directory)
            self.assertEqual(summary["by_actor"], [])
            self.assertEqual(summary["totals"]["llm_calls"], 0)
