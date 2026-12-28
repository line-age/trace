"""With the real OCR models (needs TRACE_WEIGHTS_DIR with ppocrv5/): the text stage reads the synthetic sheet."""
import os
from pathlib import Path

import pytest

from lineage_trace import build_graph, start_input

pytestmark = pytest.mark.models
WEIGHTS = os.environ.get("TRACE_WEIGHTS_DIR")


@pytest.mark.skipif(not WEIGHTS or not (Path(WEIGHTS) / "ppocrv5" / "det.onnx").exists(), reason="TRACE_WEIGHTS_DIR with ppocrv5/ not set")
def test_fast_text_mode_reads_the_sheet(sheet, settings):
    settings.agent.mode = "skip"
    final = build_graph(settings).invoke(start_input(sheet, settings, run_id="m1"), {"configurable": {"thread_id": "m1"}})
    assert final["stage"] == "completed" and final["text_prep"]["profile"] in ("plain", "plain_colour")
    import csv
    words = {r["text"].lower() for r in csv.DictReader(open(final["text"]["csv"]))}
    assert "34" in words and "louisville" in words
    assert final["lines"]["n_through_lines"] >= 4
