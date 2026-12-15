"""Boundary and provenance checks for the independent Tempo sensitivity report."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools import tempo_debounce as td


def test_short_unload_followed_by_genuine_crossing():
    other = np.zeros(340)
    first = np.full(340, 40.0)
    other[:23] = other[24:30] = other[40:45] = 40.0
    assert td.reloads(other, first, 20) == dict(
        raw_ms=8,
        filtered_ms=40,
        raw_unload_ms=2,
        loaded_at_touch=True,
        first_still_loaded=True,
    )
    other[30] = 40.0
    assert td.reloads(other, first, 20)["filtered_ms"] == 0
    assert td.reloads(other, first, 20)["raw_ms"] == 8


def test_confirmation_fits_window_inclusive():
    other = np.zeros(321)
    first = np.zeros_like(other)
    other[316:] = 40.0
    result = td.reloads(other, first, 20)
    assert result["raw_ms"] == result["filtered_ms"] == 592
    assert result["first_still_loaded"] is False
    assert td.reloads(other[:-1], first[:-1], 20)["filtered_ms"] is None
    assert td.reloads(other, first, None)["raw_ms"] is None
    other[316] = 39.99
    result = td.reloads(other, first, 20)
    assert result["raw_ms"] == result["filtered_ms"] == 0


def test_missing_prehistory_is_not_evidence_of_unload():
    other = np.zeros(330)
    first = np.zeros_like(other)
    other[3:8] = 41.0
    result = td.reloads(other, first, 1)
    assert result["raw_ms"] == 4 and result["filtered_ms"] == 0
    other[:] = 0.0
    other[10:15] = 40.0
    assert td.reloads(other, first, 1)["filtered_ms"] == 18
    with pytest.raises(ValueError):
        td.reloads(other, first[:-1], 1)


def test_panel_and_source_alignment():
    doc = json.loads(td.OUT.read_bytes())
    original = json.loads(td.ORIGINAL.read_bytes())
    assert doc["tempo_sha256"] == td.sha(td.ORIGINAL)
    assert doc["source_sha256"] == td.sha(Path(td.__file__))
    for k in ("summary_sha256", "matrix_sha256"):
        assert doc[k] == original[k]
    for filename, digest in doc["dependencies"].items():
        assert td.sha(Path(filename)) == digest
    assert len(doc["summary"]) == 9
    assert doc["protocol"]["csv_count"] == 450
    rows = doc["rows"]
    assert td.analyze(rows) == {k: doc[k] for k in ("summary", "pairs", "rows")}
    with pytest.raises(ValueError):
        td.analyze(rows[:-1] + rows[:1])
    for arm, s in doc["summary"].items():
        ref = original["stats"]["gaps"]["arms"][arm]
        assert (s["raw_n"], s["raw_ms"]) == (ref["transfers"], ref["transfer_ms"])
        assert s["raw_n"] == s["unchanged_n"] + s["short_unload_n"]
        assert s["filtered_n"] == s["unchanged_n"] + s["delayed_n"]
        assert s["short_unload_n"] == s["delayed_n"] + s["lost_n"]
    s = doc["summary"]["tempo"]
    assert (s["raw_n"], s["raw_ms"], s["filtered_n"], s["filtered_ms"]) == (
        42,
        112,
        39,
        264,
    )
    pairs = doc["pairs"]["tempo_vs_landing"]
    assert pairs["raw_ms"]["paired_n"] == 42 and pairs["filtered_ms"]["paired_n"] == 38
    assert (
        pairs["raw_ms"]["median_delta_ms"]
        == pairs["filtered_ms"]["median_delta_ms"]
        == 0
    )


@pytest.mark.skipif(
    os.getenv("TEMPO_DEBOUNCE_REPLAY") != "1",
    reason="Requires local 630-episode Tempo run",
)
def test_full_replay(tmp_path):
    out = tmp_path / "debounce.json"
    td.run(out)
    assert out.read_bytes() == td.OUT.read_bytes()
