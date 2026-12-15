from pathlib import Path
from zipfile import ZipFile
import pytest
from tools import compare_anchor_routes as routes


def test_paired_links_in_archive(tmp_path):
    folder = Path("review/g1-anchor")
    data = routes.analyze(folder)
    with ZipFile(tmp_path / "review.zip", "w") as f:
        for k in ("summary", "split", "replication", "trace"):
            f.write(folder / (k + ".json"), k + ".json")
    assert routes.analyze(tmp_path / "review.zip") == data
    assert list(data["main"]["lite_minus_short"].values()) == [0, 0, 1, 2, 0]
    assert list(data["replication"]["leave_one_route_out"].values()) == [0, -1, -1, -1]


def test_reject_missing_and_duplicate_pairs():
    _, (cases, rows) = routes.read_review(Path("review/g1-anchor"))
    with pytest.raises(ValueError, match="Incomplete"):
        routes.matched(cases, rows[:-1], 4)
    with pytest.raises(ValueError, match="Duplicate"):
        routes.matched(cases, rows[1:] + rows[1:2], 4)
