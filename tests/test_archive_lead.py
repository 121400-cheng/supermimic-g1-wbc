"""Lead offline kit validation without large weight files."""
import numpy as np
import pytest

from tools import run_lead as demo


def test_lead_archive_requires_both_checkpoints_and_exact_inventory(tmp_path):
    names = sorted(demo.PAYLOAD)
    for name in names:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(name.encode())
    lines = [f"{demo.sha(tmp_path / name)}  {name}\n" for name in names]
    sums = tmp_path / "SHA256SUMS"
    for malformed in (lines[:-1], lines + lines[:1], lines + ["0  ../unlisted\n"]):
        sums.write_text("".join(malformed))
        with pytest.raises(ValueError, match="SHA256SUMS"):
            demo.verify_files(tmp_path)
    sums.write_text("".join(lines))
    demo.verify_files(tmp_path)
    (tmp_path / "models/lead_s2/touchdown.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        demo.verify_files(tmp_path)


def test_lead_archive_refuses_nonfinite_or_large_action_error():
    x = np.zeros((60, 29), dtype=np.float32)
    assert demo.error("ref", x, x) == 0
    for bad in (x[:1], x + 2 * demo.ATOL, x + np.nan, x + np.inf):
        with pytest.raises(ValueError):
            demo.error("ref", bad, x)
