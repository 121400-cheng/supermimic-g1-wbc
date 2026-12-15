"""Portable Fusion demo checks without a local trained model."""

import numpy as np
import pytest

from tools import run_fusion as demo


def test_package_checks_every_payload_before_loading_models(tmp_path):
    for name in demo.PAYLOAD:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    lines = [f"{demo.sha(tmp_path / path)}  {path}\n" for path in sorted(demo.PAYLOAD)]
    sums = tmp_path / "SHA256SUMS"
    for bad in (lines[:-1], lines + lines[:1], lines + ["0  ../escape\n"]):
        sums.write_text("".join(bad))
        with pytest.raises(ValueError):
            demo.verify_files(tmp_path)
    sums.write_text("".join(lines))
    demo.verify_files(tmp_path)
    (tmp_path / "models/fusion_s1/phase.pt").write_bytes(b"altered")
    with pytest.raises(ValueError, match="phase.pt"):
        demo.verify_files(tmp_path)


def test_demo_error_requires_matching_shape_finite_values_and_absolute_tolerance():
    expected = np.ones((demo.N, 29), dtype=np.float32)
    assert demo.error("ok", expected, expected) == 0
    for wrong in (expected[:1], expected + 2 * demo.ATOL, expected * np.nan, expected * np.inf):
        with pytest.raises(ValueError):
            demo.error("actions", wrong, expected)
    with pytest.raises(ValueError):
        demo.error("actions", expected * np.inf, expected * np.inf)
