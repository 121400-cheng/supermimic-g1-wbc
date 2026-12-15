"""Portable Horizon checks, independent of a large model download."""

import numpy as np
import pytest

from tools import run_horizon as demo


def test_only_two_horizon_actors_and_verified_references(tmp_path):
    assert {s for s in demo.PAYLOAD if s.endswith(".onnx")} == {
        f"models/horizon_s{i}/perceptive.onnx" for i in (1, 2)}
    for name in demo.PAYLOAD:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("".join(f"{demo.sha(tmp_path / name)}  {name}\n" for name in sorted(demo.PAYLOAD)))
    demo.verify_files(tmp_path)
    (tmp_path / "models/horizon_s1/example.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        demo.verify_files(tmp_path)


def test_fallback_checks_every_frame_and_preserves_inputs():
    packets = np.zeros((5, 999), dtype=np.float32)
    packets[0, -2:] = -9.
    keep = packets.copy()
    actions = np.zeros((5, 29), dtype=np.float32)
    seen = []

    def valid(x):
        seen.append(x[:, -2:].copy())
        return actions.copy()

    assert demo.fallback(valid, packets, actions, actions + 1e-5) < demo.ATOL
    assert np.array_equal(packets, keep)
    np.testing.assert_allclose(np.stack(seen), np.repeat(np.asarray(demo.INVALID)[:, None], 5, axis=1))

    def inconsistent(x):
        # Within the cross-runtime tolerance, yet different within this runtime.
        return actions + (1e-7 if x[0, -2] > 1 else 0.)

    with pytest.raises(ValueError, match="Inconsistent"):
        demo.fallback(inconsistent, packets, actions, actions)
    with pytest.raises(ValueError, match="natural"):
        demo.fallback(valid, packets, actions + 1e-7, actions)


@pytest.mark.parametrize("offset", [np.nan, np.inf, 1.1e-4])
def test_large_or_nonfinite_action_errors_are_rejected(offset):
    base = np.zeros((4, 29), dtype=np.float32)
    with pytest.raises(ValueError):
        demo.error("reference", base + offset, base)
