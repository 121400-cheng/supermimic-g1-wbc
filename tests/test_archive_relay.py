"""Independent Relay runner checks, without real models or simulation downloads."""
import numpy as np
import pytest

from tools import run_relay as demo


def test_bundle_excludes_direct_graph_and_detects_corruption(tmp_path):
    assert {k for k in demo.PAYLOAD if k.endswith(".onnx")} == {
        f"models/relay_s{i}/perceptive.onnx" for i in (1, 2)}
    for name in demo.PAYLOAD:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    sums = "".join(f"{demo.sha(tmp_path/name)}  {name}\n" for name in sorted(demo.PAYLOAD))
    (tmp_path/"SHA256SUMS").write_text(sums)
    demo.verify_files(tmp_path)
    (tmp_path/"models/relay_s2/example.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        demo.verify_files(tmp_path)


def test_injection_and_restore_are_strict_and_non_mutating():
    packets = np.zeros((3, 999), np.float32)
    packets[:, -2:] = [[-9., -9.], [.3, .6], [.2, .5]]
    initial = packets.copy()
    base = np.zeros((3, 29), np.float32)
    actions = base.copy()
    actions[1:, 0] = .1
    seen = []

    def infer(x):
        seen.append(x[:, -2:].copy())
        return (actions[1:] if len(x) == 2 else base).copy()

    assert demo.fallback(infer, packets, actions, base+1.e-5) < demo.ATOL
    assert np.array_equal(initial, packets)
    np.testing.assert_allclose(np.stack(seen[:-1]), np.repeat(np.asarray(demo.INVALID)[:, None], 3, axis=1))
    assert np.array_equal(seen[-1], packets[1:, -2:])
    with pytest.raises(ValueError, match="Inconsistent"):
        demo.fallback(lambda x: infer(x)+(1.e-7 if x[0, -2] == .5 else 0.), packets, actions, base)
    with pytest.raises(ValueError, match="natural"):
        demo.fallback(infer, packets, actions+1.e-7, base)
    with pytest.raises(ValueError, match="after bypass"):
        demo.fallback(lambda x: infer(x)+(1.e-7 if len(x) == 2 else 0.), packets, actions, base)


@pytest.mark.parametrize("offset", [np.nan, np.inf, 1.1e-4])
def test_nonfinite_or_out_of_tolerance_action(offset):
    a = np.zeros((2, 29), np.float32)
    with pytest.raises(ValueError):
        demo.error("Relay", a+offset, a)
