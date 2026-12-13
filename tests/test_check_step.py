import numpy as np
import pytest

from tools.check_step import actions, audit_episode, phase_labels, phase_summary, save_predictions, scan_gate, summarize
from tools.step_data import examples, sha


def telemetry(n):
    fields = ["t", "x", "z_stance", "survived", "stop", "fail_drop", "torso_tilt_deg", "pelvis_tilt_deg"]
    fields += [f"{side}_{key}" for side in ("left", "right")
               for key in ("ankle_x", "sole_z", "support_fz", "wall")]
    d = np.zeros(n, dtype=[(k, "f8") for k in fields])
    d["t"] = (1+np.arange(n))/500
    d["survived"] = 1
    d["x"] = np.arange(n)/100
    d["left_ankle_x"] = d["x"]+.05
    d["right_ankle_x"] = d["x"]-.03
    return d


def test_pre_step_anchor_future_and_no_negative_start():
    d = telemetry(70)
    d["left_support_fz"][[9, 19]] = 20
    d["left_support_fz"][59] = 19.99
    d["right_support_fz"][[49, 59, 69]] = 20
    pred = np.zeros((7, 2, 6))
    pred[:3, 1, 5] = 1
    pred[1:3, 0, 4] = 1
    y = phase_labels(d, pred)
    assert y["canonical"].tolist() == y["valid"].tolist() == [False, True, True]
    np.testing.assert_allclose(y["xf"][1:], [[.55, .47], [.55, .47]])
    s = phase_summary([y], report_z=False)
    assert s["all_future"]["feet"] == 6
    assert s["canonical"]["future"]["feet"] == 4
    assert s["canonical"]["future"]["accuracy"] == s["canonical"]["current"]["accuracy"] == 1
    assert s["valid"]["hold"]["accuracy"] == 0
    assert s["valid"]["future_on_changes"]["feet"] == 4
    assert "z_mae_m" not in s["valid"] and "zf_mae_m" not in s["valid"]
    assert phase_summary([y], True)["canonical"]["zf_mae_m"] == 0


@pytest.mark.parametrize("ticks,forecast", [(1, 0), (49, 0), (50, 1), (59, 1), (60, 2)])
def test_censor_incomplete_windows(ticks, forecast):
    y = phase_labels(telemetry(ticks), np.zeros(((ticks+9)//10, 2, 6)))
    s = phase_summary([y], True)
    assert s["all_future"]["feet"] == 2*forecast
    assert s["valid"]["frames"] == max(0, forecast-1)
    if forecast < 2:
        assert s["canonical"]["future"]["accuracy"] is None


def test_health_includes_both_window_endpoints_and_matches_training():
    d = telemetry(120)
    d["pelvis_tilt_deg"][9] = 26
    d["stop"][119] = 1
    d["torso_tilt_deg"][60] = 25
    d["left_support_fz"][69] = 22
    y = phase_labels(d, np.zeros((12, 2, 6)))
    x = examples(d, np.zeros((12, 997)), np.zeros((12, 29)))
    assert y["valid"].tolist() == [False, False, True, True, True, True, True, False]
    np.testing.assert_array_equal(y["valid"][1:], x["valid"])
    np.testing.assert_array_equal(y["future"][1:], x["future_load"] >= 20)
    np.testing.assert_allclose(y["xf"][1:], x["future"][:, :, 0])
    d["t"][22] = d["t"][21]
    with pytest.raises(ValueError, match="clock"):
        phase_labels(d, np.zeros((12, 2, 6)))


def decision():
    diag = dict(base=np.zeros((3, 29)), phase=np.zeros((3, 2, 6)), delta_rad=np.zeros((3, 29)),
                lift_rad=np.zeros((3, 2)), reach_rad=np.zeros((3, 2)), target_x=np.zeros((3, 2)))
    diag["lift_rad"][0, 0] = .14
    diag["reach_rad"][1, 1] = -.07
    diag["target_x"][1, 1] = -.1
    diag["delta_rad"][0, [0, 3, 4]] = [-.07, .14, -.07]
    diag["delta_rad"][1, [6, 10]] = [.07, -.07]
    diag["action"] = 2*diag["delta_rad"]
    return diag, diag["action"].copy(), diag["delta_rad"].copy(), np.zeros(29), np.full(29, .5)


def test_counts_feet_and_nongap_separately_from_target():
    args = decision()
    out = actions(*args)
    assert out["active_frames"] == 2 and out["reach_frames"] == out["target_feet"] == 1
    assert out["max_delta_rad"] == .14 and out["max_actor_error"] == 0
    y = phase_labels(telemetry(30), args[0]["phase"])
    s = summarize([(dict(out, scene=name), y) for name in ("gap", "stairs", "flat")])
    assert s["nongap_active_frames"] == 4 and s["nongap_reach_frames"] == 2
    assert s["active_frames"] == 6
    with pytest.raises(ValueError, match="reach"):
        actions(*args, lift_only=True)
    args[0]["target_x"][2, 0] = .33
    with pytest.raises(ValueError, match="target"):
        actions(*args)


def test_refuse_bad_raw_scaled_and_excessive_corrections():
    d, raw, q, default, scale = decision()
    for changed in (raw, q):
        changed[0, 4] += .002
        with pytest.raises(ValueError, match="mismatch"):
            actions(d, raw, q, default, scale)
        changed[0, 4] -= .002
    for key in ("lift_rad", "reach_rad", "delta_rad", "action"):
        d[key] *= 1.001
    with pytest.raises(ValueError, match="bound"):
        actions(d, d["action"], d["delta_rad"], default, scale)


def test_median_gate_rejects_holes_without_visible_far_bank_or_valid_command():
    obs = np.zeros((9, 997), dtype=np.float32)
    obs[:, 930:934] = [.7, 0., 0., .73]
    scan = obs[:, 934:].reshape(-1, 7, 9)
    scan[1, 1:3, 2] = -.5
    scan[2, 1:4, 2] = -.5
    scan[3, :, 0:3] = -.5
    scan[4, :, 1:5] = -.5
    scan[5, :, [1, 3]] = -.5
    scan[6, :, 8] = -.5
    scan[7:, :, 1:3] = -.5
    scan[7, :, 3] = -.2
    obs[8, 931] = .25
    np.testing.assert_array_equal(np.flatnonzero(scan_gate(obs)), [2, 3])


def test_episode_uses_recorded_actions_and_refuses_modified_evidence(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from cpp_deploy.run_sil import TRACE

    # The last history term is the preceding recorded raw action. Deleting or
    # shifting that term would no longer reproduce the seven held action levels.
    class Policy:
        def __call__(self, x):
            return x[:, 901:930]+x[:, 930:931]

        def diagnose(self, x):
            return dict(action=self(x), base=self(x), phase=torch.zeros((7, 2, 6)),
                        delta_rad=torch.zeros((7, 29)), target_x=torch.zeros((7, 2)),
                        lift_rad=torch.zeros((7, 2)), reach_rad=torch.zeros((7, 2)))

    class Session:
        name = "obs"

        def get_inputs(self):
            return [self]

        def run(self, outputs, feeds):
            return [Policy()(feeds[self.name])]

    folder = tmp_path/"eval"
    folder.mkdir()
    d = telemetry(65)
    path, servo = folder/"run.csv", folder/"servo.json"
    np.savetxt(path, d, delimiter=",", header=",".join(d.dtype.names), comments="")
    servo.write_text("{}")
    frames = np.zeros(len(d), dtype=TRACE)
    frames["cmd"][:, 0] = 1
    frames["raw_action"] = frames["q_des"] = np.arange(len(d))[:, None]//10+1
    trace = (frames, np.zeros(29), np.ones(29), "a"*64)
    row = dict(actor="step_s1", case="flat", scene="flat", profile="clean", fall=False,
               ticks=len(d), passed=True, csv=path.name, servo_file=servo.name,
               csv_sha256=sha(path), servo_sha256=sha(servo))
    args = (tmp_path, row, trace, Policy(), Session(), Session())
    report, _ = audit_episode(*args)
    assert report["predictions_sha256"] is None and not (tmp_path/"predictions").exists()
    assert report["frames"] == 7 and report["canonical_frames"] == report["valid_frames"] == 1
    assert report["censored_frames"] == 5
    for source in (path, servo):
        old = source.read_bytes()
        source.write_bytes(old+b"\n")
        with pytest.raises(ValueError, match="SHA-256"):
            audit_episode(*args)
        source.write_bytes(old)
    frames["raw_action"][12, 0] += .5
    with pytest.raises(ValueError, match="held"):
        audit_episode(*args)


def test_gap_predictions_include_first_and_censored_frames_and_reuse_exact_artifacts(tmp_path):
    row = dict(actor="step_s2", case="gap_clean", scene="gap", ticks=21)
    diag = {k: x.astype("f4") for k, x in decision()[0].items()}
    scan = np.arange(3*63, dtype="f4").reshape(3, 63)
    digest = save_predictions(tmp_path, row, scan, diag)
    path = tmp_path/"predictions"/"step_s2"/"gap_clean.npz"
    assert sha(path) == digest == save_predictions(tmp_path, row, scan, diag)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == {"scan", "phase", "target_x", "lift_rad", "reach_rad"}
        np.testing.assert_array_equal(saved["scan"], scan)
        np.testing.assert_array_equal(saved["phase"], diag["phase"])
    with pytest.raises(ValueError, match="differ"):
        save_predictions(tmp_path, row, scan+1, diag)
    assert sha(path) == digest
    with pytest.raises(ValueError, match="Invalid"):
        save_predictions(tmp_path, row, scan[:2], diag)
