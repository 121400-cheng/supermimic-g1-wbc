"""No engine or controller invocation. Retain failures and observation limits."""

import pytest

from tools.harbor_next import safety
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import csv_bytes, save_table


@pytest.fixture(scope="module")
def audit():
    return safety.build()


def test_frozen_outputs_and_recovered_failures(audit):
    trials, pairs, summary = audit
    assert len(trials) == 122 and len(pairs) == 8
    assert (safety.OUT / "trials.csv").read_bytes() == csv_bytes(trials)
    assert (safety.OUT / "loss-pairs.csv").read_bytes() == csv_bytes(pairs)
    assert raw(safety.OUT / "summary.json") == summary
    assert not summary["promote"] and not summary["hardware_observations"]
    assert set(summary["untested_dual_conditions"]) == {"offset", "loss", "deep"}
    assert all(
        r["preloaded"] and r["kept_failure_after_event_ms"] is None for r in pairs
    )
    assert summary["loss_after_recovery"] == 5
    assert summary["failure_after_removal_median_ms"] == 646
    assert summary["groups"]["loss"]["failure_after_stop_median_ms"] == 1246
    assert summary["groups"]["missing"]["powered_then_failure"] == 16
    assert [r["failed"] for r in summary["first_failure"]["removed"]][:4] == [
        0,
        1,
        7,
        8,
    ]
    assert [r["failed"] for r in summary["first_failure"]["missing_since_stop"]][
        :3
    ] == [0, 12, 16]
    assert summary["first_failure"]["kept"][-1]["unknown"] == 8
    assert summary["groups"]["dual"]["joint"] == 16


def test_faults_are_not_independent_recoveries(audit):
    trials, _, summary = audit
    fault = [r for r in trials if r["panel"] == "fault"]
    assert len(fault) == 18 and summary["unique_injected_poses"] == 3
    assert all(r["override_matched"] and r["recovery"] == "truncated" for r in fault)
    assert sum(r["preloaded"] for r in fault) == 12
    assert not any(r["joint_pass"] for r in fault)
    assert sum("torso" in r["failed_checks"] for r in fault) == 12
    assert all(r["failure_ms"] is None for r in fault)


def test_labelling_tilt_versus_loss(audit):
    stairs = audit[2]["stair_block_endpoints"]
    assert stairs["loss"] == dict(
        first_torso_end_over_20_ms=25680,
        first_pelvis_end_over_18_ms=26100,
        first_nonfoot_block_over_1n_ms=26160,
        failure_ms=26246,
    )
    assert stairs["cradle"]["first_torso_end_over_20_ms"] == 25800
    assert stairs["cradle"]["failure_ms"] is None


def test_observation_window_is_closed_and_censored():
    outcomes = safety.horizons([None, 500], 500)
    assert outcomes[0] == dict(horizon_ms=500, failed=1, event_free=1, unknown=0)
    assert outcomes[1] == dict(horizon_ms=600, failed=1, event_free=0, unknown=1)
    with pytest.raises(ValueError, match="Impossible event clock"):
        safety.horizons([502], 500)


@pytest.mark.parametrize(
    ("key", "value"), [("active_ms", 24602), ("reason", "deadline")]
)
def test_reject_delayed_or_wrong_reason(key, value):
    row = raw(safety.harbor_stop.OUT)["negative"]["dual_bus_stop_24600"]
    row[key] = value
    with pytest.raises(ValueError, match="Wrong stop evidence"):
        safety.score(row, "bus_stop", 24600)


def test_reject_unmatched_pairs_and_missing_followup():
    d = raw(safety.harbor_stop.OUT)
    stairs = next(r for r in d["episodes"] if r["case"].startswith("h6_"))
    lost = stairs["stress"]["loss"]
    lost["prefix_sha256"]["25600"] = "0" * 64
    with pytest.raises(ValueError, match="Unmatched support-loss pair"):
        safety.loss_pair(stairs)
    lost["trace"].pop()
    with pytest.raises(ValueError, match="Incomplete follow-up blocks"):
        safety.first_signs(stairs, d["protocol"]["history_columns"])


def test_reject_changed_load_and_missing_threshold():
    trial = raw(safety.harbor_stop.OUT)["episodes"][0]["pulse"]["dual"]
    trial["rest"]["pre_min_n"] = 79.99
    with pytest.raises(ValueError, match="Independent score mismatch"):
        safety.score(trial)
    trial["rest"]["pre_min_n"] = 80
    assert safety.score(trial)["preloaded"]
    trial["rest"]["torso_deg"] = 20.01
    with pytest.raises(ValueError, match="Independent score mismatch"):
        safety.score(trial)


def test_do_not_replace_prior_evidence(tmp_path):
    file = tmp_path / "sentinel"
    file.write_bytes(b"prior")
    with pytest.raises(ValueError, match="Immutable"):
        save_once(file, {})
    with pytest.raises(ValueError, match="Existing table"):
        save_table(file, [dict(n=1)])
    assert file.read_bytes() == b"prior"
