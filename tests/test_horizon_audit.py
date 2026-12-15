"""A rounded discrete optimum must not silently override the pre-registered numerical screen."""
import numpy as np
import torch

from horizon_policy import FootMPC
from tools.check_horizon import alternatives, interval_counts


def test_candidate_matching_keeps_ties_and_excludes_infeasible():
    controller = FootMPC({k: torch.zeros(8, 2) for k in ("reach", "lift")})
    d = dict(choice=np.array([[0, 0]]), nominal_lift=np.array([[.1, 0]]),
             nominal_reach=np.array([[0., 0.]]), feasible=np.ones((1, 2, 49), bool),
             cost=np.ones((1, 2, 49)), score=np.zeros((1, 2)))
    d["cost"][..., 0] = 0.
    d["feasible"][0, 0, 7] = False
    d["cost"][0, 0, 7:9] = [0., 1.e-7]
    pitch = np.zeros((1, 2, 3))
    pitch[0, 0] = [-.0175, .035, -.0175]
    rec, = alternatives(d, pitch, controller, np.array([[True, False]]))
    assert rec["matching_first_steps"] == list(range(8, 14))
    assert rec["min_cost_gap"] == 1.e-7
    pitch[0, 0] *= 1.2
    rec, = alternatives(d, pitch, controller, np.array([[True, False]]))
    assert not rec["matching_first_steps"] and rec["min_cost_gap"] is None


def test_coverage_uses_maximum_of_both_errors_and_current_decision():
    columns = ("t", "stop", "survived", "fail_drop", "z_stance", "pelvis_tilt_deg", "torso_tilt_deg",
               "left_support_fz", "right_support_fz", "left_ankle_x", "right_ankle_x", "x")
    telemetry = np.zeros(90, [(k, float) for k in columns])
    telemetry["t"] = np.arange(1, 91)*.002
    telemetry["survived"] = 1
    telemetry["left_support_fz"][-1] = 20
    telemetry["left_ankle_x"][-1] = .5
    d = dict(contact=np.zeros((9, 2, 10)), radius=np.full((9, 2), .045))
    d["contact"][1, 0, 9] = .49
    peer = d["contact"].copy()
    peer[1, 0, 9] = .55
    assert interval_counts(telemetry, d, peer) == dict(events=1, covered=0, high_events=1,
                                                       high_covered=0, free_windows=2)
    peer[1, 0, 9] = .54
    assert interval_counts(telemetry, d, peer)["high_covered"] == 1
