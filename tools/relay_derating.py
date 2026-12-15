"""Offline torque-limit sensitivity. Rescore frozen first commands on historical Step inputs."""
from __future__ import annotations

from collections import Counter
from copy import copy, deepcopy

import numpy as np
import torch

from fusion_policy import UNAVAILABLE
from horizon_policy import MAX_SLEW
from relay_policy import FACTORS, bias_for, choose
from tools.fusion_latency import recordings
from tools.servo_stress import require
from tools.step_data import check, sha

PERCENT = (100, 85, 70, 55)
EPS = 1.e-6


@torch.inference_mode()
def rescore(guard, packet, base, d, protect):
    lifts, reaches, cost = d["lifts"], d["reaches"], d["cost"]
    bias = bias_for(lifts, reaches)
    previous = d["step"].unsqueeze(2)
    slew = ((previous+bias).abs() <= previous.abs().clamp_min(MAX_SLEW)).all(-1)
    require(torch.equal(slew, d["slew_ok"]) and not bias[:, :, 0].any(), "Unexpected slew or zero option")
    active = (bias.abs().amax(dim=(-2, -1)) > EPS) & d["valid"]
    unguarded = choose(cost, slew, lifts, protect)
    require(torch.equal(unguarded, d["no_guard"]), "Unguarded winner mismatch")

    def selected(values, ids):
        return values.gather(2, ids).squeeze(2)[active]

    initial = selected(lifts, unguarded)
    initial_reach = selected(reaches, unguarded)
    requested = lifts.amax(2)[active]
    permitted = slew & active.unsqueeze(-1)
    result = {}
    test = deepcopy(guard)
    previous_ok = slew
    for rate in PERCENT:
        test.limit_nm.copy_(guard.limit_nm*(rate/100.))
        torque = test(packet, base, bias)
        ok = slew & torque
        require(ok[:, :, 0].all() and not (ok & ~previous_ok).any(), "Lost zero or non-monotone feasible set")
        previous_ok = ok
        winner = choose(cost, ok, lifts, protect)
        require(ok.gather(2, winner).all(), "Selected infeasible candidate")
        if rate == 100:
            require(torch.equal(torque, d["torque_ok"]) and torch.equal(ok, d["feasible"])
                    and torch.equal(winner, d["winner"]), "Nominal guard mismatch")
        lift, reach = selected(lifts, winner), selected(reaches, winner)
        changed = ((lift-initial).abs() > EPS) | ((reach-initial_reach).abs() > EPS)
        rejected = permitted & ~torque
        result[str(rate)] = Counter(
            active_feet=int(active.sum()), slew_feasible=int(permitted.sum()), rejected=int(rejected.sum()),
            feet_with_rejections=int(rejected.any(2).sum()), zero_preserved=int(ok[:, :, 0][active].sum()),
            winner_changed=int((winner != unguarded).squeeze(2)[active].sum()), first_changed=int(changed.sum()),
            positive_lift=int((initial > EPS).sum()), reduced_lift=int((lift < initial-EPS).sum()),
            full_lift_retained=int(((initial > EPS) & (lift >= initial-EPS)).sum()),
            requested_rad=float(requested.double().sum()), unguarded_rad=float(initial.double().sum()),
            retained_rad=float(torch.minimum(initial, lift).double().sum()), issued_rad=float(lift.double().sum()))
    return result


def summary(counts):
    return dict(counts, lift_retained_fraction=(counts["retained_rad"]/counts["unguarded_rad"]
                                                if counts["unguarded_rad"] else None),
                rejected_fraction=counts["rejected"]/counts["slew_feasible"] if counts["slew_feasible"] else None)


def pooled_counts(seeds, arm, rate):
    # Counter addition would remove zero-valued evidence (e.g. zero rejections).
    rows = [s["by_arm"][arm][str(rate)] for s in seeds.values()]
    return summary({k: sum(r[k] for r in rows) for k in rows[0]})


@torch.inference_mode()
def run():
    from pathlib import Path
    from tools.export_lead import DATA, INDEX, source
    from tools.export_relay import REVIEW, head
    from tools.export_fusion import predict
    from tools.export_step import session
    from tools.train_step import write_json

    torch.set_num_threads(1)
    check(DATA/"index.json", INDEX)
    seeds, arms = {}, ("relay", "guard")
    for seed in ("s1", "s2"):
        model, info = head("relay", seed)
        path = source(seed)["base"]
        check(path, info["base_sha256"])
        frames = recordings(DATA/"index.json", seed)
        packets = np.stack([x for case, _, x in frames if case.startswith("gap") and x[997] != UNAVAILABLE])
        base = torch.from_numpy(predict(session(path), np.ascontiguousarray(packets[:, :997])))
        packet = torch.from_numpy(packets)
        groups = {}
        for arm in arms:
            policy = copy(model)
            policy.transition, policy.protect, policy.constrain = FACTORS[arm]
            d = policy.diagnose(packet, base)
            groups[arm] = rescore(policy.guard, packet, base, d, policy.protect)
        seeds[seed] = dict(packets=len(packet), base_sha256=info["base_sha256"], by_arm=groups)
        print(seed, len(packet), flush=True)
    pooled = {a: {str(rate): pooled_counts(seeds, a, rate) for rate in PERCENT} for a in arms}
    report = dict(schema=1, source_sha256=sha(Path(__file__)), torque_sha256=sha(REVIEW/"torque.json"),
                  index_sha256=INDEX, nominal_exact=True, by_seed=seeds, by_arm=pooled,
                  source="Step default_s1/s2 combined regression gaps only. All available-edge packets. "
                         "Active means a valid foot with a nonzero first-bias candidate above 1e-6 rad.",
                  method="Keep input, cost, nominal commands, uncertainty reserve and slew constraints fixed. "
                         "Rescale nominal torque limits only. Count all 49 sequence candidates including "
                         "repeated first commands. Compare with slew-only selection, distinguishing index "
                         "changes from first-command changes. Retention sums min(old,new) lift divided by "
                         "unguarded lift. A zero correction need not put the underlying Base within limits.",
                  scope="Same-state simulated stress only. No measured hardware derating or closed-loop outcomes.")
    write_json(REVIEW/"derating.json", report)
    print(pooled)


if __name__ == "__main__":
    run()
