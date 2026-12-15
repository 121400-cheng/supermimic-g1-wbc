"""Post-hoc offline check of first-load survival weighting on frozen Horizon pulse responses."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools import horizon_pulse as pulse
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json


def forecast(predicted, distribution):
    """Initial prediction only. No measured contact, future command or outcome is available here."""
    p = np.asarray(distribution, dtype=float)
    z = np.array(predicted, dtype=float, copy=True)
    require(p.shape == (9,) and np.isfinite(p).all() and np.all(p >= 0.) and abs(p.sum()-1.) < 1.e-6
            and z.shape == (8, 2) and np.isfinite(z).all(), "Invalid load distribution or response")
    survival = np.clip(1.-p[:-1].cumsum(), 0., 1.)
    z[:, 1] *= survival
    return z, survival


def compare(a, b, mask):
    """Wins are lower absolute error using a, relative to b. Also count paired window means."""
    counts = mask.sum(axis=1)
    keep = counts > 0

    def tally(delta):
        return dict(wins=int((delta < 0).sum()), ties=int((delta == 0).sum()), losses=int((delta > 0).sum()))

    delta = a-b
    return dict(points=tally(delta[mask]),
                windows=tally((delta*mask).sum(axis=1)[keep]/counts[keep]))


def summarize(rows):
    require(rows, "Empty trial set")
    obs, old, new = [np.array([r[k] for r in rows]) for k in ("observed_z_mm", "kernel_z_mm", "weighted_z_mm")]
    err = dict(zero=abs(obs), kernel=abs(obs-old), survival=abs(obs-new))
    # Only here, after predictions, label outcomes using the first contact of either branch.
    first = np.array([r["first_contact_ms"] or np.inf for r in rows])
    after = first[:, None] <= pulse.TIMES

    def scores(mask):
        return dict(points=int(mask.sum()), windows=int(mask.any(axis=1).sum()),
                    mae_mm={k: float(v[mask].mean()) if mask.any() else None for k, v in err.items()},
                    **{a+"_vs_"+b: compare(err[a], err[b], mask)
                       for a, b in (("survival", "kernel"), ("survival", "zero"), ("kernel", "zero"))})

    def strata(mask):
        return dict(all=scores(np.broadcast_to(mask, after.shape)), before_contact=scores(mask & ~after),
                    at_or_after_contact=scores(mask & after))

    return dict(first_80ms=strata(pulse.TIMES <= 80), full_160ms=strata(pulse.TIMES <= 160),
                by_ms={str(t): strata(pulse.TIMES == t) for t in pulse.TIMES})


def run(root, build, review, lead):
    import torch
    from tools.check_stride import capture
    from touchdown_policy import TouchdownModel

    torch.set_num_threads(1)
    folder = root/"eval"
    src = review/"pulse.json"
    digest = sha(src)
    data = json.loads(src.read_bytes())
    check(folder/"summary.json", data["summary_sha256"])
    check(folder/"matrix.json", data["matrix_sha256"])
    check(review/"impulse.json", data["impulse_sha256"])
    check(Path(pulse.__file__), data["source_sha256"])
    require(data["times_ms"] == pulse.TIMES.tolist() and data["axes"] == list(pulse.AXES)
            and data["branch_repeats"] == 2, "Changed pulse method")
    summary = json.loads((folder/"summary.json").read_bytes())
    protocol = json.loads((folder/"matrix.json").read_bytes())["protocol"]
    for name in pulse.ev.NATIVE:
        check(build/name, protocol["hashes"][name])
    panel = pulse.panel(summary["episodes"])
    records = {(r["actor"], r["case"]): r for r in data["episodes"]}
    require(len(records) == len(data["episodes"]) == len(panel) and all(r["eligible"] for r in records.values()),
            "Missing matched pulse")
    models, hashes, rows = {}, {}, []
    for row in panel:
        actor = row["actor"]
        event = records[actor, row["case"]]
        info = summary["models"][actor]
        if actor not in models:
            seed = actor.split("_")[1]
            manifest = json.loads((folder/info["relative_path"]).with_name("manifest.json").read_bytes())
            require(manifest["sha256"] == info["sha256"] and manifest["seed"] == seed, "Wrong actor")
            path = lead/"train"/seed/"touchdown.pt"
            check(path, manifest["touchdown_sha256"])
            predictor = TouchdownModel()
            predictor.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"], strict=True)
            models[actor] = predictor.eval().requires_grad_(False)
            hashes[actor] = sha(path)
        frames, default, _, trace = capture(root, build, info, row)
        tick, side = event["tick"], pulse.FEET.index(event["foot"])
        require(trace == event["trace_sha256"] and 0 < tick <= len(frames)-pulse.WINDOW and tick % 10 == 0,
                "Different original trajectory or trigger")
        packet = pulse.packet(frames[:tick+1], default)[-1:]
        require(packet.shape == (1, 999) and np.isfinite(packet).all(), "Invalid original decision")
        with torch.inference_mode():
            p = models[actor](torch.from_numpy(packet[:, :997]))[0, side, :9].numpy()
        old = np.asarray(event["predicted_mm"])
        weighted, survival = forecast(old, p)
        require(np.array_equal(weighted[:, 0], old[:, 0]), "Ankle X must remain unchanged")
        rows.append(dict(actor=actor, case=row["case"], tick=tick, foot=event["foot"],
                         trace_sha256=trace, packet_sha256=sha256(packet.tobytes()).hexdigest(),
                         probabilities=p.tolist(), survival=survival.tolist(), kernel_z_mm=old[:, 1].tolist(),
                         weighted_z_mm=weighted[:, 1].tolist(), first_contact_ms=event["first_contact_ms"],
                         observed_z_mm=np.asarray(event["observed_mm"])[:, 1].tolist()))
        if len(rows) % 10 == 0:
            print("Verified", len(rows), flush=True)
    check(src, digest)
    check(folder/"summary.json", data["summary_sha256"])
    result = dict(schema=1, pulse_sha256=digest, summary_sha256=data["summary_sha256"],
                  source_sha256=sha(Path(__file__)), predictor_sha256=sha(Path("touchdown_policy.py")),
                  checkpoints=hashes, times_ms=data["times_ms"],
                  scope="Exploratory analysis proposed AFTER inspecting these same 40 SIL pulse outcomes. "
                        "No fitting or tuning. Only offline response prediction; no new closed-loop policy, "
                        "independent holdout or hardware evidence.",
                  formula="Multiply kernel sole Z by 1 minus cumulative first-load probability through each "
                          "bin, from the frozen same-seed predictor on the first 997 channels of the initial "
                          "999 packet. Ankle X unchanged. Zero predicts no displacement.",
                  scoring="Absolute errors in mm. Wins mean strictly lower error for the first method. Points "
                          "are repeated observations; windows compare each event's mean on the selected samples. "
                          "Measured contact (load >=20 N or wall/pit on this foot in either branch) is only a "
                          "post-hoc stratum, not an input. First-load probability does not model wall/pit hits.",
                  overall=summarize(rows), by_arm={a: summarize([r for r in rows if r["actor"].startswith(a+"_")])
                                                   for a in pulse.ARMS}, episodes=rows)
    write_json(review/"survival.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_horizon"))
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    parser.add_argument("--review", type=Path, default=Path("review/g1-horizon"))
    parser.add_argument("--lead", type=Path, default=Path("runs/g1_lead"))
    args = parser.parse_args()
    print(run(args.root, args.build_dir, args.review, args.lead)["overall"]["full_160ms"]["all"])
