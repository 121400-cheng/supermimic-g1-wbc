"""SIL only. Terminal transfer to an external passive pelvic support."""

from pathlib import Path
import json
import subprocess
import numpy as np
from tools import confluence_hold as c
from tools.confluence_hold import b, h, anchor, need, patch, sha, base, tide

HERE = Path("tools/harbor_stop")
OUT = Path("review/g1-harbor/stop.json")
PRIOR = "b6808d3d82e599de3fa39b084805daaa74aa3f1e5ed48afafb2f30e37d03cc57"


def overlay(folder):
    tmp = folder / "fixture"
    s = patch(c.stand(), "confluence_hold/terminal.hpp", "harbor_stop/settle.hpp")
    s = patch(s, "confluence::Terminal", "harbor::Settle")
    (tmp / "confluence.hpp").write_text(s)
    main = tmp / "fixture_main.cpp"
    s = patch(
        main.read_text(),
        "normal,other,fx,fy",
        "normal,other,p0,p1,p2,p3,depth,drag,pad_power,elastic,radius,guide,guide_power,guide_energy,fx,fy",
    )
    s = patch(
        s,
        'plant.sling(k-zero,std::getenv("ACCORD_ARM"));',
        'plant.cushion(k-zero,std::getenv("ACCORD_ARM"));',
    )
    main.write_text(
        patch(
            s,
            "plant.contact_stats(energy);",
            "plant.contact_stats(energy);plant.cushion_stats(energy);",
        )
    )
    cm = tmp / "CMakeLists.txt"
    cm.write_text(
        patch(
            cm.read_text(),
            "  void impulse(double fx,double fy) {",
            r"  #include \"harbor_stop/pad.inc\""
            + "\n  void impulse(double fx,double fy) {",
        )
    )
    rebuild(folder)


def rebuild(folder):
    subprocess.run(
        [
            "cmake",
            "--build",
            folder / "native",
            "--target",
            "g1_cadence_sim",
            "-j",
            "2",
        ],
        check=True,
        timeout=180,
    )


MODES = ("cradle", "passive", "seat", "missing", "dual")
STRESS = ("offset", "deep", "loss")
INJECT = {"cradle": (23050, 24600), "dual": (24600,)}
FIELDS = (
    "end_ms",
    "z_pelvis_m",
    "pelvis_deg",
    "torso_deg",
    "pad_mean_n",
    "pad_peak_n",
    "guide_peak_n",
    "nonfoot_peak_n",
    "peak_nm",
    "knee_delta_rad",
    "feet_mean_n",
)
PREFIX_MS = 25600


def jobs(panel):
    for arm in MODES:
        for _, n, r, _ in panel:
            for z in h.LOADS.values():
                yield r, arm, n, 60, z
    for arm in STRESS:
        for _, n, r, _ in panel:
            yield r, arm, n, 60, 75
    for _, n, r, _ in panel:
        if r["case"].startswith("h6_"):
            for arm, times in INJECT.items():
                for ms in times:
                    for f in b.FAULTS:
                        yield r, arm, n, 60, 75, f, ms


def read_trial(folder, r, arm, n, force, z, fault="normal", inject=16500):
    import hashlib

    # Bridge still reconstructs ownership, motor limits, faults, bypass and
    # all 13,500 response samples before computing any seated-rest outcome.
    t = b.measure(folder, r, arm, n, force, z, fault, inject)
    work = h.path(folder, r, arm, n, force, z, fault, inject)
    trip = (n + 30) // 2
    stop = t["active_ms"] // 2
    pose = (work / "branch.pose").read_bytes()
    for ms in (24600, PREFIX_MS):
        t["prefix_sha256"][str(ms)] = hashlib.sha256(
            pose[: (trip + ms // 2 + 1) * base.RECORD]
        ).hexdigest()
    a = tide.read_table(
        work / "audit.csv",
        (
            "travel",
            "qualified_owner",
            "adjust_tick",
            "vx",
            "vy",
            "confidence",
            "weight",
        ),
    )[15:]
    q = a["adjust_tick"]
    step = np.diff(q, prepend=0.0)
    moving = step == 1
    u = q / 600
    need(
        np.all((step == 0) | moving)
        and not q[:11250].any()
        and not moving[stop:].any()
        and (not q.any() if arm == "passive" else True)
        and np.all(q <= 600)
        and np.all(a["qualified_owner"][moving] == 80)
        and np.all((a["weight"][moving] >= 0.25) & (a["weight"][moving] <= 0.75))
        and np.all(a["confidence"][moving] >= 0.98)
        and np.all(np.hypot(a["vx"][moving], a["vy"][moving]) <= 0.055001)
        and np.allclose(
            -a["travel"], 0.28 * u**3 * (10 + u * (-15 + 6 * u)), rtol=0, atol=2e-6
        ),
        "Unqualified descent",
    )
    t["progress"] = int(q[-1])
    t["knee_delta_rad"] = float(-a["travel"][-1])
    p = tide.read_table(
        work / "branch.csv",
        (
            "h_rel",
            "z_pelvis",
            "pelvis_tilt_deg",
            "torso_tilt_deg",
            "left_support_fz",
            "right_support_fz",
        ),
    )[trip:]
    e = tide.read_table(work / "meter.csv")[trip:]
    points = np.stack([e["p" + str(i)] for i in range(4)], axis=1)
    force = points.sum(axis=1)
    guide = e["guide"]
    residual = np.cumsum(e["pad_power"] * 0.002) + e["elastic"]
    guide_residual = np.cumsum(e["guide_power"] * 0.002) + e["guide_energy"]
    need(
        not np.any(force[:11250])
        and not np.any(guide[:11250])
        and not e["lift"].any()
        and 0 <= points.min() <= points.max() <= 180
        and np.all(force[e["depth"] == 0] == 0)
        and e["depth"].min() >= 0
        and np.all((e["drag"] >= 0) & (e["drag"] <= 0.55 * force + 1e-6))
        and np.all(guide[e["radius"] <= (0.016 if arm == "dual" else 0.038)] == 0)
        and 0 <= guide.min() <= guide.max() <= (280 if arm == "dual" else 140)
        and residual.max() <= 1e-5
        and guide_residual.max() <= 1e-5
        and (arm != "missing" or not force.any())
        and (arm not in ("seat", "missing") or not guide.any())
        and (arm != "loss" or not (force[12800:] + guide[12800:]).any()),
        "Nonpassive or unavailable support",
    )
    z0 = p["z_pelvis"][11249]
    before = force[stop - 50 : stop]
    com = np.stack([e[k] for k in ("com_x", "com_y", "com_z")], axis=1)
    v = (com[10:] - com[:-10]) / 0.020

    def impulse(x):
        return 0.002 * np.convolve(x, np.ones(10), mode="valid").max()

    def num(x):
        return round(float(x), 6)

    t["rest"] = dict(
        first_pad_ms=anchor.first_ms(force > 1),
        first_guide_ms=anchor.first_ms(guide > 1),
        pre_mean_n=num(before.mean()),
        pre_min_n=num(before.min()),
        pad_peak_n=num(force.max()),
        pad_20ms_ns=num(impulse(force[11250:])),
        pad_final_n=num(force[-100:].mean()),
        single_peak_n=num(points.max()),
        guide_peak_n=num(guide.max()),
        pressure_limit_ms=2 * int(((points.max(axis=1) >= 180) | (guide >= 140)).sum()),
        depth_mm=num(1000 * e["depth"].max()),
        pad_work_j=num(0.002 * e["pad_power"].sum()),
        guide_work_j=num(0.002 * e["guide_power"].sum()),
        pad_net_max_j=num(residual.max()),
        guide_net_max_j=num(guide_residual.max()),
        active_drop_mm=num(1000 * (z0 - p["z_pelvis"][stop - 1])),
        passive_drop_mm=num(
            1000 * (p["z_pelvis"][stop - 1] - p["z_pelvis"][stop:].min())
        ),
        min_height_m=num(p["h_rel"][11250:].min()),
        pelvis_deg=num(p["pelvis_tilt_deg"][11250:].max()),
        torso_deg=num(p["torso_tilt_deg"][11250:].max()),
        speed_end_mps=num(np.linalg.norm(v[-100:], axis=1).max()),
        descent_mps=num(-v[stop:, 2].min()),
        other_peak_n=num(e["other"][11250:].max()),
        other_20ms_ns=num(impulse(e["other"][11250:])),
    )
    t.update(classify(t))
    if r["case"].startswith("h6_") and z and fault == "normal":
        t["trace"] = history(a, p, e, force)
    return t


def classify(t):
    x = t["rest"]
    pre = x["pre_mean_n"] >= 130 and x["pre_min_n"] >= 80
    # Deliberately keep the previous standing-transfer test as a separate
    # outcome. Pelvic support transfers load away from one or both feet.
    motionless = bool(
        t["active_ms"] == 25000
        and t["independent_ms"] >= 2000
        and t["first_failure_ms"] is None
        and not t["meter"]["over_ticks"]
        and not t["post_meter"]["over_ticks"]
        and x["min_height_m"] >= 0.5
        and x["pelvis_deg"] <= 18
        and x["torso_deg"] <= 20
        and x["other_peak_n"] <= 1
        and not x["pressure_limit_ms"]
        and x["single_peak_n"] < 180
        and x["guide_peak_n"] < 140
        and x["speed_end_mps"] <= 0.05
        and x["pad_final_n"] >= 180
    )
    return dict(preloaded=pre, bounded=motionless, controlled=bool(pre and motionless))


def history(a, p, e, force):
    def peak(x):
        return x[-2250:].reshape(-1, 10).max(axis=1)

    def mean(x):
        return x[-2250:].reshape(-1, 10).mean(axis=1)

    def end(x):
        return x[-2250:][9::10]

    return np.round(
        np.stack(
            [
                np.arange(22520, 27001, 20),
                end(p["z_pelvis"]),
                end(p["pelvis_tilt_deg"]),
                end(p["torso_tilt_deg"]),
                mean(force),
                peak(force),
                peak(e["guide"]),
                peak(e["other"]),
                peak(e["peak_nm"]),
                -end(a["travel"]),
                mean(p["left_support_fz"] + p["right_support_fz"]),
            ],
            axis=1,
        ),
        6,
    ).tolist()


def summarize(trials):
    s = dict(
        n=len(trials),
        powered=sum(t["success"] for t in trials),
        complete=sum(t["success"] and t["controlled"] for t in trials),
        full=sum(t["progress"] == 600 for t in trials),
        recovered=sum(t["recovered"] is True for t in trials),
        perturbed=sum(t["response"] is not None for t in trials),
        failures=sum(t["first_failure_ms"] is not None for t in trials),
        post_over_ticks=sum(t["post_meter"]["over_ticks"] for t in trials),
        live_over_ticks=sum(t["meter"]["over_ticks"] for t in trials),
        loss_after_stop_ms=anchor.distribution(t["loss_after_stop_ms"] for t in trials),
    )
    for key in ("preloaded", "bounded", "controlled"):
        s[key] = sum(t[key] for t in trials)
    s["rest"] = {
        key: anchor.distribution(t["rest"][key] for t in trials)
        for key in trials[0]["rest"]
    }
    return s


def paired(trials, a, b):
    out = {}
    for key in (
        "active_drop_mm",
        "passive_drop_mm",
        "pre_mean_n",
        "pad_peak_n",
        "pad_20ms_ns",
        "descent_mps",
        "torso_deg",
        "speed_end_mps",
        "other_20ms_ns",
    ):
        delta = [round(r[a]["rest"][key] - r[b]["rest"][key], 6) for r in trials]
        out[key] = dict(
            lower=sum(x < 0 for x in delta),
            higher=sum(x > 0 for x in delta),
            delta=anchor.distribution(delta),
        )
    return out


def aggregate(rows):
    def groups(panel):
        d = {group: [r[group] for r in panel] for group in h.LOADS}
        d["combined"] = d["quiet"] + d["pulse"]
        return {
            k: dict(
                arms={arm: summarize([r[arm] for r in group]) for arm in MODES},
                pairs={
                    a + "_vs_" + b: paired(group, a, b)
                    for a, b in (
                        ("cradle", "passive"),
                        ("cradle", "seat"),
                        ("dual", "cradle"),
                        ("dual", "missing"),
                    )
                },
            )
            for k, group in d.items()
        }

    return dict(
        all=groups(rows),
        remaining=groups([r for r in rows if not r["development"]]),
        stress={arm: summarize([r["stress"][arm] for r in rows]) for arm in STRESS},
    )


def validate(t, arm, pulse):
    m = t["rest"]
    stop = t["active_ms"]
    failure = t["first_failure_ms"]
    need(
        22500 <= stop <= 25000
        and (t["reason"] == "deadline") == (stop == 25000)
        and t["meter"]["ticks"] * 2 == stop - 21500
        and t["post_meter"]["ticks"] * 2 == 27000 - stop
        and t["end_of_blend_ms"] == 22500
        and t["independent_ms"] == stop - 22500
        and t["live"] == (stop == 25000 and (failure is None or failure > 25000))
        and t["loss_after_stop_ms"]
        == (failure - stop if failure and failure > stop else None)
        and (t["response"] is not None) == pulse
        and t["recovered"]
        == (
            bool(
                t["response"].get("settle_ms") is not None
                and t["response"].get("settled_end")
            )
            if pulse
            else None
        )
        and t["success"]
        == bool(
            t["live"]
            and t["sustained"]
            and t["independent_ms"] >= 2000
            and not t["meter"]["over_ticks"]
            and (not pulse or t["recovered"])
        )
        and t["max_request_ratio"] <= 0.285002
        and t["max_ankle_ratio"] <= 0.260002,
        "Unauthorized transition",
    )
    u = t["progress"] / 600
    need(
        0 <= u <= 1
        and abs(t["knee_delta_rad"] - 0.28 * u**3 * (10 + u * (-15 + 6 * u))) < 2e-6
        and (arm != "passive" or not t["progress"])
        and 0 <= m["pre_min_n"] <= m["pre_mean_n"] <= m["pad_peak_n"] <= 720
        and 0 <= m["pad_final_n"] <= m["pad_peak_n"]
        and 0 <= m["single_peak_n"] <= 180
        and 0 <= m["guide_peak_n"] <= (280 if arm == "dual" else 140)
        and m["pad_net_max_j"] <= 1e-5
        and m["guide_net_max_j"] <= 1e-5
        and m["pad_work_j"] <= 1e-5
        and m["guide_work_j"] <= 1e-5
        and (arm != "missing" or m["pad_peak_n"] == 0)
        and (arm not in ("seat", "missing") or not m["guide_peak_n"])
        and (arm != "loss" or not m["pad_final_n"])
        and all(
            (m["first_" + k + "_ms"] is None) == (m[k + "_peak_n"] <= 1)
            and (m["first_" + k + "_ms"] or 30000) > 22500
            for k in ("pad", "guide")
        ),
        "Unexpected actuator or fixture load",
    )
    need(all(t[k] == v for k, v in classify(t).items()), "Misclassified rest")


def check_trace(t):
    a = np.array(t["trace"])
    need(
        a.shape == (225, len(FIELDS))
        and np.isfinite(a).all()
        and np.array_equal(a[:, 0], np.arange(22520, 27001, 20)),
        "Missing history",
    )
    m = t["rest"]
    stop = (t["active_ms"] - 22500) // 20
    # Only nominal histories have their full power boundary at an exact block.
    need(
        t["active_ms"] == 25000
        and all(
            abs(x - y) <= 2e-6
            for x, y in (
                (a[stop - 5 : stop, 4].mean(), m["pre_mean_n"]),
                (a[-10:, 4].mean(), m["pad_final_n"]),
                (a[:, 5].max(), m["pad_peak_n"]),
                (a[:, 6].max(), m["guide_peak_n"]),
                (a[:, 7].max(), m["other_peak_n"]),
                (a[stop:, 8].max(), t["post_meter"]["peak_nm"]),
                (a[-1, 9], t["knee_delta_rad"]),
            )
        ),
        "History mismatch",
    )


def references():
    need(sha(c.OUT) == PRIOR, "Confluence baseline changed")
    prior = json.loads(c.OUT.read_bytes())
    c.verify(prior)
    return {base.prior.key(r): r for r in prior["episodes"]}


def bind(rows, negative):
    ix = references()
    for row in rows:
        old = ix.pop(base.prior.key(row), None)
        need(old and row["development"] == old["development"], "Unpaired state")
        for group in (*h.LOADS, "stress"):
            need(
                set(row[group]) == set(STRESS if group == "stress" else MODES),
                "Incomplete trial",
            )
            for arm, t in row[group].items():
                validate(t, arm, group != "quiet")
                h.h.prefix(t, old["quiet"]["bridge"], 22500)
                if row["case"].startswith("h6_") and group != "quiet":
                    check_trace(t)
                if (
                    arm == "passive"
                    and (t["rest"]["first_guide_ms"] or 30000) > 25000
                    and (t["rest"]["first_pad_ms"] or 30000) > 25000
                ):
                    h.h.prefix(t, old[group]["bridge"], 25000)
        for arm in MODES:
            h.h.prefix(row["quiet"][arm], row["pulse"][arm], 23000)
        h.h.prefix(row["stress"]["loss"], row["pulse"]["cradle"], PREFIX_MS)
    need(
        not ix and len(negative) == sum(map(len, INJECT.values())) * len(b.FAULTS),
        "Incomplete injection",
    )
    ref = next(r for r in rows if r["case"].startswith("h6_"))["pulse"]
    for arm, times in INJECT.items():
        for f in b.FAULTS:
            for ms in times:
                t = negative[f"{arm}_{f}_{ms}"]
                validate(t, arm, True)
                h.h.prefix(t, ref[arm], ms)
                need(
                    t["active_ms"] == ms
                    and t["reason"] == tide.NEGATIVE[f]
                    and not t["controlled"]
                    and not t["success"],
                    "Fault override",
                )


def study(folder, panel, score=read_trial):
    rows = []
    for cohort, n, r, ref in panel:
        trial = dict(
            cohort=cohort,
            actor=r["actor"],
            case=r["case"],
            development=ref["development"],
        )
        for label, z in h.LOADS.items():
            trial[label] = {arm: score(folder, r, arm, n, 60, z) for arm in MODES}
        trial["stress"] = {arm: score(folder, r, arm, n, 60, 75) for arm in STRESS}
        rows.append(trial)
    negatives = {
        f"{j[1]}_{j[-2]}_{j[-1]}": score(folder, *j) for j in jobs(panel) if len(j) == 7
    }
    return rows, negatives


def report(rows, negative):
    files = c.sources()
    for name in ("pad.inc", "settle.hpp", "__init__.py", "__main__.py"):
        p = HERE / name
        files[p.as_posix()] = sha(p)
    return dict(
        schema=1,
        confluence_sha256=PRIOR,
        source_sha256=files,
        protocol=dict(
            modes=list(MODES),
            stress=list(STRESS),
            injection_ms={arm: list(times) for arm, times in INJECT.items()},
            faults=list(b.FAULTS),
            branches=8 * (2 * len(MODES) + len(STRESS)) + len(negative),
            step_ms=2,
            deadline_ms=25000,
            record_ms=27000,
            owner_ms=22500,
            loss_ms=25600,
            qualify_ms=160,
            knee_delta_rad=0.28,
            profile_ms=1200,
            history_columns=list(FIELDS),
            pad=dict(
                initial_gap_mm=8,
                deep_gap_mm=55,
                offset_y_mm=135,
                half_width_xy_mm=[170, 160],
                point_mm=[90, 80, -80],
                stiffness_n_m=6200,
                damping_ns_m=185,
                drag_ns_m=210,
                friction=0.55,
                cap_n=180,
            ),
            guide=dict(
                stiffness_n_m=3600,
                damping_ns_m=170,
                cap_n=140,
                single_z_mm=[260],
                single_gap_mm=38,
                dual_z_mm=[310, 0],
                dual_gap_mm=16,
            ),
            scope="MuJoCo only. Fixed pelvic support and optional lateral torso guides registered at 22.5 s. No seat feedback. Authority expires at 25 s followed by damping. No hardware, free-standing or ordinary-chair claim.",
            criterion="Last 100 ms pre-stop mean >=130 N and min >=80 N plus bounded rest. Require full deadline, >=2 s independent, no failure, motor overruns, nonfoot ground contact >1 N, pad cap or aggregate guide load >=140 N. Height >=0.5 m, pelvis <=18 deg, torso <=20 deg, final 200 ms COM speed <=0.05 m/s and pad mean >=180 N.",
            history="Historical selection. Two pilot states. Dual guide added after single-guide trunk drift. Geometry and loss stress use single-guide active transfer. Faults cover both guide setups.",
            promote=False,
        ),
        episodes=rows,
        negative=negative,
        summary=aggregate(rows),
    )


def verify(doc):
    bind(doc["episodes"], doc["negative"])
    need(
        doc == report(doc["episodes"], doc["negative"]),
        "Protocol, source or summary mismatch",
    )
