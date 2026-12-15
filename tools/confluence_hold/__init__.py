"""Passive-release posture and separate environmental support experiments (SIL)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np

from tools import bridge_hold as b
from tools.bridge_hold import h, anchor, need, patch, sha, base, tide

HERE = Path("tools/confluence_hold")
OUT = Path("review/g1-confluence/hold.json")
PRIOR = "9ecac686426f88ecba198c7dde75e74ff92f6f3defd04ac97f9105d5e479cb23"


def stand():
    s = (b.HERE / "stand.hpp").read_text()
    s = patch(
        s,
        '#include "pulse_hold/trim.hpp"',
        '#include "pulse_hold/trim.hpp"\n#include "confluence_hold/terminal.hpp"',
    )
    s = patch(
        s,
        'const std::string kind{std::getenv("ACCORD_ARM")};',
        """confluence::Terminal terminal{};
    const std::string arm{std::getenv("ACCORD_ARM")};
    const std::string kind=arm=="straight" ? "straight" : "bridge";""",
    )
    s = patch(
        s,
        "        balance(s);",
        "        balance(s);\n        terminal.update(arm,*this,s,f);",
    )
    return s


def overlay(folder):
    tmp = folder / "fixture"
    (tmp / "confluence.hpp").write_text(stand())
    local = patch(
        b.local_override(),
        '#include "bridge_hold/stand.hpp"',
        '#include "confluence.hpp"',
    )
    local = patch(
        local,
        "calm,rise,straight_rad",
        "calm,rise,straight_rad,qualified_owner,adjust_tick,travel",
    )
    local = patch(
        local,
        "<<stand_.extension<<",
        "<<(stand_.kind==\"straight\"?stand_.extension:0.f)<<','<<stand_.terminal.settled<<','<<stand_.terminal.ticks<<','<<stand_.terminal.travel<<",
    )
    (tmp / "local.hpp").write_text(local)
    main = tmp / "fixture_main.cpp"
    s = patch(
        main.read_text(),
        "com_z,fx,fy",
        "com_z,a_load,b_load,lift,stretch,line_power,line_energy,normal,other,fx,fy",
    )
    s = patch(
        s,
        "plant.impulse(fx,fy);",
        """plant.impulse(fx,fy);
    plant.sling(k-zero,std::getenv("ACCORD_ARM"));""",
    )
    s = patch(
        s, "plant.energy(energy);", "plant.energy(energy);plant.contact_stats(energy);"
    )
    main.write_text(s)
    cm = tmp / "CMakeLists.txt"
    cm.write_text(
        patch(
            cm.read_text(),
            "  void impulse(double fx,double fy) {",
            '  #include \\"confluence_hold/sling.inc\\"\n  void impulse(double fx,double fy) {',
        )
    )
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


def compile_bench(folder):
    exe = b.compile_bench(folder)
    overlay(folder)
    return exe


def fixtures():
    need(sha(b.OUT) == PRIOR, "Wrong Bridge")
    prior = json.loads(b.OUT.read_bytes())
    b.verify(prior)
    index = {base.prior.key(r): r for r in prior["episodes"]}
    panel = [(n, t, r, index.pop(base.prior.key(old))) for n, t, r, old in b.fixtures()]
    need(not index, "Missing reference")
    return panel


def simulate(folder, exe, tasks):
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, p in enumerate(
            pool.map(lambda args: h.run(exe, folder, *args), tasks), 1
        ):
            print(i, p.name, flush=True)


MODES = ("bridge", "straight", "align", "lower", "sling", "caught", "partial")
STRESS = ("single", "late_loss", "slack")
INJECT = (22000, 23050)


def jobs(panel):
    for arm in MODES:
        for _, n, r, prev in panel:
            for z in h.LOADS.values():
                yield (r, arm, n, 60, z)
    for _, n, r, prev in panel:
        for arm in STRESS:
            yield (r, arm, n, 60, 75)
        if r["case"].startswith("h6_"):
            for fault in b.FAULTS:
                for ms in INJECT:
                    yield (r, "align", n, 60, 75, fault, ms)


def rounded(x):
    return round(float(x), 6)


def measure(folder, r, arm, n, force, z, fault="normal", inject=16500):
    # Independent Bridge checks still enforce the clock, limits, fault latching,
    # controller transition, coverage, work and all 13,500 response samples.
    t = b.measure(folder, r, arm, n, force, z, fault, inject)
    work = h.path(folder, r, arm, n, force, z, fault, inject)
    active = t["active_ms"] // 2
    a = tide.read_table(
        work / "audit.csv",
        (
            "min_knee",
            "travel",
            "qualified_owner",
            "adjust_tick",
            "vx",
            "vy",
            "confidence",
            "weight",
        ),
    )[15:]
    ticks = a["adjust_tick"]
    step = np.diff(ticks, prepend=0)
    moving = step == 1
    moving_leg = arm not in ("bridge", "straight", "sling")
    travel = a["travel"]
    need(
        np.all((step == 0) | moving)
        and not ticks[:11250].any()
        and not step[active:].any()
        and np.all(ticks <= 750)
        and (moving_leg or not ticks.any())
        and np.all(a["qualified_owner"][moving] == 80)
        and np.all((a["weight"][moving] >= 0.25) & (a["weight"][moving] <= 0.75))
        and np.all(a["confidence"][moving] >= 0.98)
        and np.all(np.hypot(a["vx"][moving], a["vy"][moving]) <= 0.055001)
        and np.all(np.diff(travel, prepend=0)[~moving] == 0)
        and np.all((travel >= -0.135001) & (travel <= 0.255001))
        and np.max(np.abs(np.diff(travel))) < 0.00065,
        "Unqualified late motion",
    )
    if arm == "lower":
        need(np.all(travel <= 0), "Wrong lowering")
    else:
        need(np.all(travel >= 0), "Wrong alignment")
    t["travel_rad"] = float(travel[-1])
    t["progress"] = int(ticks[-1])
    t["min_live_knee"] = float(a["min_knee"][10750:active].min())
    trip = (n + 30) // 2
    e = tide.read_table(
        work / "meter.csv",
        (
            "a_load",
            "b_load",
            "lift",
            "stretch",
            "line_power",
            "line_energy",
            "normal",
            "other",
            "com_x",
            "com_y",
            "com_z",
        ),
    )[trip:]
    p = tide.read_table(
        work / "branch.csv",
        (
            "z_pelvis",
            "h_rel",
            "pelvis_tilt_deg",
            "torso_tilt_deg",
            "left_support",
            "right_support",
        ),
    )[trip:]
    # Conservative engineering screen; a supported torso is not autonomous standing.
    t["passive"] = arm in ("sling", "caught", *STRESS)
    t["contact"] = contact(e, p, active, arm)
    t["bounded"] = bounded(t)
    return t


def contact(e, p, active, arm):
    enabled = arm in ("caught", "sling", *STRESS)
    tension = e["a_load"] + e["b_load"]
    cable_peak = np.maximum(e["a_load"], e["b_load"])
    loss = np.cumsum(e["line_power"] * 0.002) + e["line_energy"]
    need(
        not tension[:11250].any()
        and (enabled or not tension.any())
        and cable_peak.max() <= 275
        and min(e["a_load"].min(), e["b_load"].min()) >= 0
        and (not e["b_load"].any() if arm == "single" else True)
        and (not tension[12800:].any() if arm == "late_loss" else True)
        and np.all(np.abs(e["lift"]) <= tension + 1e-6)
        and np.all(tension[e["stretch"] == 0] == 0)
        and loss.max() <= 1.0e-5,
        "Sling clock, unilateral load or discrete passivity",
    )
    post = e[active:]
    fall = p[active:]
    com = np.stack([post[k] for k in ("com_x", "com_y", "com_z")], axis=1)
    speed = np.linalg.norm(com[10:] - com[:-10], axis=1) / 0.02
    first = anchor.first_ms(post["other"] > 1)
    # 20 ms sliding normal impulse isolates collisions from per-tick extremes.
    impulse = 0.002 * np.convolve(post["other"], np.ones(10), mode="valid")
    unsupported = fall["left_support"] + fall["right_support"] == 0
    return dict(
        min_height_m=rounded(fall["h_rel"].min()),
        max_pelvis_deg=rounded(fall["pelvis_tilt_deg"].max()),
        max_torso_deg=rounded(fall["torso_tilt_deg"].max()),
        unsupported_ms=int(np.sum(unsupported) * 2),
        speed_end_mps=rounded(speed[-100:].max()),
        descent_mps=rounded(np.max((com[:-10, 2] - com[10:, 2]) / 0.02)),
        drop_peak_mm=rounded(
            1000 * (p["z_pelvis"][active - 1] - fall["z_pelvis"].min())
        ),
        ground_peak_n=rounded(post["normal"].max()),
        other_peak_n=rounded(post["other"].max()),
        other_20ms_ns=rounded(impulse.max()),
        first_other_ms=first,
        tension_on_ms=anchor.first_ms(tension > 0),
        lift_end_n=rounded(post["lift"][-100:].mean()),
        peak_line_n=rounded(cable_peak.max()),
        saturation_ms=int((cable_peak >= 275).sum() * 2),
        stretch_mm=rounded(1000 * post["stretch"].max()),
        work_j=rounded(0.002 * e["line_power"].sum()),
        net_plus_elastic_max_j=rounded(loss.max()),
    )


def bounded(t):
    m = t["contact"]
    return bool(
        t["success"]
        and t["first_failure_ms"] is None
        and t["active_ms"] == 25000
        and not t["post_meter"]["over_ticks"]
        and m["min_height_m"] >= 0.5
        and m["max_pelvis_deg"] <= 18
        and m["max_torso_deg"] <= 20
        and m["speed_end_mps"] <= 0.05
        and m["other_peak_n"] <= 1
        and m["saturation_ms"] == 0
    )


IMPACT_KEYS = (
    "min_height_m",
    "max_pelvis_deg",
    "max_torso_deg",
    "drop_peak_mm",
    "descent_mps",
    "speed_end_mps",
    "first_other_ms",
    "other_20ms_ns",
    "ground_peak_n",
    "other_peak_n",
    "peak_line_n",
    "lift_end_n",
    "stretch_mm",
    "saturation_ms",
    "work_j",
    "unsupported_ms",
)


def stats(group):
    result = dict(
        n=len(group),
        powered=sum(t["success"] for t in group),
        recovered=sum(t["recovered"] is True for t in group)
        if any(t["response"] for t in group)
        else None,
        failure=sum(t["first_failure_ms"] is not None for t in group),
        bounded=sum(t["bounded"] for t in group),
        full_motion=sum(t["progress"] == 750 for t in group),
        min_live_knee=min(t["min_live_knee"] for t in group),
        peak=max(t["meter"]["peak_nm"] for t in group),
        powered_over=sum(t["meter"]["over_ticks"] for t in group),
        damping_over=sum(t["post_meter"]["over_ticks"] for t in group),
        tension_before_stop=sum(
            (t["contact"]["tension_on_ms"] or 99999) <= t["active_ms"] for t in group
        ),
        loss_ms=anchor.distribution(t["loss_after_stop_ms"] for t in group),
        first_half_s_drop_mm=anchor.distribution(
            t["height_loss_500_mm"] for t in group
        ),
        recovery_ms=anchor.distribution(
            t["response"].get("settle_ms") for t in group if t["response"]
        ),
        live_abs_j=anchor.distribution(
            t["window"]["work_abs_j"] for t in group if t["window"]
        ),
        live_effort_nm2_s=anchor.distribution(
            t["window"]["integral_nm2_s"] for t in group if t["window"]
        ),
    )
    result["physical"] = {
        k: anchor.distribution(t["contact"][k] for t in group) for k in IMPACT_KEYS
    }
    return result


def compare(group, arm, ref):
    result = b.comparison(group, arm, ref)
    recovered = [r for r in group if r[arm]["recovered"] and r[ref]["recovered"]]
    delta = [
        r[arm]["response"]["settle_ms"] - r[ref]["response"]["settle_ms"]
        for r in recovered
    ]
    result["recovered_pairs_ms"] = dict(
        n=len(delta), lower=sum(v < 0 for v in delta), delta=anchor.distribution(delta)
    )
    for k in (
        "ground_peak_n",
        "other_20ms_ns",
        "descent_mps",
        "other_peak_n",
        "drop_peak_mm",
    ):
        differences = [
            round(r[arm]["contact"][k] - r[ref]["contact"][k], 6) for r in group
        ]
        result[k] = dict(
            lower=sum(x < 0 for x in differences),
            delta=anchor.distribution(differences),
        )
    return result


def aggregate(rows):
    def partition(part):
        groups = {k: [r[k] for r in part] for k in h.LOADS}
        groups["combined"] = groups["quiet"] + groups["pulse"]
        return {
            k: dict(
                arms={m: stats([r[m] for r in group]) for m in MODES},
                pairs={
                    m + "_vs_" + n: compare(group, m, n)
                    for m, n in (
                        ("align", "bridge"),
                        ("align", "straight"),
                        ("partial", "straight"),
                        ("lower", "bridge"),
                        ("sling", "bridge"),
                        ("caught", "align"),
                    )
                },
            )
            for k, group in groups.items()
        }

    return dict(
        all=partition(rows),
        remaining=partition([r for r in rows if not r["development"]]),
        degraded={k: stats([r["stress"][k] for r in rows]) for k in STRESS},
    )


def validate(t, arm, pulse):
    contact_report = t["contact"]
    stop = t["active_ms"]
    first = t["first_failure_ms"]
    need(
        21500 <= stop <= 25000
        and (t["reason"] == "deadline") == (stop == 25000)
        and t["meter"]["ticks"] * 2 == stop - 21500
        and t["post_meter"]["ticks"] * 2 == 27000 - stop
        and t["independent_ms"] == max(0, stop - 22500)
        and (
            t["end_of_blend_ms"] == 22500 if stop >= 22500 else not t["end_of_blend_ms"]
        )
        and (t["response"] is not None) == pulse
        and t["recovered"]
        == (
            bool(
                t["response"].get("settle_ms") is not None
                and t["response"]["settled_end"]
            )
            if pulse
            else None
        )
        and t["live"] == (stop == 25000 and (first is None or first > 25000))
        and t["loss_after_stop_ms"]
        == (first - stop if first and first > stop else None)
        and t["success"]
        == bool(
            t["live"]
            and t["sustained"]
            and t["independent_ms"] >= 2000
            and not t["meter"]["over_ticks"]
            and (not pulse or t["recovered"])
        )
        and t["max_request_ratio"] <= 0.285002
        and t["max_ankle_ratio"] <= 0.260002
        and t["bounded"] == bounded(t),
        "Invalid timing or recovery",
    )
    load = contact_report["peak_line_n"]
    need(
        t["passive"] == (arm in ("sling", "caught", *STRESS))
        and 0 <= load <= 275
        and contact_report["net_plus_elastic_max_j"] <= 1e-5
        and (t["passive"] or (not load and contact_report["tension_on_ms"] is None))
        and (not load or contact_report["tension_on_ms"] >= 22500)
        and 0 <= t["progress"] <= 750
        and -0.135001 <= t["travel_rad"] <= 0.255001
        and (t["travel_rad"] <= 0 if arm == "lower" else t["travel_rad"] >= 0)
        and (arm not in ("bridge", "straight", "sling") or not t["progress"]),
        "Invalid passive support or posture",
    )


def references():
    need(sha(b.OUT) == PRIOR, "Bridge report changed")
    doc = json.loads(b.OUT.read_bytes())
    b.verify(doc)
    return {base.prior.key(x): x for x in doc["episodes"]}


def bind(rows, negative):
    index = references()
    for r in rows:
        key = base.prior.key(r)
        need(key in index, "Duplicate or missing trial")
        prior = index.pop(key)
        need(r["development"] == prior["development"], "Development label changed")
        for load in (*h.LOADS, "stress"):
            group = r[load]
            need(
                set(group) == set(STRESS if load == "stress" else MODES),
                "Unpaired modes",
            )
            for m, t in group.items():
                validate(t, m, load != "quiet")
                h.h.prefix(t, prior["quiet"]["bridge"], 22500)
                if m in ("straight", "bridge"):
                    ref = prior[load][m]
                    need(
                        all(
                            t[k] == ref[k]
                            for k in (
                                "pose_sha256",
                                "csv_sha256",
                                "success",
                                "meter",
                                "post_meter",
                            )
                        ),
                        "Physical source mismatch",
                    )
                if t["passive"] and (t["contact"]["tension_on_ms"] or 99999) > 25000:
                    physical = r["pulse" if load == "stress" else load][
                        "bridge" if m == "sling" else "align"
                    ]
                    h.h.prefix(t, physical, 25000)
        for arm in MODES:
            h.h.prefix(r["quiet"][arm], r["pulse"][arm], 23000)
        h.h.prefix(r["stress"]["late_loss"], r["pulse"]["caught"], 25000)
    need(not index and len(negative) == len(b.FAULTS) * len(INJECT), "Incomplete panel")
    selected = next(r for r in rows if r["case"].startswith("h6_"))
    check_trace(selected)
    ref = selected["pulse"]["align"]
    for f in b.FAULTS:
        for at in INJECT:
            t = negative[f"{f}_{at}"]
            h.h.prefix(t, ref, at)
            validate(t, "align", True)
            need(
                t["active_ms"] == at
                and not t["success"]
                and t["reason"] == tide.NEGATIVE[f],
                "Fault bypass",
            )


FIELDS = [
    "end_ms",
    "pelvis_z_m",
    "pelvis_deg",
    "torso_deg",
    "ground_peak_n",
    "other_peak_n",
    "lift_mean_n",
    "left_mean_n",
    "right_mean_n",
    "motor_peak_nm",
]


def trace(folder, r, n, m, t):
    work = h.path(folder, r, m, n, 60, 75)
    need(
        sha(work / "meter.csv") == t["meter_sha256"]
        and sha(work / "branch.csv") == t["csv_sha256"],
        "Trace input changed",
    )
    p = tide.read_table(
        work / "branch.csv",
        (
            "z_pelvis",
            "pelvis_tilt_deg",
            "torso_tilt_deg",
            "left_support_fz",
            "right_support_fz",
        ),
    )[-2250:]
    e = tide.read_table(work / "meter.csv", ("normal", "other", "lift", "peak_nm"))[
        -2250:
    ]

    def peak(x):
        return np.max(x.reshape(-1, 10), axis=1)

    def mean(x):
        return np.mean(x.reshape(-1, 10), axis=1)

    data = np.stack(
        [
            np.arange(22520, 27001, 20),
            p["z_pelvis"][9::10],
            p["pelvis_tilt_deg"][9::10],
            p["torso_tilt_deg"][9::10],
            peak(e["normal"]),
            peak(e["other"]),
            mean(e["lift"]),
            mean(p["left_support_fz"]),
            mean(p["right_support_fz"]),
            peak(e["peak_nm"]),
        ],
        axis=1,
    )
    return np.round(data, 6).tolist()


def check_trace(row):
    panel = row["history"]
    need(set(panel) == set(MODES + STRESS), "Missing trace")
    for arm, values in panel.items():
        t = row["pulse" if arm in MODES else "stress"][arm]
        table = np.array(values)
        need(
            table.shape == (225, len(FIELDS))
            and np.isfinite(table).all()
            and np.array_equal(table[:, 0], np.arange(22520, 27001, 20)),
            "Trace clock",
        )
        post = table[125:]
        need(
            t["active_ms"] == 25000
            and abs(post[:, 4].max() - t["contact"]["ground_peak_n"]) <= 1e-6
            and abs(post[:, 5].max() - t["contact"]["other_peak_n"]) <= 1e-6
            and abs(post[:, 9].max() - t["post_meter"]["peak_nm"]) <= 1e-6
            and abs(post[-10:, 6].mean() - t["contact"]["lift_end_n"]) <= 1e-6
            and (t["passive"] or not table[:, 6].any()),
            "Trace mismatch",
        )


def study(folder, panel, scorer=measure):
    rows = []
    negative = {}
    for cohort, n, r, prev in panel:
        result = dict(
            cohort=cohort,
            case=r["case"],
            actor=r["actor"],
            development=prev["development"],
        )
        for label, z in h.LOADS.items():
            result[label] = {arm: scorer(folder, r, arm, n, 60, z) for arm in MODES}
        result["stress"] = {arm: scorer(folder, r, arm, n, 60, 75) for arm in STRESS}
        if r["case"].startswith("h6_"):
            result["history"] = {
                m: trace(folder, r, n, m, t)
                for m, t in {**result["pulse"], **result["stress"]}.items()
            }
        rows.append(result)
    for args in jobs(panel):
        if len(args) == 7:
            f, ms = args[-2:]
            negative[f"{f}_{ms}"] = scorer(folder, *args)
    bind(rows, negative)
    return rows, negative


def sources():
    hashes = b.sources()
    for name in ("sling.inc", "terminal.hpp", "__main__.py", "__init__.py"):
        p = HERE / name
        hashes[p.as_posix()] = sha(p)
    return hashes


def report(rows, negative):
    return dict(
        schema=1,
        bridge_sha256=PRIOR,
        source_sha256=sources(),
        owner_sha256=hashlib.sha256(stand().encode()).hexdigest(),
        protocol=dict(
            arms=list(MODES),
            degraded=list(STRESS),
            states=8,
            development_states=2,
            branches=16 * len(MODES) + 8 * len(STRESS) + len(negative),
            sample_ms=2,
            deadline_ms=25000,
            record_ms=27000,
            owner_ms=22500,
            history_columns=FIELDS,
            qualify_ms=160,
            profile_ms=1500,
            perturb_ms=[12000, 23000],
            second_force_n=[45, 60],
            line=dict(
                plant_only=True,
                fixed_anchor_ms=22500,
                separation_m=0.21,
                vertical_m=0.70,
                slack_mm=22,
                loose_mm=120,
                stiffness_n_m=4200,
                damping_ns_m=185,
                cap_n=275,
                late_loss_ms=25600,
            ),
            faults=list(b.FAULTS),
            inject_ms=list(INJECT),
            scope="MuJoCo only, historical stress states. Independent owner before 25 s then damping with no extension. Assisted trials require an additional external dual-line support model.",
            criterion="Original Bridge powered transfer plus 2 s after expiry without physical failure, no post-stop motor monitor overruns, h_rel >=0.50 m, pelvis <=18 deg, torso <=20 deg, no non-foot ground normal >1 N, final 200 ms COM speed <=0.05 m/s and no line saturation.",
            sequence="Two development states inspected before full runs. Partial is a supplementary replay selected after Align exposed impact cost. The bounded-rest screen is descriptive.",
            promote=False,
        ),
        episodes=rows,
        negative=negative,
        summary=aggregate(rows),
    )


def verify(doc):
    rows, negative = doc["episodes"], doc["negative"]
    bind(rows, negative)
    need(doc == report(rows, negative), "Source, protocol or aggregate mismatch")
