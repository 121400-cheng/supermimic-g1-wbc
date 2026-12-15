"""Reversed impulse scan on frozen Landing controllers. No retuning."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import tempfile
from pathlib import Path
from tools import landing_hold as h
from tools.landing_hold import sha, need

OUT = Path("review/g1-landing/recover.json")
PRIOR = "fb10447aee8839ff0fe9fb200e15e9fa894132692ff0092182e35ed4562de605"
ARMS = ("anchor", "guard")
# Negative force scalar reverses the existing (.6,-.8) world direction.
LOADS = (-60, -90)


def cases():
    need(sha(h.OUT) == PRIOR, "Changed baseline")
    doc = json.loads(h.OUT.read_bytes())
    for p, d in doc["source_sha256"].items():
        need(sha(Path(p)) == d, p)
    pool = h.fixtures()
    chosen = []
    for name in h.reach.SETS:
        for actor in ("relay_s1", "relay_s2"):
            sub = [(b, r) for n, b, r, _ in pool if n == name and r["actor"] == actor]
            for dynamic in (False, True):
                # Include the sole stair state where available. Other static
                # comparisons use flat. Dynamic uses the lowest gap ID.
                relevant = [(b, r) for b, r in sub if r["dynamic"] == dynamic]

                def priority(pair):
                    k = pair[1]["case"]
                    return (
                        0 if k.startswith("h6_") else 1 if k.startswith("flat") else 2,
                        k,
                    )

                b, r = min(relevant, key=priority)
                old = next(
                    e
                    for e in doc["episodes"]
                    if e["cohort"] == name
                    and e["actor"] == actor
                    and e["case"] == r["case"]
                )
                chosen.append((name, b, r, old))
    need(
        len(chosen) == 8
        and sum(not d["pulse"]["guard"]["survived"] for *_, d in chosen) == 1,
        "Expected a matched stair comparison",
    )
    return chosen


def simulate(exe, folder, chosen):
    jobs = [(r, m, b, f) for f in LOADS for _, b, r, _ in chosen for m in ARMS]
    with ThreadPoolExecutor(2) as pool:
        for i, p in enumerate(pool.map(lambda t: h.run(exe, folder, *t), jobs), 1):
            if i % 4 == 0:
                print(i, p.name, flush=True)


def scan(folder, *, replay=True):
    sample = cases()
    if replay:
        simulate(h.compile_bench(folder), folder, sample)
    rows = []
    for cohort, b, r, old in sample:
        tests = {}
        for force in LOADS:
            arm = {}
            for m in ARMS:
                t = h.measure(folder, r, m, b, force)
                ref = old["pulse"][m]
                need(
                    t["prefix_sha256"]["12000"] == ref["prefix_sha256"]["12000"]
                    and t["pre_impulse"] == ref["pre_impulse"]
                    and t["fade"] == ref["fade"],
                    "Disturbance changed its own prefix",
                )
                arm[m] = t
            tests[str(-force)] = arm
        rows.append(
            dict(
                cohort=cohort,
                actor=r["actor"],
                case=r["case"],
                dynamic=r["dynamic"],
                forward={m: old["pulse"][m] for m in ARMS},
                reverse=tests,
            )
        )
    by_load = {"forward_60": [r["forward"] for r in rows]}
    for f in LOADS:
        by_load["reverse_" + str(-f)] = [r["reverse"][str(-f)] for r in rows]
    summary = {
        k: dict(
            arms={m: h.stats([x[m] for x in group]) for m in ARMS},
            guard_vs_anchor=h.compare(group, "anchor"),
        )
        for k, group in by_load.items()
    }
    return dict(
        prior_sha256=PRIOR,
        source_sha256=sha(Path("tools/landing_recover.py")),
        controller_sha256=json.loads(h.OUT.read_bytes())["controller_sha256"],
        protocol=dict(
            new_branches=32,
            reference_branches=16,
            axis_xy=[-0.6, 0.8],
            loads_n=[-x for x in LOADS],
            injection_ms=[12000, 12100],
            arms=list(ARMS),
            selection="One nominal and one dynamic case per historical/noisy by s1/s2 stratum. Nominal takes stairs if available, otherwise flat. Dynamic takes the lexicographically first gap. This deliberately includes the previous loss. No controller changes.",
            scope="Reversed impulse and higher load use the same eight initial states and 12-second pre-impact traces. This is a stress diagnostic, not a new independent terrain sample or an estimate of a continuous force threshold. Response and survival use Landing definitions.",
        ),
        episodes=rows,
        summary=summary,
    )


def save(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for k, v in data["summary"].items():
        print(
            k,
            [
                (m, a["survived"], a["settled"], a["recovered"])
                for m, a in v["arms"].items()
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="landing-hold-reverse-") as tmp:
        save(scan(Path(tmp)), args.out)
