"""Audit the support premise with integrated plant forces. No controller input."""

from pathlib import Path
from statistics import mean
import numpy as np
from tools import eval_pact as ev
from tools.arc_toe import columns
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

OUT = ev.REVIEW / "bearing.json"


def bearing(flag, force):
    # Same receiver-side definition as the frozen Anchor labels.
    on = (flag > 0) & (force > 60.0)
    sums = np.r_[0, np.cumsum(on)]
    n = np.arange(1, len(sums))
    return on & (sums[1:] - sums[np.maximum(n - 7, 0)] >= 5)


def summarize(rows):
    result = {}
    for key in ("all", "low", "high", "first", "changed"):
        use = [
            v
            for v in rows
            if {
                "all": True,
                "low": v["forecast"] <= 0.35,
                "high": v["forecast"] > 0.35,
                "first": v["ordinal"] == 1,
                "changed": v["changed"],
            }[key]
        ]
        result[key] = dict(
            n=len(use),
            at_start=sum(v["at_start"] for v in use),
            at_eta=sum(v["at_eta"] for v in use),
            unloaded=sum(v["at_start"] and not v["at_eta"] for v in use),
            loaded=sum(not v["at_start"] and v["at_eta"] for v in use),
            continuous=sum(v["continuous"] for v in use),
            mean_forecast=mean(v["forecast"] for v in use) if use else None,
            brier=mean((v["forecast"] - v["at_eta"]) ** 2 for v in use)
            if use
            else None,
            constant_start_brier=mean(float(v["at_start"] != v["at_eta"]) for v in use)
            if use
            else None,
        )
    return result


def run():
    data = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", data["matrix_sha256"])
    g = ev.read(ev.REVIEW / "geometry.json")
    require(g["summary_sha256"] == sha(ev.ROOT / "summary.json"), "Wrong pose series")
    geom = {(r["case"], r["seed"]): r for r in g["rows"]}
    rows = []
    missing = []
    count = 0
    for r in data["episodes"]:
        if r["group"] not in ev.GROUPS or not r["actor"].startswith("contact_"):
            continue
        name, seed = r["case"], r["actor"][-2:]

        def read(name, keys):
            f = ev.ROOT / r[name]
            check(f, r[name + "_sha256"])
            return columns(f.read_bytes(), keys)

        d = read("diag", "trigger skip leg eta supportProb".split())
        v = read(
            "csv", "left_support right_support left_support_fz right_support_fz".split()
        )
        for i, t in enumerate(np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))):
            count += 1
            ix = int(t + np.floor(0.5 * d["eta"][t] + 0.5))
            if ix > r["ticks"]:
                missing.append([name, seed, int(t)])
                continue
            require(t > 0 and ix > t, "Invalid contact time")
            side = "right" if d["leg"][t] == 0 else "left"
            mask = bearing(v[side + "_support"], v[side + "_support_fz"])
            matched = geom[name, seed]["arms"]
            changed = bool(
                i == 0
                and matched
                and matched["strata"]
                and matched["contact"]
                and matched["strata"]["signature"] != matched["contact"]["signature"]
            )
            # CSV [k] is recorded at the END of tick k. Forecast time is
            # relative to the planning pose, before the new command is sent.
            rows.append(
                dict(
                    case=name,
                    seed=seed,
                    tick=int(t),
                    at_tick=ix,
                    side=side,
                    ordinal=i + 1,
                    forecast=float(d["supportProb"][t]),
                    changed=changed,
                    at_start=bool(mask[t - 1]),
                    at_eta=bool(mask[ix - 1]),
                    continuous=bool(np.all(mask[t - 1 : ix])),
                )
            )
    write_json(
        OUT,
        dict(
            rows=rows,
            missing=missing,
            plans=count,
            stats=summarize(rows),
            summary_sha256=g["summary_sha256"],
            source_sha256=sha(Path(__file__)),
        ),
    )
    print(summarize(rows))


if __name__ == "__main__":
    run()
