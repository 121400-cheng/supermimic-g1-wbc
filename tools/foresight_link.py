"""Post hoc SIL test: wrong budget, calibrated budget and delayed age feedback."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import shutil
import tempfile
import numpy as np

from tools import eval_foresight as ev
from tools.report_pivot import read
from tools.step_data import sha, check
from tools.servo_stress import require
from tools.train_step import write_json

RT = Path("tools/foresight_rt")
ARMS = ("compensate", "combined", "foresight")
BUDGETS = (8, 12, "ack")


def reconstruct(age, valid):
    """Match float32 C++ causal updates. The row at k is first available at k+3."""
    estimate = np.full(len(age), 8, dtype=np.float32)
    for k in range(3, len(age)):
        prev = estimate[k - 1]
        sample = age[k - 3] if valid[k - 3] else 8.0
        estimate[k] = prev + np.float32(0.125) * (np.float32(min(20, sample)) - prev)
    return estimate


def variant(folder):
    # Build in a private source tree. All unmodified controller headers and
    # the frozen physical deployment path are shared read-only.
    rt = folder / "tools/foresight_rt"
    rt.mkdir(parents=True)
    for src in (
        Path("cpp_deploy"),
        Path("tools/pivot_rt"),
        Path("tools/cadence_rt"),
        Path("tools/rebound_rt"),
        Path("tools/relay_rt"),
    ):
        (folder / src).symlink_to(src.resolve(), target_is_directory=True)
    for src in RT.iterdir():
        if src.is_file():
            shutil.copyfile(src, rt / src.name)

    def edit(name, edits):
        p = rt / name
        text = p.read_text(encoding="utf8")
        for key, new in edits:
            require(text.count(key) == 1, "Base changed: " + key)
            text = text.replace(key, new)
        p.write_text(text, encoding="utf8")

    edit(
        "anticipate.hpp",
        [
            (
                "float outbound_{};",
                "float outbound_{}; bool adaptive_{}; std::array<float,3> history_{8,8,8};",
            ),
            (
                'if (name!=mode+"@0" && name!=mode+"@8")',
                'if (name!=mode+"@12" && name!=mode+"@8" && name!=mode+"@ack")',
            ),
            (
                "outbound_=name.back()=='8' ? 8.f : 0.f;",
                'adaptive_=name==mode+"@ack"; outbound_=name==mode+"@12" ? 12.f : 8.f;',
            ),
            (
                "void reset() noexcept {\n        close_=0;",
                """void observe(uint64_t k,float age) noexcept {
        history_[k%3]=std::clamp(age,0.f,20.f);
    }
    void reset() noexcept {
        history_.fill(8.f);
        if (adaptive_) outbound_=8.f;
        close_=0;""",
            ),
            (
                "Effect e;",
                "Effect e; if (adaptive_) outbound_+=.125f*(history_[tick%3]-outbound_);",
            ),
        ],
    )
    edit(
        "runtime.cmake",
        [
            (
                '  "Effect e;"',
                '  "void begin_tick(int k)" "void observe(uint64_t k,float age){reflex_.observe(k,age);} void begin_tick(int k)"\n  "Effect e;"',
            ),
            (
                '"ctrl.after_write();',
                '"ctrl.observe(k,rx.seq ? (rx_now-rx.sent_us)*.001f : 8.f); ctrl.after_write();',
            ),
        ],
    )
    build = folder / "build"
    subprocess.run(["bash", rt / "build.sh", build], check=True)
    return build


def run():
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    require(doc["complete"], "Incomplete matrix")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for k, h in spec["protocol"]["sources"].items():
        check(Path(k), h)
    original = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    cases = [c for c in spec["protocol"]["cases"] if c["group"] == "jitter"]
    with tempfile.TemporaryDirectory(prefix="ack-") as tmp:
        temp = Path(tmp)
        b = variant(temp)
        actors = [m + "_" + seed for m in ARMS for seed in ev.SEEDS]
        work = [(a, c, k) for a in actors for c in cases for k in BUDGETS]
        for k in BUDGETS:
            dest = temp / str(k)
            for a in actors:
                (dest / a).mkdir(parents=True)
            for seed in ev.SEEDS:
                name = "relay_" + seed
                target = dest / (name + ".onnx")
                shutil.copyfile(
                    Path("runs/g1_relay/models") / name / "perceptive.onnx", target
                )
                check(target, spec["protocol"]["models"][name])
            shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", dest / "meta.txt")
            check(dest / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
            for c in cases:
                f = c["course"] + ".mjb"
                shutil.copyfile(root / f, dest / f)
                check(dest / f, spec["scenes"][c["course"]]["sha256"])

        def single(item):
            a, c, k = item
            dst = temp / str(k)
            r = ev.execute(b, dst, a, dict(c, budget_ms=k), None, spec["scenes"])
            data = read(dst / r["csv"], ("send_age_us", "packet_seq", "stop"))
            diag = read(dst / r["diag"], ("actuator_ms", "tick", "bias"))
            valid = data["packet_seq"] > 0
            age = data["send_age_us"] / 1000
            est = reconstruct(age, valid) if k == "ack" else np.full(len(age), k)
            keep = data["stop"] == 0
            require(
                np.allclose(est[keep], diag["actuator_ms"][keep], atol=2e-6, rtol=0),
                "Future information or delay mismatch",
            )
            if k == 8:
                require(
                    all(r[h] == original[a, c["case"]][h] for h in ev.HASHES.values()),
                    "Control replay changed",
                )
            mask = valid & keep
            return dict(
                actor=a,
                case=c["case"],
                budget=k,
                mae_ms=float(np.abs(est[mask] - age[mask]).mean()),
                mean_budget_ms=float(est[mask].mean()),
                peak_mrad=float(diag["bias"].max() * 1000),
                **{
                    key: r[key]
                    for key in (
                        "passed",
                        "clean_pass",
                        "fall",
                        "stop",
                        "ticks",
                        *ev.HASHES.values(),
                    )
                },
            )

        with ThreadPoolExecutor(6) as pool:
            first_run = list(pool.map(single, work))
            # The native writer refuses existing logs. Retain pass one in a
            # separate directory until the byte comparisons are complete.
            for k in BUDGETS:
                for a in actors:
                    target = temp / str(k) / a
                    target.rename(target.with_name(a + "_first"))
                    target.mkdir()
            require(
                first_run == list(pool.map(single, work)), "Non-deterministic variant"
            )
    stats = {}
    for a in ARMS:
        stats[a] = {}
        ref = [r for r in first_run if r["actor"][:-3] == a and r["budget"] == 8]
        for k in BUDGETS:
            rows = [r for r in first_run if r["actor"][:-3] == a and r["budget"] == k]
            require(
                len(rows) == 10
                and all(
                    (x["actor"], x["case"]) == (y["actor"], y["case"])
                    for x, y in zip(ref, rows, strict=True)
                ),
                "Wrong pairs",
            )
            stats[a][str(k)] = dict(
                n=len(rows),
                passed=sum(r["passed"] for r in rows),
                fall=sum(r["fall"] for r in rows),
                clean=sum(r["clean_pass"] for r in rows),
                stop=sum(r["stop"] for r in rows),
                gains=sum(
                    r["passed"] and not y["passed"]
                    for r, y in zip(rows, ref, strict=True)
                ),
                losses=sum(
                    y["passed"] and not r["passed"]
                    for r, y in zip(rows, ref, strict=True)
                ),
                mae_ms=float(np.mean([r["mae_ms"] for r in rows])),
                mean_budget_ms=float(np.mean([r["mean_budget_ms"] for r in rows])),
            )
    result = dict(
        summary_sha256=sha(root / "summary.json"),
        script_sha256=sha(Path(__file__)),
        stats=stats,
        rows=first_run,
        repeated=len(first_run),
        reference_matches=30,
        promote=False,
        scope="Post hoc on the same jitter conditions. Actual 12 +/-4 ms outbound. Fixed 8, fixed nominal 12, or EWMA of applied packet age including held ticks. "
        "Age telemetry returned every tick with 6 ms lag and comparable clocks, clipped to 20 ms, 1/8 update, cold start 8 ms. "
        "MAE against concurrent packet age averaged per episode, not the future transmission time. No hardware ACK or delivery guarantee.",
    )
    write_json(ev.REVIEW / "link.json", result)
    print(stats)


if __name__ == "__main__":
    run()
