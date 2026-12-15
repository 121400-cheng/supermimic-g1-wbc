"""Package one audited G1 Span case for six-way, offline, packet-level reproduction."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import json
import math
from pathlib import Path
import struct
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import archive_arc as previous
from tools import eval_span as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_span/G1-Span-SIL.zip")
ARMS = ("relay", "arc", "free", "lock", "passive", "span")
README = """# G1 Span 单场复现

完整解压到 Linux 或 WSL 的 Linux 文件系统，进入解压目录后运行

    python3 run_sil.py

如需保留日志和 results.json，可指定尚未创建的输出目录

    python3 run_sil.py --output ~/span-results

环境为 x86-64 Linux、Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、
MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖就绪后无需原仓库、训练数据、GPU、显示器或网络。

## 配对与选取

本例首沟宽 {width_mm} mm，偏移 {offset_mm} mm，目标速度 {speed_cm_s} cm/s，策略种子 {seed}。
控制频率 500 Hz，传感器和执行器链路各延迟 8 ms，含 4 ms 电机时间常数、2 mrad 回差和被动摩擦。
采用标称驱动，未启用加速热过程、推理回放或链路抖动。

| 方案 | 触壁预警 | 控制 | 逆动力学前馈 |
|---|---|---|---|
| relay | 旁路记录 | 无叠加 | 无 |
| arc | 自适应 | 足尖轨迹 | Arc |
| free | 自适应 | 全足截面 | Arc |
| lock | 自适应 | 全足截面并抑制同沿重复规划 | Arc |
| passive | 自适应 | 全足截面并抑制同沿重复规划 | 无 |
| span | 自适应 | 全足截面并抑制同沿重复规划 | Span |

六组共同记录 40–120 ms 自适应预警。以种子、路线为序选择首个达到以下十项覆盖的主试验。
除旁路外五组分别要有触发且实际收到了非零目标偏置。带前馈的四组还分别要有非零前馈量送达。
最后一项要求 lock 首次同沿抑制时，free 组此前的姿态和预警相同、当时接受动作且接收端收到非零指令。
如无全覆盖则取覆盖最多的首组。此次达到 {coverage}/10 项。通过、跌倒和触壁时长都未参与选择。
该样本用于演示执行链路。完整表现与回归需要查看全部 480 次仿真。

## 逐拍核验

先在临时目录构建原始程序并运行六组。逐组核对 5 份输出摘要和重算的通过判据。
然后只在临时源副本中添加两个记录点，分别位于指令入队之前和 MuJoCo 接收端计算电机力矩之前。
重新编译再跑六组，要求所有 30 份研究输出与首次运行及原实验均逐字节一致。程序同时核对
每拍发送的 29 个有符号 tau_ff 分量及其绝对峰值、脚侧、接收端包序号与原向量。
接收端另核对各轴前馈不超过本轴力矩限值的 6% 和 4 N·m 两者中的较小值。初始化或
停机时接收向量应为零。若保留输出，probe 下各方案的 sent.f32、received.f32 为小端，
每行 29 个单精度数，步长 2 ms。rx_ff_ms 是实际收到非零前馈指令的持续时间。
逆动力学前馈会与 PD 相加，之后还有饱和和电机滤波，因此这些向量不能代表最终关节力矩。

PASS 表示两轮仿真和收发核验一致。已复现的失败轨迹同样计入。构建目录和编译环境可能影响 ELF 摘要，
因此不要求重编译的二进制哈希相同。更换 CPU 或数值库可能改变轨迹。此包仅用于软件在环分析。
"""


def signals(plant, diag, arm):
    """Check controller permissions, output provenance and packet timing."""
    with plant.open(encoding="ascii", newline="") as f:
        state = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    if not state or len(state) != len(commands):
        raise ValueError("Mismatched command trace")
    legacy = arm == "relay"
    full = arm in ("free", "lock", "passive", "span")
    lock = arm in ("lock", "passive", "span")
    if arm not in ("relay", "arc", "free", "lock", "passive", "span"):
        raise ValueError("Unknown case")
    terms = dict(
        lift=0.006001,
        lead=0.006001,
        residual=0.003001,
        bias=0.055001 if full else 0.040001,
        ff=4.00001,
        request=0.055001 if full else 0.040001,
        rate=2.06301 if full else 1.71001,
        accel=127.1001 if full else 120.0001,
    )
    counts = {k + "_ms": 0 for k in terms}
    counts.update(
        pulses=0,
        triggers=0,
        rx_bias_ms=0,
        rx_ff_ms=0,
        peak_ff_nm=0.0,
        plans=0,
        blocks=0,
        rejected=0,
    )
    last = 0
    for i, (r, d) in enumerate(zip(state, commands, strict=True)):
        if (
            int(d["tick"]) != i
            or int(r["policy_seq"]) != int(d["seq"])
            or float(d["actuator_ms"]) != 8.0
            or int(d["pulse"]) not in (-1, 0, 1)
            or int(d["stage"]) not in (0, 1, 2, 3)
            or int(d["leg"]) not in (-1, 0, 1)
            or not 52.0 <= float(d["window"]) <= 108.0
        ):
            raise ValueError("Wrong controller timing")
        for k, t in (("fixed", "fixed_eta"), ("adaptive", "eta")):
            hit = int(d[k])
            eta = float(d[t])
            if hit not in (-1, 0, 1) or not (eta == 0 if hit < 0 else 40 <= eta <= 120):
                raise ValueError("Bad onset timing")
        expected = -1 if legacy else int(d["adaptive"])
        if int(d["trigger"]) != expected:
            raise ValueError("Wrong trigger source")
        counts["pulses"] += int(int(d["pulse"]) >= 0)
        counts["triggers"] += int(expected >= 0)
        in_motion = int(d["stage"]) > 0
        if in_motion and (legacy or int(d["leg"]) < 0):
            raise ValueError("Unexpected swing")
        start = in_motion and float(d["elapsed"]) == 0
        skip = int(d["skip"])
        locked = int(d["locked"])
        epoch = int(d["epoch"])
        if (
            skip not in range(6)
            or locked not in (0, 1)
            or (not lock and locked)
            or (skip and expected < 0)
            or (skip == 5 and (not locked or in_motion or epoch < 1))
            or (start and (locked or expected != int(d["leg"]) or (full and epoch < 1)))
            or ((expected >= 0 and skip == 0) != start)
        ):
            raise ValueError("Inconsistent intervention or lock")
        counts["plans"] += int(start)
        counts["blocks"] += int(skip == 5)
        counts["rejected"] += int(skip > 0)
        counts["peak_ff_nm"] = max(counts["peak_ff_nm"], float(d["ff"]))
        for name, cap in terms.items():
            value = float(d[name])
            if not 0 <= value <= cap:
                raise ValueError("Invalid correction")
            if value > 0:
                if int(d["near"]) != 1 or int(d["enabled"]) != 1:
                    raise ValueError("Unauthorized correction")
                if name == "ff" and arm not in ("arc", "free", "lock", "span"):
                    raise ValueError("Wrong feedforward arm")
                if arm == "relay" or (
                    not legacy
                    and (not in_motion or name in ("lead", "lift", "residual"))
                ):
                    raise ValueError("Unexpected correction")
                counts[name + "_ms"] += 2
        if not legacy and float(d["bias"]) > float(d["request"]) + 1.0e-7:
            raise ValueError("Amplified request")
        packet = int(r["packet_seq"])
        if not last <= packet <= i + 1:
            raise ValueError("Invalid packet sequence")
        last = packet
        if int(r["applied_seq"]) and not int(r["stop"]):
            if (
                packet < 1
                or int(r["send_age_us"]) != (i + 1 - packet) * 2000
                or int(commands[packet - 1]["seq"]) != int(r["applied_seq"])
            ):
                raise ValueError("Mismatched packet")
            for k in ("bias", "ff"):
                counts["rx_" + k + "_ms"] += 2 * int(float(commands[packet - 1][k]) > 0)
    if not legacy and (counts["bias_ms"] or counts["ff_ms"]) and not counts["triggers"]:
        raise ValueError("Untriggered plan")
    return counts


def verify_vectors(folder, plant, diag, arm):
    """Inspect receiver values directly rather than inferring torque from a pose."""

    def vectors(name):
        return list(struct.iter_unpack("<29f", (folder / name).read_bytes()))

    sent = vectors("sent.f32")
    received = vectors("received.f32")
    with plant.open(encoding="ascii", newline="") as f:
        state = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    zero = (0.0,) * 29
    active = 0
    for r, d, tx, rx in zip(state, commands, sent, received, strict=True):
        if not all(math.isfinite(v) for v in tx + rx):
            raise ValueError("Non-finite feedforward")
        peak = max(map(abs, tx))
        if abs(peak - float(d["ff"])) > 1.0e-7 or peak > 4.00001:
            raise ValueError("Diagnostic feedforward mismatch")
        for axis, value in enumerate(tx):
            if value and (
                arm not in ("arc", "free", "lock", "span")
                or axis // 6 != int(d["leg"])
                or axis % 6 not in (0, 3, 4)
            ):
                raise ValueError("Feedforward outside swing leg")
        packet = int(r["packet_seq"])
        live = int(r["applied_seq"]) and not int(r["stop"])
        if live and not 1 <= packet <= len(sent):
            raise ValueError("Unknown receiver packet")
        if rx != (sent[packet - 1] if live else zero):
            raise ValueError("Changed received feedforward")
        active += 2 * int(max(map(abs, rx)) > 0)
    return dict(ticks=len(sent), joint_samples=29 * len(sent), rx_ff_ms=active)


def first_suppression(free, lock):
    """Verify the matched prefix before considering the free arm packet."""

    def rows(path):
        with path.open(encoding="ascii", newline="") as f:
            return list(csv.DictReader(f))

    a, b = rows(free["diag"]), rows(lock["diag"])
    index = next((i for i, d in enumerate(b) if int(d["skip"]) == 5), None)
    end = len(b) if index is None else index + 1
    if len(a) < end or (index is None and len(a) != len(b)):
        raise ValueError("Broken pre-lock duration")
    length = (end + 1 if index is None else end) * 37 * 8
    x, y = (arm["pose"].read_bytes()[:length] for arm in (free, lock))
    if (
        len(x) != length
        or x != y
        or any(a[i]["adaptive"] != b[i]["adaptive"] for i in range(end))
    ):
        raise ValueError("Broken pre-lock history")
    if index is None or int(a[index]["skip"]) != 0:
        return False
    last = next(
        (
            i
            for i in range(end, len(a))
            if not int(a[i]["stage"]) or not float(a[i]["elapsed"])
        ),
        len(a),
    )
    for r in rows(free["csv"]):
        source = int(r["packet_seq"]) - 1
        if int(r["applied_seq"]) and not int(r["stop"]) and index <= source < last:
            if float(a[source]["bias"]) > 0 or float(a[source]["ff"]) > 0:
                return True
    return False


# Retain the previous stage's score, native rebuild and vector probe hooks in one place.
instrument = previous.instrument


def make_runner():
    base = previous.RUNNER
    start = base.index("def signals(")
    stop = base.index("def instrument(", start)
    common = (
        base[:start]
        + "\n\n".join(
            getsource(f) for f in (signals, verify_vectors, first_suppression)
        )
        + "\n\n"
        + base[stop:]
    )
    for name, target in (
        ("G1 Arc", "G1 Span"),
        ("g1_arc_sim", "g1_span_sim"),
        ("tools/arc_rt", "tools/span_rt"),
        ("g1-arc-", "g1-span-"),
        ("    failed = []", "    failed = []\n    traces = {}"),
        (
            "        expected = spec",
            "        traces[actor[:-3]]=paths\n        expected = spec",
        ),
        (
            "    if failed:",
            "    if first_suppression(traces['free'],traces['lock']) != spec['coverage']['lock_vs_free']:\n        failed.append('lock comparison')\n    if failed:",
        ),
    ):
        require(name in common, "Missing runner hook " + name)
        common = common.replace(name, target)
    return common


RUNNER = make_runner()


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 480
        and audit["historical_matches"] == 16
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["arc_sha256"] == ev.PRIOR
        and data["actors"] == ev.ACTORS,
        "Missing verified Span campaign",
    )
    index = {(x["actor"], x["case"]): x for x in data["episodes"]}
    require(
        set(index) == {(a, c["case"]) for a in ev.ACTORS for c in plan["cases"]},
        "Incomplete campaign",
    )
    cases = [c for c in plan["cases"] if c["group"] == "primary"]
    require(len(cases) == 5, "Expected five primary profiles")
    for c in cases:
        flags = c["flags"]
        require(
            c["profile"] == "combined"
            and c["budget_ms"] == 8
            and not c["timed"]
            and not c["dynamic"]
            and all(
                flags[flags.index(k) + 1] == v
                for k, v in (
                    ("--sensor-ms", "8"),
                    ("--actuator-ms", "8"),
                    ("--jitter-ms", "0"),
                )
            ),
            "Expected nominal 8+8 ms case",
        )
        for actor in ev.ACTORS:
            r = index[actor, c["case"]]
            require(
                all(r[k] == value for k, value in c.items())
                and all(
                    r[k] == actor + "/" + c["case"] + ext for k, ext in ev.FILES.items()
                ),
                "Wrong paired condition",
            )
    return cases, index


def coverage(counters, seed, lock_vs_free):
    def values(arm):
        return counters[arm + "_" + seed]

    return {
        **{
            a + "_rx_bias": bool(values(a)["triggers"] and values(a)["rx_bias_ms"])
            for a in ARMS[1:]
        },
        **{
            a + "_rx_ff": bool(values(a)["rx_ff_ms"])
            for a in ("arc", "free", "lock", "span")
        },
        "lock_vs_free": lock_vs_free,
    }


def decide(root, cases, index):
    best = None
    highest = -1
    for seed in ev.SEEDS:
        actors = [a + "_" + seed for a in ARMS]
        for case in cases:
            counters = {}
            for actor in actors:
                r = index[actor, case["case"]]
                for field in ("csv", "diag"):
                    check(root / r[field], r[ev.HASHES[field]])
                counters[actor] = signals(root / r["csv"], root / r["diag"], actor[:-3])
            paths = {}
            for arm in ("free", "lock"):
                r = index[arm + "_" + seed, case["case"]]
                check(root / r["pose"], r[ev.HASHES["pose"]])
                paths[arm] = {k: root / r[k] for k in ("csv", "diag", "pose")}
            covered = coverage(counters, seed, first_suppression(**paths))
            count = sum(covered.values())
            if count > highest:
                best = case, actors, counters, seed, covered
                highest = count
            if count == len(covered):
                return best
    require(best is not None, "No primary profiles")
    return best


def collect():
    root = ev.ROOT
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    data = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    cases, index = validate(audit, matrix, data)
    case, actors, counters, seed, covered = decide(root, cases, index)
    scene = matrix["scenes"][case["course"]]
    files = {
        "README.md": README.format(
            width_mm=case["width_mm"],
            offset_mm=case["offset_mm"],
            speed_cm_s=case["speed_cm_s"],
            seed=seed,
            coverage=sum(covered.values()),
        ).encode()
    }

    def put(name, path, digest=None):
        require(
            not path.is_symlink()
            and name not in files
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and ":" not in name
            and "\\" not in name,
            "Bad archive name",
        )
        raw = path.read_bytes()
        if digest:
            require(sha256(raw).hexdigest() == digest, "Input changed " + name)
        files[name] = raw

    for name, digest in plan["sources"].items():
        if name.startswith(
            (
                "cpp_deploy/",
                "tools/pivot_rt/",
                "tools/relay_rt/",
                "tools/cadence_rt/",
                "tools/foresight_rt/",
                "tools/arc_rt/",
                "tools/span_rt/",
            )
        ) and name.endswith((".hpp", ".cpp", ".h", "CMakeLists.txt", "runtime.cmake")):
            put(name, Path(name), digest)
    # CMake also resolves source paths for unbuilt targets at configure time.
    for unit in (
        "src/main_benchmark",
        "src/main_replay",
        "tests/stride_replay",
        "tests/test_realtime_controller",
        "tests/test_sdk2_offline",
        "tests/test_sensor_frontend",
        "tests/test_servo_stress",
    ):
        path = Path("cpp_deploy") / (unit + ".cpp")
        put(path.as_posix(), path)
    put("LICENSE", Path("LICENSE"))
    put("scene.mjb", root / (case["course"] + ".mjb"), scene["sha256"])
    put(
        "meta.txt",
        ev.pv.old.OLD / "relay_s1/meta.txt",
        ev.pv.old.relay.prior.CONTROL_SHA,
    )
    put(
        "policy.onnx",
        Path("runs/g1_relay/models") / ("relay_" + seed) / "perceptive.onnx",
        plan["models"]["relay_" + seed],
    )
    check(ev.prior_stage.REVIEW / "fit.json", plan["fit_sha256"])
    refs = {}
    for actor in actors:
        r = index[actor, case["case"]]
        for k, h in ev.HASHES.items():
            check(root / r[k], r[h])
        drive = ev.read(root / r["drive_file"])
        require(
            drive["profile"] == "nominal"
            and drive["dynamic_clipped"] == 0
            and drive["joint_ticks"] == 29 * r["ticks"]
            and drive["invalid_inputs"] == 0
            and 0 <= drive["peak_output_ratio"] <= 1.000001,
            "Bad drive summary",
        )
        refs[actor] = dict(
            signals=counters[actor],
            sha256={k: r[h] for k, h in ev.HASHES.items()},
            score={
                k: r[k]
                for k in ("passed", "fall", "stop", "ticks", "end_x_m", "max_lateral_m")
            },
        )
    spec = dict(
        case=case["case"],
        actors=actors,
        drive="nominal",
        budget_ms=case["budget_ms"],
        selection="First maximum coverage primary profile in seed-major order. No score or termination selection.",
        coverage=covered,
        arc_sha256=plan["arc_sha256"],
        seed=seed,
        audit=audit,
        reference=refs,
        gaps_m=scene["gaps_m"],
        fit_sha256=plan["fit_sha256"],
        duration_s=case["duration_s"],
        speed_cm_s=case["speed_cm_s"],
        flags=case["flags"],
        native=plan["native"],
        mujoco=plan["mujoco"],
        onnxruntime=plan["ort"],
        outputs=ev.FILES,
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    files["manifest.json"] = (
        json.dumps(spec, sort_keys=True, indent=2) + "\n"
    ).encode()
    files["run_sil.py"] = RUNNER.replace(
        "@@MANIFEST@@", sha256(files["manifest.json"]).hexdigest()
    ).encode()
    compile(files["run_sil.py"], "run_sil.py", "exec")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    return files


def archive(out):
    files = collect()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp) / "experiment.zip"
        with ZipFile(path, "x") as z:
            for name in sorted(files):
                z.writestr(
                    ZipInfo(name),
                    files[name],
                    compress_type=ZIP_DEFLATED,
                    compresslevel=3,
                )
        with ZipFile(path) as z:
            require(
                z.namelist() == sorted(files)
                and all(z.read(k) == files[k] for k in files),
                "ZIP verification failed",
            )
        digest = sha(path)
        if out.exists():
            check(out, digest)
        else:
            path.rename(out)
        out.with_name(out.name + ".sha256").write_bytes(
            f"{digest}  {out.name}\n".encode()
        )
    print(out, out.stat().st_size, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    archive(parser.parse_args().output)
