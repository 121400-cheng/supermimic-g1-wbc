"""Time and check the frozen C++20 stream against the original decision masks."""

import argparse
from ctypes import CDLL, c_double, c_int
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np
from tools import confluence_contact as cf, confluence_contact_model as cm
from tools import confluence_contact_stream as py
from tools import pulse_contact as pc, bridge_contact as bc, pulse_contact_data as raw
from tools.pulse_contact_data import check

SOURCE = Path("tools/confluence_contact_kernel.cpp")
OUT = cm.OUT.with_name("contact-native.json")
FLAGS = [
    "-std=c++20",
    "-O3",
    "-ffp-contract=off",
    "-shared",
    "-fPIC",
    "-Wall",
    "-Wextra",
    "-Werror",
]


def compile_kernel(folder):
    dest = Path(folder) / "confluence.so"
    subprocess.run(
        ["g++", *FLAGS, str(SOURCE), "-o", str(dest)], check=True, timeout=90
    )
    fn = CDLL(str(dest)).step

    def arg(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))

    dbl = arg(np.float64)
    i = arg(np.int32)
    fn.argtypes = [
        c_int,
        dbl,
        dbl,
        c_int,
        c_double,
        arg(np.float32),
        dbl,
        dbl,
        dbl,
        dbl,
        i,
        i,
        i,
    ]
    fn.restype = c_int
    return fn


class Kernel:
    def __init__(self, fn, prior, models, policy):
        check(policy["choice"] == "blend", "Kernel supports the fixed blend only")
        self.fn = fn
        self.scales = np.r_[pc.SCALE, bc.bm.CENTER, bc.bm.RECENTER, bc.bm.SCALE].astype(
            float
        )
        self.bank = np.ascontiguousarray(
            np.column_stack([prior.x, prior.prior, prior.bank["mode"][..., 3]]), float
        )
        self.h = prior.h
        self.pack = np.concatenate(
            [
                np.asarray(piece, np.float32).ravel()
                for model in models
                for layer in model
                for piece in layer
            ]
        )
        self.cut = np.array(
            [
                *policy["blend"]["cut"],
                policy["blend_warning"]["selected"],
                policy["blend_near"]["selected"],
            ],
            float,
        )
        check(
            self.scales.shape == (60,)
            and self.bank.shape[1] == 118
            and self.cut.shape == (5,)
            and self.pack.shape == (2 * (48 * 62 + 24 * 49 + 6 * 25),)
            and all(
                np.isfinite(t).all()
                for t in (self.scales, self.bank, self.cut, self.pack)
            ),
            "Invalid compiled inputs",
        )


class Window:
    def __init__(self, fn, x, tick):
        self.fn = fn
        self.x = np.array(x, float, order="C", copy=True)
        check(
            self.x.shape == (17,)
            and np.isfinite(self.x).all()
            and 0 < self.x[0] <= 200
            and 0 <= self.x[1] <= 1
            and isinstance(tick, int)
            and tick >= 0,
            "Launch",
        )
        self.start = tick
        self.z = np.empty((96, 13))
        self.prior = np.empty(100)
        self.issue = np.full(100, -1, np.int32)
        self.warning = np.full(100, -1, np.int32)
        self.review = np.full(100, -1, np.int32)
        self.next = tick

    def push(self, tick, z):
        check(self.next is not None, "Discard untrusted window")
        expected, self.next = self.next, None
        t = tick - self.start
        check(
            isinstance(tick, int)
            and tick == expected
            and 0 <= t <= 95
            and z.shape == (13,)
            and np.isfinite(z).all(),
            "Diagnostic prefix",
        )
        self.z[t] = z
        m = self.fn
        check(
            m.fn(
                t,
                m.scales,
                m.bank,
                len(m.bank),
                m.h,
                m.pack,
                self.x,
                self.z,
                self.prior,
                m.cut,
                self.issue,
                self.warning,
                self.review,
            )
            == 0,
            "Kernel output",
        )
        self.next = tick + 1


def sources():
    return {
        p.as_posix(): raw.digest(p)
        for p in (
            SOURCE,
            Path("tools/confluence_contact_native.py"),
            cf.MASKS,
            cm.OUT,
            py.OUT,
        )
    }


def bench():
    lib = pc.Library(*pc.take(bc.data.read("pact", True)[:3], cm.N))
    payload = cf.get(cf.MASKS)
    check(
        payload["replay_sha256"][cf.reserve.CACHE.name] == raw.digest(cf.reserve.CACHE),
        "Changed holdout",
    )
    rows, x, z, _, _ = cf.from_cache(cf.reserve.CACHE, cf.SECOND, cf.reserve)
    model = cm.load()
    targets = cf.cs.decode(payload["windows"]["reserve"])
    agree, when = cf.cs.forecasts(targets, model["choice"])["selected"]
    launch, rolling = [], []
    with tempfile.TemporaryDirectory() as tmp:
        kernel = Kernel(compile_kernel(tmp), lib, bc.load()["weights"]["bus"], model)
        for i, r in enumerate(rows):
            start = perf_counter_ns()
            window = Window(kernel, x[i], r["t"])
            for k in range(96):
                begin = start if not k else perf_counter_ns()
                window.push(r["t"] + k, z[i, k])
                (rolling if k else launch).append(perf_counter_ns() - begin)
            check(
                np.array_equal(window.issue, np.where(agree[i], when[i], -1))
                and np.array_equal(window.warning, targets["warning"][i])
                and np.array_equal(window.review, targets["near"][i]),
                "C++ decision drift",
            )
    result = dict(
        sources=sources(),
        flags=FLAGS,
        shadow_only=True,
        launch=py.timings(launch),
        rolling=py.timings(rolling),
        targets=len(rows) * 100,
    )
    OUT.write_bytes(cf.dump(result))


def verify():
    doc = cf.get(OUT)
    check(
        doc["sources"] == sources()
        and doc["flags"] == FLAGS
        and doc["shadow_only"]
        and doc["targets"] == 4600,
        "Native evidence",
    )
    baseline = py.verify()
    for k in ("launch", "rolling"):
        a = doc[k]
        check(
            a["n"] == baseline[k]["n"]
            and 0 < a["median_us"] <= a["p99_us"] <= a["max_us"]
            and 0 <= a["over_2ms"] <= a["n"],
            "Native timing",
        )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    if not p.parse_args().verify:
        bench()
    result = verify()
    print(OUT, result["launch"], result["rolling"])
