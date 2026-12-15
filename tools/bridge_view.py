"""Generate a self-contained Bridge load replay. No raw campaign files required."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
REPORT = ROOT / "review/g1-bridge"
CENTRE = "gap246_offset99_v82_jitter"
TEMPLATE = HERE.with_suffix(".html")
LABELS = {
    "pulse": "Pulse",
    "brtrim": "brtrim · 缩短提前量",
    "defer": "defer · 仅等待",
    "brgate": "brgate · 突发时关反馈",
    "brcap": "brcap · 限制总延迟",
    "brdrive": "brdrive · 更换收发器",
    "brmix": "brmix · 按抖动换收发器",
    "bridge": "bridge · 提前量与反馈联调",
}
MODELS = {
    "pulse": "Pulse · 规划时",
    "bus_0": "总线 · 规划时",
    "bus_2": "总线 · 2 ms",
    "bus_10": "总线 · 10 ms",
    "bus_20": "总线 · 20 ms",
    "instrument_10": "附加载荷 · 10 ms",
    "instrument_20": "附加载荷 · 20 ms",
}


def require(cond, message):
    if not cond:
        raise ValueError(message)


def focus(doc):
    plan = doc["protocol"]
    require(
        plan["suite"] == "repeat" and set(plan["arms"]) == set(LABELS),
        "Unexpected replay suite",
    )
    key = [r for r in plan["cases"] if r["case"] == CENTRE]
    require(
        len(key) == 1
        and key[0]["group"] == "jitter"
        and key[0]["course"] == "gap246_offset99",
        "Wrong route",
    )
    arms = {}
    for r in doc["rows"]:
        if r["case"] != CENTRE or not r["actor"].endswith("_s1"):
            continue
        arm = r["actor"][:-3]
        require(arm in LABELS and arm not in arms, "Duplicate or unexpected arm")
        series = r["series"]
        require(
            len(series) == len(range(800, min(2251, r["ticks"]), 5))
            and len(series) > 1,
            "Wrong sample count",
        )
        require(
            all(
                len(s) == 6 and all(isfinite(v) for v in s) and min(s[2:4]) >= 0
                for s in series
            ),
            "Invalid trajectory",
        )
        require(
            r["plans"] == len(r["windows"]) and len(r["delta_ms"]) == 6,
            "Window mismatch",
        )
        require(
            all(
                0 <= w["tick"] < r["ticks"]
                and w["side"] in (0, 1)
                and w["n"] == min(200, r["ticks"] - w["tick"])
                and (
                    w["support_only_ms"] is None
                    or 0 < w["support_only_ms"] <= 2 * (w["n"] - 4)
                )
                for w in r["windows"]
            ),
            "Transfer clock",
        )
        arms[arm] = {
            k: r[k]
            for k in (
                "series",
                "windows",
                "passed",
                "fall",
                "clean_pass",
                "stop",
                "ticks",
                "wall_ms",
                "delta_ms",
                "above950",
                "end_x_m",
                "requests",
            )
        }
    require(
        set(arms) == set(LABELS) and all(t is None for t in arms["pulse"]["delta_ms"]),
        "Missing control",
    )
    return arms


def payload(path=REPORT):
    files = {}

    def read(name):
        b = (path / name).read_bytes()
        files[name] = sha256(b).hexdigest()
        return json.loads(b)

    records = focus(read("repeat.json"))
    contact = read("contact.json")
    require(
        contact["shadow_only"] and not contact["promote"], "Unexpected contact scope"
    )
    panels = {}
    transfer = read("transfer.json")
    require(
        transfer["shadow_only"] and transfer["model"] == contact["model_sha256"],
        "Unmatched fresh replay",
    )
    contact["transfer"] = transfer["metrics"]["all"]
    for key in ("new", "regression", "transfer"):
        parts = {
            name + "_" + band: contact[key][name + "_" + band]
            for name in MODELS
            if name != "bus_0" or key != "transfer"
            for band in ("fixed", "strict", "warning")
        }
        a = parts["pulse_fixed"]
        require(
            all(
                r["plans"] == a["plans"]
                and r["ticks"]["hits"] + r["ticks"]["misses"] == a["positive_ticks"]
                for r in parts.values()
            ),
            "Unpaired score",
        )
        panels[key] = parts
    return dict(
        arms=records, labels=LABELS, contact=panels, models=MODELS, hashes=files
    )


def render(path=REPORT):
    source = TEMPLATE.read_text(encoding="utf8")
    require(source.count("__BRIDGE_DATA__") == 1, "Template injection")
    content = json.dumps(
        payload(path), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return source.replace("__BRIDGE_DATA__", content.replace("<", "\\u003c")).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    out = REPORT / "index.html"
    content = render()
    if p.parse_args().verify:
        require(out.read_bytes() == content, "Stale Bridge replay")
    else:
        out.write_bytes(content)
    print(out.name, len(content), sha256(content).hexdigest())


if __name__ == "__main__":
    main()
