"""Historical event clocks and a fixed scope for the two missing kinematic traces."""

import csv
import io
from pathlib import Path
from tools.bridge_review import digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_wall import plan as wall, review as old

OUT = wall.OUT.parent / "timing"
HERE = Path(__file__).resolve().parent
BATCHES = ("267", "262")
ARMS = ("hwatch", "hexpire", "hlegoff", "hwaistoff")


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf8")


def save_table(path, rows):
    data = csv_bytes(rows)
    if path.exists():
        require(data == path.read_bytes(), "Existing table differs")
    else:
        with path.open("xb") as f:
            f.write(data)


def clocks(batch, arm, row):
    accepted = []
    for t, e in zip(row["posts"], row["events"], strict=True):
        require(e["age"] == 2 * (e["tick"] - t), "Readback")
        if e["reason"] == 0:
            accepted.append((2 * t, 2 * e["tick"]))
    require(
        [v for _, v in accepted] == [2 * t for t in row["admissions"]], "Admissions"
    )
    first = row["first"]
    rx = row["rx"]
    return dict(
        width=batch,
        arm=arm,
        rx_write_ms=2 * rx[0][0] if rx else None,
        first_used_source_ms=2 * rx[0][1] if rx else None,
        first_pose_change_ms=row["pose_change_ms"]["hwatch"],
        request2_ms=2 * row["posts"][1],
        read2_reason=row["events"][1]["reason"],
        post_for_admit2_ms=accepted[1][0] if len(accepted) > 1 else None,
        admit2_ms=accepted[1][1] if len(accepted) > 1 else None,
        wall_ms=2 * (first["tick"] + 1) if first else None,
        side=("L", "R")[first["side"]] if first else None,
        passed=row["passed"],
        clean=row["clean_pass"],
        fall=row["fall"],
    )


def design():
    summary, _ = old.report()
    require(summary == raw(wall.OUT / "summary.json"), "Parent review changed")
    events = []
    groups = {}
    for b in wall.CASES:
        saved = raw(wall.OUT / (b + ".json"))
        rows = saved["rows"]
        times = {a: clocks(b, a, rows[a]) for a in ARMS}
        events.extend(times.values())
        if b not in BATCHES:
            require(
                all(v["admit2_ms"] is None for v in times.values()), "Omitted admission"
            )
            continue
        rx = times["hexpire"]["rx_write_ms"]
        end = max(v["wall_ms"] or 0 for v in times.values())
        require(
            all(v["admit2_ms"] and v["admit2_ms"] > rx for v in times.values())
            and all(r["ticks"] * 2 >= end + 10 for r in rows.values()),
            "Missing matched leg",
        )
        groups[b] = dict(
            events=times,
            from_ms=rx - 20,
            to_ms=end + 10,
            x_m=saved["scene"]["gaps_m"][1][1],
        )
    return dict(
        parent=digest(wall.OUT / "summary.json"),
        plan=digest(Path(__file__)),
        native=raw(wall.OUT / "build.json")["native"],
        groups=groups,
        trace="Sample every 2 ms at the same physical time for each arm vs hwatch. State T is pose[T/2], after the previous step. Write and admit events occur before the step. Wall is a post-step force label.",
        geometry="Rear extent of all seven collision capsules minus far lip x in mm, positive beyond lip. Toe elevation in degrees, positive nose up. Report both feet. Retain foot heading for interpretation.",
        support="L/R loaded if current >60 N and >=5 of trailing 7 samples >60 N. Compare joint mask and individual sides.",
        onset="First absolute difference above numerical tolerance, and first 3 consecutive samples above threshold (4 ms span). Phase mismatch 1 and 3 samples. Report onset time, not detection time. Stop onset search before either first collision.",
        thresholds=dict(x=[1e-7, 0.5, 1.0, 2.0], pitch=[1e-8, 0.05, 0.1, 0.2]),
        scope="Two historical paired panels only. 271 has no second accepted plan. No causal inference from ordering or threshold crossing. No controller change.",
    ), events


def locked():
    spec, events = design()
    require(
        raw(OUT / "protocol.json") == spec
        and (OUT / "events.csv").read_bytes() == csv_bytes(events),
        "Timeline changed",
    )
    return spec


if __name__ == "__main__":
    spec, events = design()
    save_once(OUT / "protocol.json", spec)
    save_table(OUT / "events.csv", events)
    print(len(events), list(spec["groups"]), digest(OUT / "protocol.json"))
