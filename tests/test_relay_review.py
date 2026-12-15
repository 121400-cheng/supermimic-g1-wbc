"""Exercise the Relay viewer and archive against synthetic outcomes only."""
import csv
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from tools import relay_review as ui


def records():
    rows = []
    for i, spec in enumerate(ui.cases()):
        for j, actor in enumerate(ui.ARMS):
            for k, seed in enumerate(ui.SEEDS):
                passed = (i+2*j+k) % 5 != 0
                gap = spec["scene"] == "gap"
                wall = gap and (i+j+2*k) % 4 == 0
                saturated = (j+3*i+k) % 7
                rows.append(dict(spec, actor=actor+"_"+seed, passed=str(passed), fall=str(not passed),
                                 stop="False", wall=str(wall), pit="False", clean_pass=str(passed and not wall),
                                 ticks="3500", end_x_m="3.5", wall_ms=str(6*int(wall)) if gap else "",
                                 peak_torque_request_over_limit=str(.96+.04*saturated),
                                 saturated_joint_fraction=str(saturated*20/(3500*29))))
    return rows


def prepare(folder):
    folder.mkdir()
    rows = records()
    with (folder/"scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    proof = dict(summary_sha256="b"*64, native_regenerated=True, ticks=len(rows)*3500, episodes=len(rows))
    data = dict(audit=proof, scores_sha256=sha256((folder/"scores.csv").read_bytes()).hexdigest(), promote=False)
    (folder/"summary.json").write_text(json.dumps(data), encoding="utf-8")
    (folder/"contact.json").write_text("{}")
    (folder/"other.csv").write_text("x")
    (folder/"notes.md").write_text("not packaged")


def test_primary_noise_and_regression():
    rows = records()
    panel = ui.panel(rows)
    assert len(panel["trials"]) == 48
    for mode, n in (("primary", 20), ("noise", 10), ("regression", 6)):
        group = [t for t in panel["trials"] if t["mode"] == mode and t["scene"] == "gap"]
        assert len(group) == n and all(set(r["scores"]) == set(ui.ARMS) for r in group)
    for changed in (rows[:-1], rows+[rows[0]], [dict(rows[0], actor="switch_s3"), *rows[1:]],
                    [dict(rows[0], profile="noise"), *rows[1:]], [dict(rows[0], passed="yes"), *rows[1:]],
                    [dict(rows[0], saturated_joint_fraction="1.1"), *rows[1:]],
                    [dict(rows[0], peak_torque_request_over_limit="nan"), *rows[1:]]):
        with pytest.raises(ValueError):
            ui.panel(changed)


def test_archive_is_reproducible_and_rejects_stale_scores(tmp_path):
    folder, target = tmp_path/"review", tmp_path/"release"/"relay.zip"
    prepare(folder)
    ui.package(folder, target)
    original = target.read_bytes()
    ui.package(folder, target)
    assert original == target.read_bytes()
    assert sha256(original).hexdigest() == target.with_suffix(".zip.sha256").read_text().split()[0]
    with ZipFile(target) as z:
        assert set(z.namelist()) == {"contact.json", "other.csv", "scores.csv", "summary.json", "index.html"}
        page = z.read("index.html")
        assert page == (folder/"index.html").read_bytes()
        assert all(tag not in page for tag in (b"@@DATA@@", b"@@GIF@@", b"@@LINKS@@", b"fetch(", b"<script src="))
        assert b"other.csv" in page and b"contact.json" in page and b'"trials"' in page
    (folder/"example & test.gif").write_bytes(b"fixture")
    ui.package(folder, target)
    assert b"example%20%26%20test.gif" in (folder/"index.html").read_bytes()
    archived = target.read_bytes()
    (folder/"scores.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="score table"):
        ui.package(folder, target)
    assert target.read_bytes() == archived


def test_unsuitable_summary_cannot_be_packaged(tmp_path):
    folder = tmp_path/"review"
    prepare(folder)
    files = {k: (folder/k).read_bytes() for k in ui.evidence(folder)}
    baseline = json.loads(files["summary.json"])
    for audit in (dict(episodes=287), dict(native_regenerated=False), dict(ticks=42)):
        changed = dict(baseline, audit=dict(baseline["audit"], **audit))
        with pytest.raises(ValueError):
            ui.payload({**files, "summary.json": json.dumps(changed)})
    with pytest.raises(ValueError):
        ui.payload({**files, "summary.json": json.dumps(dict(baseline, promote=True))})
