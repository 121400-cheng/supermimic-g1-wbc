"""Portable review invariants, exercised entirely in temporary directories."""

import csv
import json
from zipfile import ZipFile

import pytest

from tools import horizon_review as ui


def records():
    rows = []
    for split, base in (("regression", 170), ("holdout", 200)):
        for i, scene in enumerate(["gap"] * 5 + ["stairs"] * 2 + ["flat"]):
            course = f"gap{base+i}_offset-1" if scene == "gap" else f"{scene}{i}_{split}"
            for profile in ("clean", "combined", "noise"):
                if split == "regression" and profile == "noise":
                    continue
                for arm in ui.ARMS:
                    for seed in ("s1", "s2"):
                        passed = (i % 2 == 0) != (arm == "horizon")
                        rows.append(dict(actor=f"{arm}_{seed}", course=course, split=split, scene=scene,
                                         case=f"{course}_v80_{profile}", profile=profile, ticks="3500",
                                         passed=str(passed), clean_pass=str(passed), wall="False", pit="False",
                                         fall=str(not passed), stop="False", end_x_m="3.25",
                                         wall_ms="0" if scene == "gap" else ""))
    return rows


def test_pairs_and_factor_order():
    rows = records()
    data = ui.panel(rows)
    assert data["arms"] == ("lead", "mpc", "resid", "dynmpc", "risk", "riskmpc", "riskresid", "horizon", "base")
    for mode, n in (("primary", 20), ("noise", 10), ("regression", 20)):
        selected = [t for t in data["trials"] if t["mode"] == mode and t["scene"] == "gap"]
        assert len(selected) == n
        assert sum(t["scores"]["horizon"]["passed"] for t in selected) == n * 2 // 5
    for changed in (rows[:-1], rows + [rows[0]], [dict(rows[0], passed="yes"), *rows[1:]],
                    [dict(rows[0], wall="True"), *rows[1:]], [dict(rows[0], end_x_m="nan"), *rows[1:]]):
        with pytest.raises(ValueError):
            ui.panel(changed)


def prepare(root):
    root.mkdir()
    rows = records()
    with (root / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    study = dict(summary_sha256="e" * 64)
    proof = dict(**study, episodes=len(rows), native_regenerated=True, ticks=len(rows) * 3500)
    (root / "comparison.gif").write_bytes(b"fixture")
    demo = dict(**study, files={"comparison.gif": ui.digest(root / "comparison.gif")})
    factors = {arm: list(map(int, f"{i:03b}")) for i, arm in enumerate(ui.ARMS[:-1])}
    for key, doc in {"summary": dict(audit=proof, factors=factors), "replay": study, "demo": demo,
                     "residual": {}, "uncertainty": {}, "impulse": {}}.items():
        (root / (key + ".json")).write_text(json.dumps(doc), encoding="utf-8")
    decision = dict(promote=False, further_validation=[], sha256={name: ui.digest(root / name) for name in ui.REQUIRED})
    (root / "decision.json").write_text(json.dumps(decision), encoding="utf-8")
    (root / "extra.csv").write_text("test\n")


def test_offline_archive_and_damage_detection(tmp_path):
    root, target = tmp_path / "review", tmp_path / "review.zip"
    prepare(root)
    ui.package(root, target)
    digest = ui.digest(target)
    ui.package(root, target)
    assert digest == ui.digest(target) == target.with_suffix(".zip.sha256").read_text().split()[0]
    with ZipFile(target) as archive:
        assert set(archive.namelist()) == set(ui.evidence(root)) | {"index.html"}
        page = archive.read("index.html")
        assert page == ui.render(ui.payload(root), ui.evidence(root))
        assert b"@@DATA@@" not in page and b"@@LINKS@@" not in page and b"extra.csv" in page
        assert b"<script src=" not in page and b"fetch(" not in page
    for name in ("comparison.gif", "scores.csv"):
        old = (root / name).read_bytes()
        (root / name).write_bytes(b"changed")
        with pytest.raises(ValueError):
            ui.package(root, target)
        (root / name).write_bytes(old)
        assert ui.digest(target) == digest
