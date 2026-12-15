"""Exercise the audited Cadence archive contract without requiring original run directories."""

from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from tools import archive_cadence as ar
from tools import eval_cadence as ev


def campaign():
    cases = ev.matrix()
    plan = dict(
        cases=cases,
        arms=list(ev.ARMS),
        seeds=list(ev.SEEDS),
        screen=ev.SCREEN,
        pivot_sha256=ev.HISTORY,
    )
    rows = []
    for a in ev.ACTORS:
        for c in cases:
            outputs = {k: f"{a}/{c['case']}{v}" for k, v in ev.FILES.items()}
            rows.append(dict(c, **outputs, actor=a, ticks=1000))
    data = dict(
        matrix_sha256="matrix", complete=True, actors=list(ev.ACTORS), episodes=rows
    )
    audit = dict(
        native_regenerated=True,
        episodes=492,
        ticks=492000,
        historical_matches=30,
        matrix_sha256="matrix",
    )
    return audit, dict(protocol=plan), data


def test_dynamic_study_and_audit_rejection():
    audit, matrix, data = campaign()
    case, index = ar.validate(audit, matrix, data)
    assert (case["width_mm"], case["offset_mm"], case["speed_cm_s"]) == (242, 36, 81)
    assert case["dynamic"] and not case["timed"]
    assert ar.ACTORS == ("pivot_s1", "stagger_s1", "filtered_s1", "cadence_s1")
    assert len(ev.FILES) == 5 and set(ev.HASHES) == set(ev.FILES)
    for actor in ar.ACTORS:
        assert (
            index[actor, ar.CASE]["drive_file"] == actor + "/" + ar.CASE + ".drive.json"
        )
    for change in (
        dict(native_regenerated=False),
        dict(ticks=0),
        dict(historical_matches=29),
        dict(matrix_sha256="other"),
    ):
        with pytest.raises(ValueError):
            ar.validate(dict(audit, **change), matrix, data)
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, dict(data, complete=False))
    shuffled = [*data["episodes"][:-1], data["episodes"][0]]
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, dict(data, episodes=shuffled))
    index["filtered_s1", ar.CASE]["drive_file"] = "../wrong.drive.json"
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, data)


def test_runner_rejects_manifest_before_build(tmp_path):
    script = tmp_path / "run_sil.py"
    file = tmp_path / "manifest.json"
    script.write_text(
        ar.RUNNER.replace("@@MANIFEST@@", sha256(b"{}").hexdigest()), encoding="utf-8"
    )
    file.write_text("changed", encoding="ascii")
    p = subprocess.run(
        [sys.executable, "-B", script],
        check=False,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert p.returncode != 0 and "Missing or modified file" in p.stderr


def test_independent_scoring_and_csv_integrity(tmp_path):
    script = tmp_path / "run_sil.py"
    namespace = dict(__name__="archive_probe", __file__=str(script))
    exec(compile(ar.RUNNER, str(script), "exec"), namespace)
    spec = dict(duration_s=7, speed_cm_s=81, gaps_m=[[1.136, 1.378], [2.778, 3.06]])
    header = "t,x,y,vx_heading,trailing_ankle_x,survived,stop,left_wall,right_wall"
    rows = [
        f"{i / 500},{i * 0.81 / 500},0,.81,{i * 0.81 / 500 - 0.1},1,0,0,0"
        for i in range(1, 3501)
    ]
    path = Path(tmp_path) / "trace.csv"

    def score():
        path.write_text("\n".join([header, *rows]) + "\n", encoding="ascii")
        return namespace["score"](path, spec)

    assert score()["passed"]
    rows[2000] = "4.002,3.24,.26,.81,3.1,1,0,1,0"
    outcome = score()
    assert not outcome["passed"] and outcome["wall_ms"] == 2
    rows[2000] = "4.002,3.24,nan,.81,3.1,1,0,1,0"
    with pytest.raises(ValueError, match="sample"):
        score()
