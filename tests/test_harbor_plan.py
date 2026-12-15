"""Causal control, archive integrity and adverse regression on CPU."""

import csv
import io
import json
import shutil
import subprocess

import numpy as np
import pytest
from tools import harbor_risk as risk, harbor_review as review
from tools import confluence_review as cr


def test_audit_and_regressions():
    data = review.exports()
    for name, content in data.items():
        assert (risk.OUT / name).read_bytes() == content
    rows = list(csv.DictReader(io.StringIO(data["plan-scores.csv"].decode())))
    assert len(rows) == len({p["key"] for p in rows}) == 269
    scores = json.loads(data["plan-summary.json"])
    assert not scores["deployment"]
    rest = scores["rest"]["actions"]
    assert len(rest["guard"]["new_fall"]) == 2
    for name in review.COHORTS:
        choices = scores[name]["actions"]
        assert (
            choices["risk"]["changed"]
            <= choices["robust"]["changed"]
            <= choices["guard"]["changed"]
        )


def test_leave_route_out_and_ignored_future():
    archive = risk.development()
    key = "gap246_offset99_v82_jitter/s1"
    ref, row, tag = archive[key]
    first = risk.fit(archive)
    second = risk.fit(
        {**archive, key: (ref, dict(row, window_rmse=row["window_rmse"] + 9), tag)}
    )

    def omitted(model):
        return next(f for f in model["folds"] if f["omit"] == key.split("_v")[0])

    # Held-out residual can change. Fitted slopes, intercept and feature scales cannot.
    assert omitted(first)["weights"] == omitted(second)["weights"]
    assert first["folds"] != second["folds"]
    before = risk.assess(row, first)
    row["case"] = "unknown"
    row["passed"] = not row["passed"]
    row.pop("post", None)
    row["preview"].update(cfLead=999, cfSignature=0)
    row["requests"][0]["drop"] = 99
    assert before == risk.assess(row, first)
    row["preview"]["alternatevalid"] = 0
    assert risk.assess(row, first) == ("inactive", None, None)


def test_early_rejection_never_counts_as_an_admission():
    r = next(
        row
        for row in risk.read("forced")["rows"]
        if any(e["age"] < 6 for e in row["events"])
    )
    review.verify_trace(r, "cfzero")
    e = next(e for e in r["events"] if e["age"] < 6)
    e["reason"] = 0
    with pytest.raises(ValueError, match="early cancellation"):
        review.verify_trace(r, "cfzero")


def test_cpp_python_decisions_and_invalid_inputs(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Requires C++20 compiler")
    program = tmp_path / "check"
    code = r"""
#include "tools/harbor_plan/risk.hpp"
#include <iostream>
#include <iomanip>
using namespace harbor;
void read(Projection& p) {
    p.valid=true;
    std::cin>>p.support>>p.duty>>p.tilt>>p.height>>p.edge>>p.rise;
    for(auto& t:p.trial)
        std::cin>>t.clearance>>t.rms>>t.capture>>t.wrench>>t.work>>t.peak>>t.delta;
}
int main() {
    bridge::Estimate e;
    while(std::cin>>e.lo>>e.hi>>e.holds>>e.recent>>e.last) {
        Projection a,b; read(a);read(b);
        if(!std::cin) return 2;
        std::cout<<std::setprecision(15)<<gain(a,b)<<' '<<upper(a,b,e)<<' '<<admit(a,b,e)<<'\n';
        auto bad=e;bad.recent=5;
        if(admit(a,b,bad))return 3;
        b.trial[2].peak=std::numeric_limits<double>::quiet_NaN();
        if(admit(a,b,e))return 4;
    }
}
"""
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-I",
            str(risk.br.ROOT),
            "-x",
            "c++",
            "-",
            "-o",
            str(program),
        ],
        text=True,
        input=code,
        check=True,
    )
    model = risk.read("model")
    lines = []
    wanted = []
    for part in ("replay", "risk"):
        for r in risk.read(part)["rows"]:
            d = r.get("preview")
            if not risk.active(d):
                continue
            cols = list(r["requests"][0]["ack"])
            for p in ("reference", "alternate"):
                cols.extend(
                    d[p + name] for name in "support duty tilt height edge rise".split()
                )
                for j in range(3):
                    cols.extend(d[p + str(j) + name] for name in cr.SCENARIOS)
            lines.append(" ".join(map(str, cols)))
            why, score, bound = risk.assess(r, model)
            wanted.append([score, bound, int(why == "switch")])
    assert len(lines) > 150
    out = subprocess.run(
        [str(program)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    np.testing.assert_allclose(
        np.loadtxt(io.StringIO(out.stdout)), wanted, rtol=1e-9, atol=1e-9
    )
