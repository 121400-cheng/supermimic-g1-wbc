"""Validate Span's body-frame capsule sections against independent MuJoCo geometry."""

from pathlib import Path
import subprocess
import tempfile
import numpy as np

from tools import arc_edge, foresight_toe
from tools import eval_span as ev
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

PROBE = r"""
#include "planner.hpp"
#include <iostream>
#include <iomanip>
int main(){
 std::cout<<std::setprecision(17);
 int side;
 arc::Vec up{};
 while(std::cin>>side>>up.x>>up.y>>up.z){
   std::array<double,6> q{};
   for(auto& v:q) if(!(std::cin>>v))return 1;
   double at;
   if(!(std::cin>>at))return 2;
   double norm=std::hypot(up.y,up.z);
   arc::Vec forward=arc::Vec{0,up.z/norm,-up.y/norm}.cross(up);
   auto cut=span::slice(span::Sole(q,side),up,forward,at);
   std::cout<<cut.capsule<<" "<<cut.z<<"\n";
 }
}
"""


def run():
    import mujoco as mj

    base = ev.prior_stage.ROOT
    check(base / "summary.json", ev.PRIOR)
    data = ev.read(base / "summary.json")
    check(base / "matrix.json", data["matrix_sha256"])
    scenes = ev.read(base / "matrix.json")["scenes"]
    stream = []
    expected = []
    for r in data["episodes"]:
        if r["group"] != "primary" or not r["actor"].startswith("relay_"):
            continue
        scene = base / (r["course"] + ".mjb")
        check(scene, scenes[r["course"]]["sha256"])
        model = mj.MjModel.from_binary_path(str(scene))
        d = mj.MjData(model)
        check(base / r["pose"], r["pose_sha256"])
        poses = np.fromfile(base / r["pose"], dtype="<f8").reshape(-1, 37)
        for side in (0, 1):
            ids = foresight_toe.geometry(model, side)
            for pose in poses[np.linspace(0, len(poses) - 1, 50, dtype=int)]:
                arc_edge.setup(model, d, pose)
                pelvis = d.body("robot/pelvis")
                rot = pelvis.xmat.reshape(3, 3)
                up = rot[2]
                fw = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
                rear, front, radius, _, _ = arc_edge.segments(model, d, ids)

                def local(a):
                    v = a - pelvis.xpos
                    return np.column_stack([v[:, :2] @ fw, np.zeros(len(v)), v[:, 2]])

                a, b = local(rear), local(front)
                left = min(a[:, 0].min(), b[:, 0].min()) - 0.010
                right = max(a[:, 0].max(), b[:, 0].max()) + 0.010
                for u in (-0.08, 0.02, 0.17, 0.33, 0.52, 0.72, 0.88, 0.98, 1.08):
                    at = left + (right - left) * u
                    z = [
                        arc_edge.vertical(x, y, w, at)
                        for x, y, w in zip(a, b, radius, strict=True)
                    ]
                    expected.append(min((v for v in z if v is not None), default=1.0))
                    j = 8 + 6 * side
                    stream.append(" ".join(map(str, [side, *up, *pose[j : j + 6], at])))
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "probe.cpp"
        src.write_text(PROBE)
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Werror",
                "-Itools/span_rt",
                "-Icpp_deploy/include",
                src,
                "-o",
                src.with_suffix(""),
            ],
            check=True,
        )
        out = subprocess.run(
            [src.with_suffix("")],
            input="\n".join(stream) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
    idx, z = np.fromstring(out.stdout, sep=" ").reshape(-1, 2).T
    errors = np.abs(z - np.array(expected))
    require(
        len(errors) == 9000
        and np.array_equal(idx < 0, np.array(expected) == 1.0)
        and errors.max() < 1e-7,
        "Slice mismatch",
    )
    report = dict(
        summary_sha256=ev.PRIOR,
        header_sha256=sha(Path("tools/span_rt/planner.hpp")),
        source_sha256=sha(Path(__file__)),
        reference_sha256=sha(Path(arc_edge.__file__)),
        poses=1000,
        planes=len(expected),
        empty=int(sum(idx < 0)),
        max_abs_m=float(errors.max()),
        scope="Prior Arc primary poses, 50 samples per leg, scene and policy seed. Nine heading-frame planes per pose with two negative controls. Independent MuJoCo FK. Does not validate scan or motion prediction.",
    )
    write_json(ev.REVIEW / "geometry.json", report)
    print(report)


if __name__ == "__main__":
    run()
