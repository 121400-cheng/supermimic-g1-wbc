"""Cross-check the controller's pelvis-relative capsule kinematics against MuJoCo FK."""

from pathlib import Path
import subprocess
import tempfile
import numpy as np
from tools import foresight_toe as toe
from tools.step_data import sha, check
from tools.train_step import write_json
from tools.servo_stress import require
from tools.eval_foresight import read, ROOT

PROBE = r"""
#include "swing.hpp"
#include <iostream>
#include <iomanip>
int main(){
    std::cout<<std::setprecision(17);
    int side;
    arc::Vec up;
    while(std::cin>>side>>up.x>>up.y>>up.z) {
        std::array<double,6> q;
        for(auto& x:q) if(!(std::cin>>x)) return 1;
        const auto foot=arc::geometry(q,side,up);
        std::cout<<foot.toe<<' '<<foot.sole;
        for(auto& v:foot.jac) std::cout<<' '<<v.dot(up);
        std::cout<<'\n';
    }
}
"""


def run():
    import mujoco as mj

    doc = read(ROOT / "summary.json")
    check(ROOT / "matrix.json", doc["matrix_sha256"])
    spec = read(ROOT / "matrix.json")
    seq = []
    expected = []
    for r in doc["episodes"]:
        if r["actor"] not in ("relay_s1", "relay_s2") or r["group"] != "primary":
            continue
        path = ROOT / (r["course"] + ".mjb")
        check(path, spec["scenes"][r["course"]]["sha256"])
        model = mj.MjModel.from_binary_path(str(path))
        data = mj.MjData(model)
        check(ROOT / r["pose"], r["pose_sha256"])
        poses = np.fromfile(ROOT / r["pose"], dtype="<f8").reshape(-1, 37)
        for side in (0, 1):
            ids = toe.geometry(model, side)
            for i in np.linspace(0, len(poses) - 1, 50, dtype=int):
                pose = poses[i]
                pos = toe.heights(model, data, ids, pose)[:2] / 1000 - pose[3]
                up = data.body("robot/pelvis").xmat.reshape(3, 3)[2].copy()
                j = 8 + 6 * side
                seq.append([side, *up, *pose[j : j + 6]])
                gradient = []
                for axis in (0, 3, 4):
                    dz = []
                    for eps in (1e-6, -1e-6):
                        temp = pose.copy()
                        temp[j + axis] += eps
                        dz.append(toe.heights(model, data, ids, temp)[0])
                    gradient.append((dz[0] - dz[1]) / 0.002)
                expected.append([*pos, *gradient])
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "geometry.cpp"
        bin = src.with_suffix("")
        src.write_text(PROBE, encoding="utf8")
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Werror",
                "-Itools/arc_rt",
                "-Icpp_deploy/include",
                src,
                "-o",
                bin,
            ],
            check=True,
        )
        stream = "".join(" ".join(map(str, r)) + "\n" for r in seq)
        result = subprocess.run(
            [bin], input=stream, text=True, capture_output=True, check=True
        )
    actual = np.fromstring(result.stdout, sep=" ").reshape(-1, 5)
    error = np.abs(actual - np.asarray(expected))
    require(error.shape == (1000, 5), "Missing geometry")
    print("geometry", error.max(axis=0))
    require(
        np.max(error[:, :2]) < 1e-7 and np.max(error[:, 2:]) < 1e-6,
        "Unexpected kinematic error",
    )
    write_json(
        Path("review/g1-arc/geometry.json"),
        dict(
            n=len(seq),
            max_abs_height_m=error[:, :2].max(axis=0).tolist(),
            max_abs_jacobian_m_rad=error[:, 2:].max(axis=0).tolist(),
            summary_sha256=sha(ROOT / "summary.json"),
            header_sha256=sha(Path("tools/arc_rt/swing.hpp")),
            script_sha256=sha(Path(__file__)),
            scope="50 uniform poses per leg, two Relay seeds, five historical primary routes. Forward endpoint and sole minimum w.r.t. pelvis, central differences at 1e-6 rad.",
        ),
    )


if __name__ == "__main__":
    run()
