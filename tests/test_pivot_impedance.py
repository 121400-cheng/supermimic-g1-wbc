"""Exercise the native 500 Hz contact impedance controller without ONNX or MuJoCo."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("g++") or sys.platform != "linux", reason="Requires Linux C++20")
def test_contact_impedance_and_receiving_pd(tmp_path):
    exe = tmp_path / "pivot_impedance"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-ffp-contract=off",
            "-O2",
            "-I",
            ROOT / "cpp_deploy/include",
            ROOT / "tools/pivot_rt/impedance_test.cpp",
            "-o",
            exe,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([exe], cwd=tmp_path, check=True, timeout=20)
