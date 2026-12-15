"""Independent native tests of the Pivot capture preview and support estimator."""

import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(not shutil.which("g++") or sys.platform == "win32", reason="Requires Linux C++20")
def test_preview_transfers_symmetry_and_dropout(tmp_path):
    exe = tmp_path / "preview"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Icpp_deploy/include",
            "tools/pivot_rt/preview_test.cpp",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], cwd=tmp_path, check=True)
