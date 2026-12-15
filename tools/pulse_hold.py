"""Pulse. Budgeted support and planned powered preparation before unconditional damping."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

import numpy as np

from tools import accord_hold as h
from tools.accord_hold import base,anchor,tide,patch,need,sha,path,run

HERE=Path("tools/pulse_hold")
OUT=Path("review/g1-pulse/hold.json")
PRIOR="83db87031146b7f5e192759d5f1e40600bbbc82dd7f368e82935902c22feee01"

def local_override():
    src=h.local_override()
    src=patch(src,'#include "accord_hold/shift.hpp"','#include "pulse_hold/trim.hpp"')
    src=patch(src,'accord::Shift seat_{};', 'pulse::Trim seat_{};')
    src=patch(src,"x_load,y_load","x_load,y_load,effort2,work_rate,offset,qualified_stop,entry_torque,entry_w")
    return patch(src,"<<seat_.load_y<<","<<seat_.load_y<<','<<seat_.effort<<','<<seat_.watts<<','<<seat_.offset<<','<<seat_.terminal<<','<<seat_.base_nm<<','<<seat_.base_w<<")
def compile_bench(folder):
    exe = base.compile_bench(folder)
    header = folder / "fixture" / "local.hpp"
    need(header.read_text() == base.local_override(), "Changed fixture")
    header.write_text(local_override())
    main = folder / "fixture" / "fixture_main.cpp"
    source = patch(
        main.read_text(), "k-zero>=9000 && k-zero<9050", "k-zero>=11500 && k-zero<11550"
    )
    main.write_text(
        patch(source, "peak_j,ratio_j,fx,fy", "peak_j,ratio_j,com_x,com_y,com_z,fx,fy")
    )
    cmake = header.parent / "CMakeLists.txt"
    cmake.write_text(
        patch(
            cmake.read_text(),
            "<<jpeak<<','<<jratio;",
            """<<jpeak<<','<<jratio;
    const double *com = d_->subtree_com+3*pelvis_id_;
    out<<','<<com[0]<<','<<com[1]<<','<<com[2];""",
        )
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            folder / "native",
            "--target",
            "g1_cadence_sim",
            "-j",
            "3",
        ],
        check=True,
        timeout=150,
    )
    return exe


