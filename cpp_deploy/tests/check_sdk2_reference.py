"""Offline cross-check against a local, pinned Unitree SDK2 checkout. No downloads."""

import argparse
import hashlib
from importlib.util import find_spec
from pathlib import Path
import re
import subprocess
import tempfile

REVISION = "b7fec6020eb93d4c059a6edf19905e12a75a8d3d"
HEADERS = {
    "IMUState_.hpp": "0b078db5401a35c2421190adb98c0a7e94472ee798b20aa4d1a345513dc88b1b",
    "LowCmd_.hpp": "3e2760c3475c7a7a003785c22f1c841c186a283cc2c415019eea2a908ecae4f7",
    "LowState_.hpp": "e01be29667100a6f2cd829b3ea8a90f846271b20a0cde96331ceecfb4d46e042",
    "MotorCmd_.hpp": "b1690abfafffd33ea2f6816b8e42a05ce34ab52c83c9ad2dc86ac6598c4aca70",
    "MotorState_.hpp": "9a461ce785c1d56e95c284065178935288d04fd3261090983ab0fd0c2c6d8f0d",
}
EXAMPLE = "example/g1/low_level/g1_ankle_swing_example.cpp"
EXAMPLE_SHA = "9394824751ee4f74d252546fe4f3c20145f9148becfbb9eeb53cbeef449c6b8b"


def checked(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong source hash for {path}. Expected unitree_sdk2 {REVISION}")
    return data.decode("utf-8")


def wheel_dir(name):
    spec = find_spec(name)
    if not spec or not spec.origin:
        raise RuntimeError(f"Missing Python wheel: {name}")
    return Path(spec.origin).resolve().parent


def check_loop(deploy, root, inputs):
    """Independent temporary build. Link only the local simulation dependencies."""
    mujoco = wheel_dir("mujoco")
    ort = wheel_dir("onnxruntime") / "capi"
    mjlib, = mujoco.glob("libmujoco.so.*")
    ortlib, = ort.glob("libonnxruntime.so.1.*")
    (root / "libonnxruntime.so.1").symlink_to(ortlib)
    binary = root / "test_sdk2_loop"
    subprocess.run([
        "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-Wall", "-Wextra", "-Wpedantic",
        "-I", root, "-I", deploy / "include", "-I", mujoco / "include",
        deploy / "tests/test_sdk2_loop.cpp", deploy / "src/mujoco_backend.cpp",
        deploy / "src/g1_realtime_controller.cpp", mjlib, ortlib,
        f"-Wl,-rpath,{root}:{mujoco}:{ort}", "-o", binary,
    ], check=True)
    for scene, policy, meta in inputs:
        subprocess.run([binary, scene, policy, meta], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk_root", type=Path)
    parser.add_argument("--loop", nargs=3, action="append", type=Path,
                        metavar=("SCENE", "ONNX", "METADATA"),
                        help="Also test in-memory HG commands against direct simulated motors")
    args = parser.parse_args()
    deploy = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="g1_offline_") as temp:
        root = Path(temp)
        headers = root / "unitree/idl/hg"
        headers.mkdir(parents=True)
        for name, digest in HEADERS.items():
            raw = checked(args.sdk_root / "include/unitree/idl/hg" / name, digest)
            # Retain exactly the generated class, stripping DDS topic traits/registration.
            end = raw.index('#include "dds/topic/TopicTraits.hpp"')
            (headers / name).write_text(raw[:end] + "\n#endif\n", encoding="utf-8")
        src = checked(args.sdk_root / EXAMPLE, EXAMPLE_SHA)
        crc = src[src.index("inline uint32_t Crc32Core("):src.index("class G1Example")]
        indices = src.split("enum G1JointIndex {", 1)[1].split("};", 1)[0]
        joints = {}
        for name, index in re.findall(r"^\s*(\w+)\s*=\s*(\d+)", indices, re.MULTILINE):
            if not name.endswith(("A", "B")):  # skip the parallel-joint aliases
                joints[int(index)] = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower() + "_joint"
        order = ", ".join(f'"{joints[i]}"' for i in range(29))
        includes = '#include "unitree/idl/hg/LowState_.hpp"\n#include "unitree/idl/hg/LowCmd_.hpp"\n'
        names = "const std::array<std::string, 29> sdk_pr_names{" + order + "};\n"
        (root / "reference.hpp").write_text(includes + names + crc, encoding="utf-8")
        binary = root / "test_sdk2_reference"
        subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wpedantic",
                        "-DHG_REFERENCE", "-I", root, "-I", deploy / "include",
                        deploy / "tests/test_sdk2_offline.cpp", "-o", binary], check=True)
        subprocess.run([binary], check=True)
        if args.loop:
            check_loop(deploy, root, args.loop)


if __name__ == "__main__":
    main()
