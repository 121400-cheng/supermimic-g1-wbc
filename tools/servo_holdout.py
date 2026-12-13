"""Download and verify the untouched pose C step, slow ramp and varying amplitude records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

from tools.fetch_anchor_g1 import SINGLE, SOURCE, verify
from tools.fit_anchor_g1 import JOINTS

LOCK = Path(__file__).with_suffix(".lock.json")
WAVES = ("step", "slow-ramp", "varying-amp")


def records():
    index = json.loads(LOCK.read_bytes())
    ref = json.loads(SINGLE.read_bytes())
    if index["repo"] != "nvidia/Anchor-Lab" or index["revision"] != ref["revision"]:
        raise ValueError("Mismatched Anchor-Lab revision")
    expected = {(joint, wave) for joint in JOINTS for wave in WAVES}
    out = []
    for item in index["files"]:
        match = re.fullmatch(r"data/g1_leg_single_joint/g1-leg-single-joint-([a-z]+(?:-(?:pitch|roll|yaw))?)-"
                             r"(step|slow-ramp|varying-amp)-pose-c-back-extended-\d{8}-\d{6}\.parquet", item["path"])
        if (not match or not re.fullmatch("[0-9a-f]{64}", item["sha256"]) or
                not 0 < item["size"] <= 12_000_000):
            raise ValueError("Invalid holdout file")
        key = "right_" + match[1].replace("-","_"), match[2]
        if key not in expected:
            raise ValueError("Unexpected joint or duplicate trial")
        expected.remove(key)
        out.append((*key, f'{SOURCE}/resolve/{index["revision"]}/{item["path"]}', item))
    if expected:
        raise ValueError("Incomplete holdout")
    return out


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)

    def one(record):
        joint, wave, url, item = record
        path = root / Path(item["path"]).name
        if not path.exists():
            import hashlib
            data = subprocess.run(["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                                   "--retry", "2", "--max-time", "80", "--max-filesize", str(item["size"]), url],
                                  stdout=subprocess.PIPE, check=True).stdout
            if len(data) != item["size"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Hash or size mismatch on {joint}/{wave}")
            with path.open("xb") as fp:
                fp.write(data)
        verify(path, item)
        print("Verified", joint, wave, flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, records()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_external/servo_holdout"))
    fetch(p.parse_args().root)
