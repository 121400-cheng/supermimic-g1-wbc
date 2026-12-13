"""Second experiment: A/B development, then untouched C sweeps. Verify pinned bytes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

from tools.fetch_anchor_g1 import SINGLE, SOURCE, verify
from tools.fit_anchor_g1 import JOINTS
from tools.servo_holdout import WAVES

LOCK = Path(__file__).with_suffix(".lock.json")


def records():
    index = json.loads(LOCK.read_bytes())
    if index["repo"]!="nvidia/Anchor-Lab" or index["revision"]!=json.loads(SINGLE.read_bytes())["revision"]:
        raise ValueError("Unexpected revision")
    trials, ids = [], set()
    for item in index["files"]:
        match = re.fullmatch(r"data/g1_leg_single_joint/g1-leg-single-joint-([a-z]+(?:-(?:pitch|roll|yaw))?)-"
                             r"(step|slow-ramp|varying-amp|sine-sweep|chirp)-pose-([abc])-[a-z-]+-\d{8}-\d{6}\.parquet",
                             item["path"])
        if (not match or not 0<item["size"]<=12_000_000 or item["sha256"] in ids
                or not re.fullmatch("[0-9a-f]{64}",item["sha256"])):
            raise ValueError("Invalid entry in the split")
        ids.add(item["sha256"])
        trials.append(("right_"+match[1].replace("-","_"),match[2],match[3],
                       f'{SOURCE}/resolve/{index["revision"]}/{item["path"]}',item))
    expected = Counter((j,w,p) for j in JOINTS for w in WAVES for p in "ab")
    # Both hip-pitch C files in the public list are labelled sine-sweep.
    for j in JOINTS:
        expected[j,"sine-sweep","c"] += 1
        expected[j,"sine-sweep" if j=="right_hip_pitch" else "chirp","c"] += 1
    if Counter(r[:3] for r in trials)!=expected:
        raise ValueError("Unexpected development or transfer coverage")
    return trials


def fetch(root):
    def one(row):
        joint, wave, pose, url, item = row
        path = root/Path(item["path"]).name
        if not path.exists():
            data = subprocess.run(["curl","-fsSL","--proto","=https","--proto-redir","=https",
                                   "--retry","2","--max-time","120","--max-filesize",str(item["size"]),url],
                                  stdout=subprocess.PIPE,check=True).stdout
            if len(data)!=item["size"] or hashlib.sha256(data).hexdigest()!=item["sha256"]:
                raise ValueError("Rejected unverified trial")
            with path.open("xb") as f:
                f.write(data)
        verify(path,item)
        print("verified",joint,pose,wave,flush=True)
    root.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one,records()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/g1_external/servo_transfer"))
    fetch(parser.parse_args().root)
