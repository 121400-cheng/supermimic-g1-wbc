"""Fetch G1 multijoint or independent single-joint trials from pinned NVIDIA data."""
import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOCK = Path(__file__).with_name("anchor_g1.lock.json")
SINGLE = Path(__file__).with_name("anchor_single.lock.json")
SOURCE = "https://huggingface.co/datasets/nvidia/Anchor-Lab"


def recordings(single=False):
  data = json.loads((SINGLE if single else LOCK).read_bytes())
  if not re.fullmatch("[0-9a-f]{40}", data["revision"]) or len(data["files"]) != (18 if single else 15):
    raise ValueError("Invalid dataset revision or recording list")
  for item in data["files"]:
    group = "single_joint" if single else "multijoint"
    if not re.fullmatch(rf"data/g1_leg_{group}/[a-z0-9-]+\.parquet", item["path"]):
      raise ValueError("Invalid artifact path")
    yield f'{SOURCE}/resolve/{data["revision"]}/{item["path"]}', item


def verify(path, item):
  if path.stat().st_size != item["size"] or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
    raise ValueError(f"Size or SHA-256 mismatch for {path}")


def fetch(root, workers, single=False):
  root.mkdir(exist_ok=True, parents=True)

  def one(record):
    url, item = record
    path = root / Path(item["path"]).name
    if not path.exists():
      blob = subprocess.run(["curl", "--proto", "=https", "-fsSL", "--max-time", "90", "--retry", "2",
                             "--max-filesize", str(item["size"]), url], check=True, stdout=subprocess.PIPE).stdout
      if len(blob) != item["size"] or hashlib.sha256(blob).hexdigest() != item["sha256"]:
        raise ValueError(f"Rejected unexpected content for {path}")
      with path.open("xb") as f:
        f.write(blob)
    verify(path, item)
    print("verified", path.name, flush=True)

  with ThreadPoolExecutor(max_workers=workers) as pool:
    list(pool.map(one, recordings(single)))


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("output", type=Path)
  ap.add_argument("--workers", type=int, default=3)
  ap.add_argument("--single", action="store_true", help="18 disjoint single-joint multisine files")
  args = ap.parse_args()
  fetch(args.output, args.workers, args.single)
