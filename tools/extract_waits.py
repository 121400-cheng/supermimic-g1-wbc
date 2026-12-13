"""Extract ordered host policy waits in 2 ms ticks, excluding the command FIFO."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def require(ok, message):
  if not ok:
    raise ValueError(message)


def waits(rows, delay):
  """Map each accepted sequence to its observation by the motor packet's source stamp."""
  require(rows and len(rows) % 10 == 0, "Incomplete policy window")
  issued, sources, submitted = {}, {}, {}
  previous = 0
  for k, row in enumerate(rows):
    require(row["k"] == k and not row["stop"] and row["survived"] == 1, f"Bad tick {k}")
    sample = row["sample_us"]
    require(0 <= sample <= row["now_us"] and
            (not k or rows[k-1]["now_us"] <= row["now_us"]), f"Clock reversal at {k}")
    expected = rows[k-delay]["now_us"] if k > delay else rows[0]["sample_us"]
    require(sample == expected, f"Sensor order mismatch at {k}")
    if k % 10 == 0:
      require(sample not in submitted, f"Ambiguous source at {k}")
      submitted[sample] = k
    seq = row["policy_seq"]
    require(seq in (previous, previous+1), f"Missing or reordered policy sequence at {k}")
    if seq != previous:
      issued[seq] = k
      previous = seq
    applied = row["applied_seq"]
    require(applied == (rows[k-delay]["policy_seq"] if k >= delay else 0),
            f"Command FIFO mismatch at {k}")
    if applied:
      source = row["source_us"]
      require(sources.setdefault(applied, source) == source, f"Changed source for {applied}")
  require(len(submitted) == len(issued) == len(sources), "Unmatched observation or command")
  result = []
  for seq, first in issued.items():
    origin = submitted.get(sources[seq])
    require(origin == 10 * (seq-1), f"Unmatched source or skipped sample for {seq}")
    wait = first - origin
    require(1 <= wait <= 9, f"Out-of-range wait for {seq}: {wait}")
    result.append(wait)
  return result


def extract(raw, report, output):
  summary = json.loads(report.read_bytes())
  manifest = (raw / "manifest.json").read_bytes()
  require(hashlib.sha256(manifest).hexdigest() == summary["manifest_sha256"], "Changed manifest")
  files = json.loads(manifest)["raw"]
  traces = {}
  for profile, delay in (("clean", 0), ("delay", 4)):
    chunks = []
    for repeat in (0, 1):
      name = f"{profile}.{repeat}.ticks.csv"
      data = (raw / name).read_bytes()
      require(hashlib.sha256(data).hexdigest() == files[name], f"Changed log: {name}")
      keys = ("k", "sample_us", "now_us", "policy_seq", "applied_seq", "source_us", "stop", "survived")
      rows = [{k: int(r[k]) for k in keys} for r in csv.DictReader(data.decode().splitlines())]
      require(len(rows) == 3000, f"Expected 3000 ticks: {name}")
      chunks.append(waits(rows, delay))
    expected = summary["profiles"][profile]["async_observer"]["ticks_to_adoption"]
    counts = Counter(n for chunk in chunks for n in chunk)
    require(counts == {int(k): v for k, v in expected.items()}, f"Histogram mismatch: {profile}")
    traces[profile] = "".join(" ".join(map(str, chunk)) + "\n" for chunk in chunks)
  output.mkdir(parents=True, exist_ok=True)
  for profile, trace in traces.items():
    path = output / f"{profile}.txt"
    path.write_bytes(trace.encode("ascii"))
    print(path, len(trace.split()), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--raw", type=Path, default=Path("runs/g1_alignment/host"))
  parser.add_argument("--report", type=Path, default=Path("review/g1-host-timing.json"))
  parser.add_argument("--output-dir", type=Path, default=Path("review/g1-waits"))
  args = parser.parse_args()
  extract(args.raw, args.report, args.output_dir)
