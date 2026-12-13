"""Check single-input ONNX parity and host timings. See verify_replay for temporal checks."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib
import numpy as np
import onnxruntime as ort

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bench_python_ort(onnx_path: Path, n_warmup: int = 100, n_iters: int = 2000) -> dict:
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 1
  opts.inter_op_num_threads = 1
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
  in_dim = int(sess.get_inputs()[0].shape[1])
  obs = np.zeros((1, in_dim), dtype=np.float32)
  obs[0, 2] = -1.0
  obs[0, 930] = 0.70
  obs[0, 933] = 0.73

  for _ in range(n_warmup):
    sess.run(["actions"], {"obs": obs})

  lats_us = []
  for i in range(n_iters):
    obs[0, 930] = 0.50 + 0.0001 * (i % 1000)
    t0 = time.perf_counter_ns()
    sess.run(["actions"], {"obs": obs})
    t1 = time.perf_counter_ns()
    lats_us.append((t1 - t0) * 1e-3)
  arr = np.array(lats_us, dtype=np.float64)
  return {
    "mean_us": round(float(arr.mean()), 2),
    "p50_us": round(float(np.percentile(arr, 50)), 2),
    "p95_us": round(float(np.percentile(arr, 95)), 2),
    "p99_us": round(float(np.percentile(arr, 99)), 2),
    "max_us": round(float(arr.max()), 2),
    "mean_ms": round(float(arr.mean() * 1e-3), 4),
    "p99_ms": round(float(np.percentile(arr, 99) * 1e-3), 4),
  }


def verify_parity(cpp_bin: Path, onnx_path: Path, n_samples: int = 128) -> dict:
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 1
  opts.inter_op_num_threads = 1
  sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
  in_dim = int(sess.get_inputs()[0].shape[1])

  rng = np.random.default_rng(2026)
  obs = rng.normal(0.0, 0.35, size=(n_samples, in_dim)).astype(np.float32)
  py_acts = np.vstack([sess.run(["actions"], {"obs": obs[i : i + 1]})[0] for i in range(n_samples)])

  with tempfile.TemporaryDirectory() as td:
    in_p = Path(td) / "obs.bin"
    out_p = Path(td) / "act.bin"
    obs.tofile(in_p)
    subprocess.run([str(cpp_bin), "--parity", str(onnx_path), str(in_p), str(out_p)], check=True)
    cpp_acts = np.fromfile(out_p, dtype=np.float32).reshape(n_samples, 29)

  diff = np.abs(py_acts - cpp_acts)
  max_err = float(diff.max())
  mean_err = float(diff.mean())
  if not max_err < 1e-5:
    raise ValueError(f"Parity mismatch! max_abs_diff={max_err}")
  return {"samples": n_samples, "max_abs_diff": max_err, "mean_abs_diff": mean_err, "passed": True}


def main() -> None:
  repo_root = Path(__file__).resolve().parent.parent
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--binary", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--models", type=Path, nargs=2, metavar=("BLIND", "PERCEPTIVE"))
  args = parser.parse_args()
  cpp_bin = args.binary.resolve(strict=True)
  out_dir = args.output_dir
  out_dir.mkdir(parents=True, exist_ok=False)
  cpp_json = out_dir / "cpp_realtime_benchmark.json"

  models = [
    ("unified_flagship_934", repo_root / "results/onnx/policy_unified_flagship_g1.onnx"),
    ("perceptive_997", repo_root / "results/onnx/policy_perceptive_g1.onnx"),
  ]
  if args.models:
    models = [(old[0], new) for old, new in zip(models, args.models, strict=True)]

  # Refresh C++ benchmark so both models are up-to-date
  bench_args = [str(cpp_bin), "--bench", str(cpp_json)] + [f"{n}:{p}" for n, p in models]
  subprocess.run(bench_args, check=True)
  cpp_rep = json.loads(cpp_json.read_text(encoding="utf-8"))

  py_bench = {}
  parity_rep = {}
  for name, p in models:
    py_bench[name] = bench_python_ort(p)
    parity_rep[name] = verify_parity(cpp_bin, p, n_samples=128)
    print(
      f"[PARITY OK] {name}: max_abs_diff={parity_rep[name]['max_abs_diff']:.2e} | "
      f"Python mean={py_bench[name]['mean_ms']:.3f}ms",
      flush=True,
    )

  cpp_rep["python_ort_latency"] = py_bench
  cpp_rep["action_parity"] = parity_rep
  cpp_rep["files"] = {name: path.name for name, path in models}
  cpp_json.write_text(json.dumps(cpp_rep, indent=2) + "\n", encoding="utf-8")

  # Render 3-panel C++20 real-time benchmark figure
  fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=180)
  names = [m["name"] for m in cpp_rep["models"]]
  labels = ["Unified Flagship\n(934-dim Blind)", "Perceptive WBC\n(997-dim Height-Scan)"]
  xi = np.arange(len(names))
  w = 0.34

  py_means = [py_bench[n]["mean_ms"] for n in names]
  cpp_means = [m["onnx_infer_latency"]["mean_ms"] for m in cpp_rep["models"]]
  cpp_p99s = [m["onnx_infer_latency"]["p99_ms"] for m in cpp_rep["models"]]

  axes[0].bar(xi - w / 2, py_means, w, label="Python ORT Mean", color="#E67E22")
  axes[0].bar(xi + w / 2, cpp_means, w, label="C++20 ORT Mean", color="#2E86C1")
  for i, (pm, cm) in enumerate(zip(py_means, cpp_means)):
    axes[0].text(i - w / 2, pm + 0.04, f"{pm:.2f}ms", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].text(i + w / 2, cm + 0.04, f"{cm:.2f}ms", ha="center", fontsize=8.5, fontweight="bold", color="#1B4F72")
  axes[0].set_ylim(0.0, max(py_means + cpp_means) * 1.24)
  axes[0].set_xticks(xi)
  axes[0].set_xticklabels(labels, fontsize=9)
  axes[0].set_ylabel("Single-Step Inference Latency (ms)")
  axes[0].set_title("50Hz Policy Inference (Budget: 20.0 ms)")
  axes[0].grid(axis="y", alpha=0.25)
  axes[0].legend(fontsize=8)

  # Panel 2: 500Hz Lock-Free PD Loop Latency (microseconds)
  pd_mean = [m["pd_500hz_step_latency"]["mean_us"] for m in cpp_rep["models"]]
  pd_p99 = [m["pd_500hz_step_latency"]["p99_us"] for m in cpp_rep["models"]]
  axes[1].bar(xi - w / 2, pd_mean, w, label="Mean (µs)", color="#27AE60")
  axes[1].bar(xi + w / 2, pd_p99, w, label="P99 (µs)", color="#145A32")
  for i, (dm, dp) in enumerate(zip(pd_mean, pd_p99)):
    axes[1].text(i - w / 2, dm + 0.15, f"{dm:.2f}µs", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].text(i + w / 2, dp + 0.15, f"{dp:.2f}µs", ha="center", fontsize=8.5, fontweight="bold")
  axes[1].set_ylim(0.0, max(pd_mean + pd_p99) * 1.25)
  axes[1].set_xticks(xi)
  axes[1].set_xticklabels(labels, fontsize=9)
  axes[1].set_ylabel("500Hz PD Tick Latency (µs)")
  axes[1].set_title("500Hz Lock-Free PD Loop (Budget: 2000 µs)")
  axes[1].grid(axis="y", alpha=0.25)
  axes[1].legend(fontsize=8)

  # Panel 3: Real-time safety & parity scorecard
  axes[2].axis("off")
  lines = [
    "C++20 Offline Runtime Checks",
    "──────────────────────────────────────",
    f"ORT C API Version : {cpp_rep['models'][0]['ort_version']}",
    f"Blind (934) Parity: max |Δa| = {parity_rep['unified_flagship_934']['max_abs_diff']:.2e} (PASS)",
    f"Perc. (997) Parity: max |Δa| = {parity_rep['perceptive_997']['max_abs_diff']:.2e} (PASS)",
    f"Blind P99 Infer   : {cpp_p99s[0]:.2f} ms / 20.0 ms ({20.0/cpp_p99s[0]:.1f}× margin)",
    f"Perc. P99 Infer   : {cpp_p99s[1]:.2f} ms / 20.0 ms ({20.0/cpp_p99s[1]:.1f}× margin)",
    f"Watchdog E-Stop   : {cpp_rep['models'][0]['watchdog_trigger_ms']:.1f} ms (kp=0, kd=4.0)",
    "Concurrency       : SPSC triple buffer",
    "Timing scope      : host process only",
  ]
  axes[2].text(
    0.04, 0.92, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9.2,
    bbox=dict(boxstyle="round,pad=0.6", facecolor="#F4F6F9", edgecolor="#2E86C1", linewidth=1.2),
  )

  fig.suptitle("Unitree G1 C++20 500Hz Lock-Free PD + 50Hz Async ONNXRuntime Real-Time Benchmark", fontsize=12, fontweight="bold")
  fig.tight_layout()
  fig.savefig(out_dir / "cpp_realtime_benchmark.png", dpi=180)
  plt.close(fig)
  print(f"[SAVED] Benchmark plot -> {out_dir / 'cpp_realtime_benchmark.png'}", flush=True)


if __name__ == "__main__":
  main()
