"""Numerical checks for uncalibrated SIL-only drive stress."""
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
  compiler = shutil.which("c++")
  if not compiler:
    pytest.skip("Requires a C++20 compiler")
  binary = tmp_path_factory.mktemp("drive") / "drive"
  source = """
#include <iostream>
#include <iomanip>
#include "drive_stress.hpp"
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  supermimic::DriveStress<2> drive;
  try { drive.configure(argv[1]); } catch (const std::invalid_argument&) { return 3; }
  int joint, count;
  double tau, v, prev, alpha;
  std::cout << std::setprecision(17);
  while (std::cin >> joint >> count >> tau >> v >> prev >> alpha) {
    if (joint < 0) { drive.reset(); continue; }
    while (count--) prev = drive.apply(joint, tau, v, 100, prev, alpha);
    std::cout << prev << std::endl;
  }
  drive.write_report(std::cout);
}
"""
  include = Path(__file__).resolve().parents[1] / "cpp_deploy" / "include"
  subprocess.run([compiler, "-std=c++20", "-ffp-contract=off", "-I", include, "-x", "c++", "-", "-o", binary],
                 input=source, text=True, check=True)

  def evaluate(mode, *rows):
    inputs = "".join(" ".join(map(str, row)) + "\n" for row in rows)
    proc = subprocess.run([binary, mode], input=inputs, text=True, stdout=subprocess.PIPE, check=True)
    *values, report = proc.stdout.splitlines()
    return list(map(float, values)), json.loads(report)
  return evaluate


def test_nominal_retains_lag_filter(drive):
  values, report = drive("nominal", (0, 1, -87, 70, 10, 1), (1, 3, 60, 0, -20, 0.5))
  assert values == [-87, 50]
  assert report["joint_ticks"] == 4 and report["dynamic_clipped"] == 0
  with pytest.raises(subprocess.CalledProcessError) as error:
    drive("unknown")
  assert error.value.returncode == 3


def test_speed_envelope_respects_braking_and_filter_memory(drive):
  values, report = drive("speed", (0, 1, 100, 4, 0, 1), (0, 1, 100, 10, 0, 1),
                         (0, 1, -100, -100, 0, 1), (0, 1, -100, 30, 0, 1),
                         (0, 1, -10, 16, 100, 0.1))
  assert values == pytest.approx([100, 72.5, -45, -100, 45])
  assert report["speed_clipped"] == report["dynamic_clipped"] == 3


def test_losses_do_not_generate_or_reverse_passive_torque(drive):
  values, report = drive("deadzone", *((0, 1, tau, 0, 0, 1) for tau in (-2, -0.5, 0, 0.2, 1)))
  assert values == pytest.approx([-1.5, 0, 0, 0, 0.5])
  assert report["deadzone_zeroed"] == 2
  values, report = drive("friction", (0, 1, 0, 9, 0, 1), (0, 1, -0.1, -5, 0, 1),
                         (0, 1, -4, 1, 0, 1), (0, 1, 4, 0.4, 0, 1), (0, 1, -4, 0, 0, 1))
  assert values == pytest.approx([0, 0, -4, 4 - 1.5 * math.tanh(1), -4])
  assert report["friction_active"] == 2


def test_thermal_history_is_causal_joint_local_and_resettable(drive):
  values, report = drive("thermal", (0, 7, 100, 0, 0, 1), (0, 1, 100, 0, 0, 1),
                         (0, 500, 100, 0, 0, 1), (1, 1, 100, 0, 0, 1),
                         (0, 1000, 0, 0, 0, 1), (0, 1, -100, 0, 0, 1))
  onset = 100 * (1 - 0.45 * (1 - math.exp(-7 * 0.002 / 0.5) - 0.025) / 0.095)
  assert values == pytest.approx([100, onset, 55, 100, 0, -100])
  assert report["thermal_clipped"] == 501
  values, report = drive("thermal", (0, 500, 100, 0, 0, 1), (-1, 0, 0, 0, 0, 1), (0, 1, 100, 0, 0, 1))
  assert values == pytest.approx([55, 100])
  assert report["joint_ticks"] == 1 and report["thermal_active"] == 0


def test_combined_uses_tightest_cap_and_reports_unique_hits(drive):
  values, report = drive("combined", (0, 500, 100, 0, 0, 1), (0, 1, 100, 20, 0, 1))
  assert values == pytest.approx([55, 45])
  assert report["dynamic_clipped"] == report["thermal_clipped"]
  assert report["speed_clipped"] == 1


def test_sidecar_mismatch_rejected(drive):
  pytest.importorskip("onnxruntime")
  from cpp_deploy.run_drive import check_report
  _, report = drive("combined", (0, 29, 100, 20, 0, 1))
  check_report(report, "combined", 1)
  for field, value in (("joint_ticks", 1), ("profile", "nominal"), ("dynamic_clipped", 0),
                       ("min_speed_scale", 0.2), ("peak_load_proxy", math.nan), ("thermal_clipped", 100)):
    with pytest.raises(ValueError):
      check_report({**report, field: value}, "combined", 1)
