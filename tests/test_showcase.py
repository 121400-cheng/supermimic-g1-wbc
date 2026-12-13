"""Check calibration between simulator, evidence, display frames, and chapter links."""
import re
from pathlib import Path

import numpy as np
import pytest

from tools import showcase_media as reel
from tools.package_showcase import DEMO
from tools.showcase_replay import verify_pose


def recording():
    pose = np.zeros((11, 37))
    pose[:, 0] = np.arange(11)/500
    pose[:, 1] = pose[:, 0] * 0.8
    pose[:, 3] = 0.73
    pose[:, 4] = 1
    log = np.zeros(10, dtype=[(name, "f8") for name in ("t", "x", "y", "z_pelvis")])
    for i, key in enumerate(log.dtype.names):
        log[key] = pose[1:, i]
    return pose, log


def test_aligned_recording():
    pose, log = recording()
    verify_pose(pose, log)
    with pytest.raises(ValueError, match="trajectory"):
        verify_pose(pose[:-1], log)
    with pytest.raises(ValueError, match="trajectory"):
        verify_pose(pose[:1], log[:0])
    log["t"][5] += .002
    with pytest.raises(ValueError, match="timeline"):
        verify_pose(pose, log)


@pytest.mark.parametrize("column,bad", [(0, 1.), (1, 0.8), (2, -.5), (3, 0.), (4, 0.), (36, np.nan)])
def test_invalid_pose_rejected(column, bad):
    pose, log = recording()
    pose[4, column] = bad
    with pytest.raises(ValueError):
        verify_pose(pose, log)


def test_natural_end_and_fall_are_separate():
    assert reel.sample(0, 3501) == (0, 0)
    assert reel.sample(93, 1887) == (93, 1860)
    assert reel.sample(94, 1887) == reel.sample(174, 1887) == (94, 1886)
    assert reel.sample(174, 3501) == (174, 3500)
    meta = dict(seconds=3.772, prior={"fall": "1"}, wall_first_s=1.694)
    assert reel.status(meta, 846)[1] == reel.TEAL
    assert "1.694" in reel.status(meta, 847)[0]
    assert "3.772" in reel.status(meta, 1886)[0]


def test_offline_chapters_and_files():
    html = Path(reel.__file__).with_name("showcase.html").read_text(encoding="utf-8")
    assert set(re.findall(r'(?:src|poster|href)="([^"]+)"', html)) == DEMO - {"index.html"}
    steps = [float(t) for t in re.findall(r'data-start="([\d.]+)"', html)]
    lengths = [n for _, _, n, _ in reel.CHAPTERS]
    assert sum(lengths) == 38 * reel.FPS
    assert steps == list(np.cumsum([0] + lengths[:-1]) / reel.FPS)
    assert {name+".gif" for name, _, _, shots in reel.CHAPTERS if shots} == {
        k for k in DEMO if k.endswith(".gif")}
