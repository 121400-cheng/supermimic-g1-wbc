"""Audit release archives, poses, telemetry and every GIF frame against the MP4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from tools.package_showcase import SOURCE, ZIPS, run, sha
from tools.showcase_media import CHAPTERS, FPS, SIZE, read_traces
from tools.showcase_replay import SCORES_SHA, verify_pose


def check_episodes(root):
    traces = read_traces(root)
    results = {}
    for name, (meta, q) in traces.items():
        with np.load(root / (name+".npz"), allow_pickle=False) as data:
            log = data["telemetry"]
            verify_pose(np.column_stack([data["time"], q]), log)
        wall = np.flatnonzero(log["left_wall"] + log["right_wall"])
        first = float(log["t"][wall[0]]) if len(wall) else None
        fall = bool((log["survived"] == 0).any())
        prior = meta["prior"]
        if first != meta["wall_first_s"] or fall != bool(int(prior.get("fall", "0"))):
            raise ValueError(f"Telemetry and event labels disagree for {name}")
        if name == "stairs_robust":
            from tools.stairs import diagnose
            if not diagnose(log, 1.05, .34, .05, 3100)["completed"]:
                raise ValueError("Insufficient upper platform support")
        results[name] = dict(model=meta["policy"], seconds=meta["seconds"], passed=bool(int(prior["passed"])),
                             end_x_m=round(float(q[-1,0]), 5), fell=fall, first_wall_s=first,
                             trace_sha256=meta["trace_sha256"], original_csv_sha256=prior["csv_sha256"])
    return results


def check_media(folder):
    import imageio_ffmpeg as ff
    from PIL import Image

    movie = folder / "g1.mp4"
    count = sum(chapter[2] for chapter in CHAPTERS)
    probe = ff.read_frames(str(movie))
    try:
        info = next(probe)
    finally:
        probe.close()
    if (info["size"] != SIZE or info["fps"] != FPS or info["codec"] != "h264"
            or ff.count_frames_and_secs(str(movie)) != (count, count / FPS)):
        raise ValueError("Unexpected video format or duration")
    # Decode the continuous timeline in a single pass. A shifted GIF chapter
    # should not pass just because the frame count and dimensions are correct.
    shape = (216, 122)
    decoded = subprocess.check_output([ff.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
                                       "-i", str(movie), "-vf", "fps=10,scale=216:122",
                                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    ref = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, shape[1], shape[0], 3)
    if len(ref) != count*10//FPS:
        raise ValueError("Truncated movie")
    offset, results = 0, {}
    for name, _, frames, shots in CHAPTERS:
        length = frames*10//FPS
        if shots:
            errors = []
            with Image.open(folder / (name+".gif")) as gif:
                if gif.info.get("loop") != 0 or gif.n_frames != length or gif.size != (864, 486):
                    raise ValueError(f"Unexpected GIF parameters for {name}")
                for i in range(length):
                    gif.seek(i)
                    if gif.info["duration"] != 100:
                        raise ValueError(f"Unexpected GIF timing for {name}")
                    view = np.asarray(gif.convert("RGB").resize(shape), dtype=np.int16)
                    errors.append(float(np.abs(view - ref[offset+i]).mean()))
            if max(errors) >= 9:
                raise ValueError(f"Check alignment of {name} GIF and video")
            results[name] = dict(frames=length, max_frame_rgb_mae_255=round(max(errors), 3))
        offset += length
    return dict(codec=info["codec"], fps=FPS, size=SIZE, frames=count, seconds=count/FPS, gifs=results)


def audit(root):
    run(root, root, check_only=True)
    report = json.loads((root/"models/evaluation/report.json").read_bytes())
    if report["scores_sha256"] != SCORES_SHA:
        raise ValueError("Scorecard does not correspond to the recorded evaluation")
    return dict(simulation_only=True, evaluation=report["stats"], episodes=check_episodes(root/"verified"),
                media=check_media(root/"demo"),
                archives={name: dict(bytes=(root/name).stat().st_size, sha256=sha(root/name)) for name in ZIPS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SOURCE)
    parser.add_argument("--save", type=Path, help="Write a new JSON file instead of stdout")
    args = parser.parse_args()
    result = json.dumps(audit(args.root), indent=2, allow_nan=False)
    if args.save:
        with args.save.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(result + "\n")
        print("Verified", args.save)
    else:
        print(result)
