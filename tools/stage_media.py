"""Publish the existing stage clips without rewriting their archived originals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs/media"
DEST = MEDIA / "stages"
BASE_FRAMES = {
    "acrobatic_5skill_wm_ghost": 250,
    "loco4d_duck_walk_gate": 250,
    "locomanip_upper_lower_decoupled": 250,
    "omnidirectional_velocity_control": 250,
    "opt2_delay_symmetry_comparison": 250,
    "opt3_blind_terrain_traversal": 300,
    "perceptive_15cm_stairs_gap": 200,
    "rma_payload_and_500N_push": 188,
    "sim2sim_push_ice_recovery": 250,
    "unified_flagship_all_in_one": 325,
}
EARLY = {
    "alignment": (90, 179),
    "adaptation": (143, 286),
    "stride": (160, 320),
    "foothold": (160, 320),
}
REVIEWS = (
    "fusion lead horizon relay rebound pivot cadence foresight arc span tide "
    "reach anchor landing tempo strata pact accord"
).split()


def ffmpeg(*args):
    return subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "2",
            *args,
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout


def copy_clip(source, target):
    if not target.exists():
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    if source.exists() and source.read_bytes() != target.read_bytes():
        raise ValueError(f"Different recording already exists at {target}")


def publish(stage):
    gif = DEST / f"{stage}.gif"
    video = DEST / f"{stage}.mp4"
    runs = ROOT / "runs" / f"g1_{stage}"
    if stage in EARLY:
        # Retain the higher-resolution 20 Hz camera replay where available.
        copy_clip(runs / "demo/comparison.gif", gif)
        copy_clip(runs / "demo/comparison.mp4", video)
        return
    if stage == "showcase":
        copy_clip(runs / "demo/training.gif", gif)
        return
    if stage == "ascent":
        copy_clip(runs / "replay/ascent.gif", gif)
        # Preserve the 1 s hold on the last frame of the original GIF.
        frames = 91
    else:
        gif = ROOT / "review" / f"g1-{stage}" / "comparison.gif"
        frames = 156
    if not video.exists():
        ffmpeg(
            "-n",
            "-i",
            gif,
            "-an",
            "-vf",
            "fps=10,tpad=stop_mode=clone:stop=9" if stage == "ascent" else "fps=10",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "22",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            video,
        )


def verify(item):
    path, frames, seconds = item
    info = ffmpeg(
        "-progress",
        "pipe:1",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-f",
        "null",
        "-",
    )
    data = dict(line.split("=", 1) for line in info.splitlines() if "=" in line)
    duration = int(data["out_time_us"]) / 1e6
    if (
        data["progress"] != "end"
        or int(data["frame"]) != frames
        or abs(duration - seconds) > 0.01
    ):
        raise ValueError(f"{path}: decoded {data['frame']} frames over {duration} s")
    return f"{path.relative_to(ROOT)}  {frames} frames  {duration:.2f} s  {path.stat().st_size:,} B"


def clips():
    yield DEST / "pulse.gif", 164, 16.4
    yield DEST / "pulse.mp4", 328, 16.4
    for name, n in BASE_FRAMES.items():
        for ext in ("gif", "mp4"):
            yield ROOT / "results/gifs" / f"{name}.{ext}", n, n / 25
    yield DEST / "showcase.gif", 70, 7
    yield MEDIA / "g1.mp4", 950, 38
    yield DEST / "ascent.gif", 82, 9.1
    yield DEST / "ascent.mp4", 91, 9.1
    for stage, (gif, video) in EARLY.items():
        yield DEST / f"{stage}.gif", gif, gif / 10
        yield DEST / f"{stage}.mp4", video, video / 20
    yield MEDIA / "comparison.gif", 160, 16
    yield MEDIA / "comparison.mp4", 320, 16
    for stage in REVIEWS:
        yield ROOT / "review" / f"g1-{stage}/comparison.gif", 156, 15.6
        yield DEST / f"{stage}.mp4", 156, 15.6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Decode without writing")
    args = parser.parse_args()
    stages = [*EARLY, "ascent", "showcase", *REVIEWS]
    with ThreadPoolExecutor(3) as pool:
        if not args.verify:
            DEST.mkdir(exist_ok=True)
            list(pool.map(publish, stages))
        for result in pool.map(verify, clips()):
            print(result)


if __name__ == "__main__":
    main()
