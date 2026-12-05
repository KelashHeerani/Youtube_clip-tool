#!/usr/bin/env python3
"""
clip_extractor.py — Pull N short highlight clips spread across a movie.

HOW IT WORKS
1. If --input is a URL, downloads the video with yt-dlp.
2. Runs scene detection (PySceneDetect, content-aware) to find natural cut points.
3. Splits the movie's runtime into --num-clips equal time-buckets and picks
   one scene per bucket, so clips are spread across the whole film rather
   than clustered at the start.
4. Extracts a 5-10s clip from each selected scene with ffmpeg.

INSTALL
    pip install scenedetect[opencv] yt-dlp --break-system-packages
    # ffmpeg must be installed and on PATH (system package, not pip)

USAGE
    python clip_extractor.py --input movie.mp4 --num-clips 12
    python clip_extractor.py --input "https://example.com/video" --num-clips 10 --min-len 5 --max-len 10

NOTE ON RIGHTS
Only run this on content you own or have the rights to clip (your own
footage, licensed content, public-domain films, etc.).
"""

import argparse
import os
import random
import subprocess
import sys
import tempfile

try:
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector
except ImportError:
    open_video = SceneManager = ContentDetector = None  # only needed for scene mode


def download_if_url(input_path: str, workdir: str, max_height: int = 1080) -> str:
    if not input_path.startswith(("http://", "https://")):
        return input_path

    print("[*] URL detected (YouTube or other), downloading with yt-dlp...")
    out_template = os.path.join(workdir, "source.%(ext)s")

    # Cap resolution so we don't pull a huge 4K file just to cut a few short clips.
    fmt = f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best"

    # Print the title first so you can confirm it grabbed the right video.
    try:
        title_result = subprocess.run(
            ["yt-dlp", "--get-title", input_path],
            capture_output=True, text=True, check=True,
        )
        print(f"    Title: {title_result.stdout.strip()}")
    except subprocess.CalledProcessError:
        pass  # not fatal, just skip the preview

    subprocess.run(
        ["yt-dlp", "-f", fmt, "--merge-output-format", "mp4", "-o", out_template, input_path],
        check=True,
    )
    for f in os.listdir(workdir):
        if f.startswith("source."):
            return os.path.join(workdir, f)
    raise RuntimeError("Download finished but no output file was found.")


def get_duration_seconds(video_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def detect_scenes(video_path: str):
    """Returns list of (start_seconds, end_seconds) for each detected scene."""
    print("[*] Detecting scenes (this scans the whole video once)...")
    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=27.0))
    scene_manager.detect_scenes(video, show_progress=True)
    scene_list = scene_manager.get_scene_list()
    return [(s.get_seconds(), e.get_seconds()) for s, e in scene_list]


def pick_scenes_across_timeline(scenes, total_duration, num_clips):
    """Bucket the timeline into num_clips segments and pick one scene per bucket."""
    if not scenes:
        return []

    bucket_size = total_duration / num_clips
    chosen = []
    used_indices = set()

    for i in range(num_clips):
        bucket_start = i * bucket_size
        bucket_end = bucket_start + bucket_size

        # candidate scenes whose start falls in this bucket
        candidates = [
            idx for idx, (s, e) in enumerate(scenes)
            if bucket_start <= s < bucket_end and idx not in used_indices
        ]
        if not candidates:
            # fall back to nearest unused scene to bucket center
            center = (bucket_start + bucket_end) / 2
            candidates = sorted(
                (idx for idx in range(len(scenes)) if idx not in used_indices),
                key=lambda idx: abs(scenes[idx][0] - center),
            )
        if not candidates:
            continue

        idx = candidates[len(candidates) // 2]  # middle-ish candidate, not always first
        used_indices.add(idx)
        chosen.append(scenes[idx])

    return chosen


def extract_clip(video_path: str, start: float, length: float, out_path: str):
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", str(start), "-i", video_path,
            "-t", str(length),
            "-c:v", "libx264", "-c:a", "aac",
            "-preset", "fast", "-loglevel", "error",
            out_path,
        ],
        check=True,
    )


def pick_random_windows(usable_start, usable_end, num_clips, min_len, max_len):
    """Split runtime into num_clips segments and pick one random timestamp in each."""
    usable_duration = usable_end - usable_start
    seg_len = usable_duration / num_clips
    windows = []
    for i in range(num_clips):
        seg_start = usable_start + i * seg_len
        seg_end = seg_start + seg_len
        # leave room so a max-length clip still fits inside the segment
        latest_start = max(seg_end - max_len, seg_start)
        clip_start = random.uniform(seg_start, latest_start) if latest_start > seg_start else seg_start
        clip_len = random.uniform(min_len, max_len)
        windows.append((clip_start, clip_start + clip_len))
    return windows


def main():
    parser = argparse.ArgumentParser(description="Extract short clips from a movie.")
    parser.add_argument("--input", required=True, help="Local video file path or URL")
    parser.add_argument("--num-clips", type=int, default=12, help="How many clips to produce (10-15 typical)")
    parser.add_argument("--min-len", type=float, default=5.0, help="Minimum clip length in seconds")
    parser.add_argument("--max-len", type=float, default=10.0, help="Maximum clip length in seconds")
    parser.add_argument("--output-dir", default="clips", help="Folder to save clips into")
    parser.add_argument("--skip-start", type=float, default=60.0, help="Seconds to skip at the start (intro/credits)")
    parser.add_argument("--skip-end", type=float, default=60.0, help="Seconds to skip at the end (credits)")
    parser.add_argument("--mode", choices=["random", "scene"], default="random",
                         help="'random' = fast, purely random timestamps (default). "
                              "'scene' = snap to detected scene cuts (needs scenedetect).")
    parser.add_argument("--max-height", type=int, default=1080,
                         help="Max video resolution to download for URL/YouTube input (default 1080p)")
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Clips will be saved to: {output_dir}")

    with tempfile.TemporaryDirectory() as tmp:
        video_path = download_if_url(args.input, tmp, max_height=args.max_height)

        total_duration = get_duration_seconds(video_path)
        print(f"[*] Video duration: {total_duration/60:.1f} min")

        usable_start = args.skip_start
        usable_end = total_duration - args.skip_end

        if args.mode == "random":
            print("[*] Mode: random — picking random timestamps, no scene detection needed.")
            chosen = pick_random_windows(usable_start, usable_end, args.num_clips, args.min_len, args.max_len)
        else:
            if open_video is None:
                sys.exit("scenedetect is not installed. Run: pip install scenedetect[opencv] --break-system-packages")
            usable_duration = max(usable_end - usable_start, 1.0)
            scenes = detect_scenes(video_path)
            scenes = [(s, e) for s, e in scenes if usable_start <= s <= usable_end]
            print(f"[*] {len(scenes)} usable scenes found")
            chosen = pick_scenes_across_timeline(scenes, usable_duration, args.num_clips)
            if not chosen:
                print("[!] Scene detection found nothing usable — falling back to random sampling.")
                chosen = pick_random_windows(usable_start, usable_end, args.num_clips, args.min_len, args.max_len)

        print(f"[*] Extracting {len(chosen)} clips...")
        for i, (win_start, win_end) in enumerate(chosen, start=1):
            if args.mode == "random":
                clip_start, clip_len = win_start, (win_end - win_start)
            else:
                scene_len = max(win_end - win_start, 1.0)
                clip_len = min(random.uniform(args.min_len, args.max_len), scene_len)
                latest_start = max(win_end - clip_len, win_start)
                clip_start = random.uniform(win_start, latest_start) if latest_start > win_start else win_start

            out_path = os.path.join(output_dir, f"clip_{i:02d}.mp4")
            os.makedirs(output_dir, exist_ok=True)  # re-confirm right before writing, just in case
            print(f"    clip_{i:02d}: {clip_start:.1f}s -> {clip_start+clip_len:.1f}s")
            try:
                extract_clip(video_path, clip_start, clip_len, out_path)
            except subprocess.CalledProcessError as e:
                print(f"    [!] Failed to extract clip {i}: {e}")

    print(f"\n[✓] Done. Clips saved in: {output_dir}/")


if __name__ == "__main__":
    main()
