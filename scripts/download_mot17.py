"""Download official MOT17 labels, FRCNN preview videos, and TrackEval."""

from __future__ import annotations

import argparse
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "mot17"
THIRD_PARTY_DIR = ROOT / "third_party"

LABELS_URL = "https://motchallenge.net/data/MOT17Labels.zip"
VIDEO_URL_TEMPLATE = "https://motchallenge.net/sequenceVideos/{seq}-FRCNN-raw.webm"
TRACKEVAL_REPO = "https://github.com/JonathonLuiten/TrackEval.git"

DEFAULT_SEQUENCES = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-11"]


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest} already exists ({dest.stat().st_size} bytes)")
        return
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
        while chunk := resp.read(1024 * 256):
            f.write(chunk)
    print(f"[ok] {dest} ({dest.stat().st_size} bytes)")


def ensure_labels() -> None:
    zip_path = DATA_DIR / "MOT17Labels.zip"
    labels_dir = DATA_DIR / "MOT17Labels"
    download_file(LABELS_URL, zip_path)
    if not (labels_dir / "train").exists():
        print(f"[extract] {zip_path} -> {labels_dir}")
        labels_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(labels_dir)
        print("[ok] extracted MOT17Labels")
    else:
        print(f"[skip] {labels_dir / 'train'} already extracted")


def ensure_videos(sequences: list[str]) -> None:
    videos_dir = DATA_DIR / "videos"
    for seq in sequences:
        url = VIDEO_URL_TEMPLATE.format(seq=seq)
        dest = videos_dir / f"{seq}-FRCNN-raw.webm"
        download_file(url, dest)


def ensure_trackeval() -> None:
    te_dir = THIRD_PARTY_DIR / "TrackEval"
    if te_dir.exists():
        print(f"[skip] {te_dir} already exists")
        return
    THIRD_PARTY_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[clone] {TRACKEVAL_REPO} -> {te_dir}")
    subprocess.run(
        ["git", "clone", "--depth", "1", TRACKEVAL_REPO, str(te_dir)],
        check=True,
    )
    print("[ok] cloned TrackEval")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=DEFAULT_SEQUENCES,
        help="MOT17 sequence base names (e.g., MOT17-02 MOT17-05)",
    )
    args = parser.parse_args()
    ensure_labels()
    ensure_videos(args.sequences)
    ensure_trackeval()


if __name__ == "__main__":
    main()
