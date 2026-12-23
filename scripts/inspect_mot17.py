"""Verify MOT17 seqinfo.ini compatibility with downloaded preview videos."""

from __future__ import annotations

import configparser
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
LABELS_DIR = ROOT / "data" / "mot17" / "MOT17Labels" / "train"
VIDEOS_DIR = ROOT / "data" / "mot17" / "videos"


def main() -> None:
    for seq in ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-11"]:
        ini_path = LABELS_DIR / f"{seq}-FRCNN" / "seqinfo.ini"
        vid_path = VIDEOS_DIR / f"{seq}-FRCNN-raw.webm"
        ini = configparser.ConfigParser()
        ini.read(ini_path)
        s = ini["Sequence"]

        cap = cv2.VideoCapture(str(vid_path))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vfps = cap.get(cv2.CAP_PROP_FPS)
        cnt = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            cnt += 1
        cap.release()

        sw, sh, sl, sfps = (
            int(s["imWidth"]),
            int(s["imHeight"]),
            int(s["seqLength"]),
            float(s["frameRate"]),
        )
        scale_x = sw / vw if vw else 0.0
        scale_y = sh / vh if vh else 0.0
        print(
            f"{seq}: seq=({sw}x{sh}, frames={sl}, fps={sfps:.1f}) | "
            f"video=({vw}x{vh}, prop_frames={vf}, actual_frames={cnt}, fps={vfps:.2f}) | "
            f"scale=({scale_x:.3f}, {scale_y:.3f})"
        )


if __name__ == "__main__":
    main()
