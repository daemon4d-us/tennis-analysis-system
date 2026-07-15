"""Bootstrap TrackNet training labels from the existing YOLO ball detector.

The YOLO ball model (models/best.pt) has low recall (~28% of frames) but high
precision when it *does* fire. We harvest its high-confidence detections across
clips as (frame, x, y) ball-position labels. TrackNet then learns to densify
these using the 3-frame motion cue, catching the ball in frames YOLO missed.

Output: one CSV per clip with columns [clip, frame, x, y, visible, conf].
`visible=1` for every harvested detection. (Negatives -- visible=0 rows for
frames with no ball, e.g. cutaways -- can be appended later to teach absence.)

Usage:
  python -m ball_tracking.harvest_labels --videos inputs/sample2_trimmed.mp4 \
      --model models/best.pt --conf 0.5 --out-dir ball_tracking/labels
"""
import argparse
import csv
import os

import cv2
from tqdm import tqdm
from ultralytics import YOLO


def harvest(video_path, model, conf, out_dir, stride=1, max_frames=None):
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    out_csv = os.path.join(out_dir, f"{stem}_ball_labels.csv")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if max_frames is not None and total is not None:
        total = min(total, max_frames)

    n_det = n_seen = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame", "x", "y", "visible", "conf"])
        idx = 0
        with tqdm(total=total, desc=f"harvest {stem}", unit="f") as bar:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                # Only decode+detect on sampled frames; grab() skips the rest cheaply.
                if idx % stride != 0:
                    if not cap.grab():
                        break
                    idx += 1
                    bar.update(1)
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                n_seen += 1
                res = model.predict(frame, conf=conf, verbose=False)[0]
                if len(res.boxes):
                    # highest-confidence ball box this frame
                    b = max(res.boxes, key=lambda b: float(b.conf))
                    x1, y1, x2, y2 = b.xyxy.tolist()[0]
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    w.writerow([video_path, idx, round(cx, 2), round(cy, 2), 1, round(float(b.conf), 4)])
                    n_det += 1
                idx += 1
                bar.update(1)
    cap.release()
    print(f"  {stem}: {n_det}/{n_seen} sampled frames labeled "
          f"({100*n_det/max(n_seen,1):.1f}%), stride={stride} -> {out_csv}")
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--model", default="models/best.pt")
    ap.add_argument("--conf", type=float, default=0.5, help="min YOLO confidence for a label")
    ap.add_argument("--stride", type=int, default=1, help="detect on every Nth frame")
    ap.add_argument("--max-frames", type=int, default=None, help="cap frames scanned per video")
    ap.add_argument("--out-dir", default="ball_tracking/labels")
    args = ap.parse_args()

    model = YOLO(args.model)
    for v in args.videos:
        harvest(v, model, args.conf, args.out_dir, stride=args.stride, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
