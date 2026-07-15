"""Mine clean ball-free (visible=0) negative frames to teach TrackNet absence.

Trained only on positives, TrackNet always emits a peak somewhere. Negatives
teach it to output an empty heatmap when no ball is present.

Safe negatives = "deep cutaways": crowd / player close-up / graphics / changeover
frames that look nothing like the match's play camera. We detect them by low
similarity to a reference built from the clip's own play frames (a ball
detection => a play frame => a good reference). Two guards avoid false negatives:
  - strict similarity threshold, so court-angle *replays* (which DO show a ball)
    stay above it and are excluded;
  - skip any frame within `--guard` frames of a positive, so in-rally frames
    where the ball was merely missed by YOLO aren't mislabeled absent.

Output: <clip>_neg_labels.csv with the same schema as harvest_labels
([clip, frame, x, y, visible, conf]) but visible=0. prepare_dataset globs it in.

Usage:
  python -m ball_tracking.harvest_negatives --videos inputs/*.mp4 \
      --labels-dir ball_tracking/labels --stride 15 --sim-thresh 0.25 \
      --max-neg 1500 --out-dir ball_tracking/labels
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def small_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (64, 36)).astype(np.float32).ravel()
    s -= s.mean()
    n = float(np.linalg.norm(s))
    return s / n if n > 1e-6 else s


def build_reference(cap, pos_frames, k=6):
    """Average small-gray of up to k positive (play-camera) frames."""
    picks = np.linspace(0, len(pos_frames) - 1, min(k, len(pos_frames))).astype(int)
    accum = None
    for pi in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos_frames[pi]))
        ok, fr = cap.read()
        if not ok:
            continue
        g = small_gray(fr)
        accum = g if accum is None else accum + g
    if accum is None:
        return None
    n = float(np.linalg.norm(accum))
    return accum / n if n > 1e-6 else accum


def harvest_neg(video, pos_frames, stride, sim_thresh, guard, max_neg, max_frames, out_dir):
    stem = os.path.splitext(os.path.basename(video))[0]
    out_csv = os.path.join(out_dir, f"{stem}_neg_labels.csv")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"  WARN cannot open {video}")
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if max_frames and total:
        total = min(total, max_frames)

    ref = build_reference(cap, pos_frames)
    if ref is None:
        print(f"  {stem}: no positives to anchor a reference, skipping")
        cap.release()
        return None
    pos_sorted = np.array(sorted(pos_frames))

    def near_positive(i):
        j = np.searchsorted(pos_sorted, i)
        for c in (j - 1, j):
            if 0 <= c < len(pos_sorted) and abs(int(pos_sorted[c]) - i) <= guard:
                return True
        return False

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n_neg = 0
    idx = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame", "x", "y", "visible", "conf"])
        with tqdm(total=total, desc=f"neg {stem}", unit="f") as bar:
            while True:
                if (max_frames and idx >= max_frames) or n_neg >= max_neg:
                    break
                if idx % stride != 0 or idx < 2 or near_positive(idx):
                    if not cap.grab():
                        break
                    idx += 1
                    bar.update(1)
                    continue
                ok, fr = cap.read()
                if not ok:
                    break
                sim = float(np.dot(ref, small_gray(fr)))
                if sim < sim_thresh:
                    w.writerow([video, idx, 0, 0, 0, 0.0])
                    n_neg += 1
                idx += 1
                bar.update(1)
    cap.release()
    print(f"  {stem}: {n_neg} negatives (sim<{sim_thresh}) -> {out_csv}")
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--labels-dir", default="ball_tracking/labels", help="where *_ball_labels.csv live")
    ap.add_argument("--stride", type=int, default=15, help="sample every Nth frame")
    ap.add_argument("--sim-thresh", type=float, default=0.25, help="below this = deep cutaway (negative)")
    ap.add_argument("--guard", type=int, default=50, help="skip frames within N of a positive")
    ap.add_argument("--max-neg", type=int, default=1500, help="cap negatives per video")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", default="ball_tracking/labels")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vids = [p for pat in args.videos for p in glob.glob(pat)]
    for v in vids:
        stem = os.path.splitext(os.path.basename(v))[0]
        pos_csv = os.path.join(args.labels_dir, f"{stem}_ball_labels.csv")
        if not os.path.exists(pos_csv):
            print(f"  {stem}: no positives CSV ({pos_csv}), skipping")
            continue
        pos = pd.read_csv(pos_csv)["frame"].tolist()
        if not pos:
            print(f"  {stem}: empty positives, skipping")
            continue
        harvest_neg(v, pos, args.stride, args.sim_thresh, args.guard,
                    args.max_neg, args.max_frames, args.out_dir)


if __name__ == "__main__":
    main()
