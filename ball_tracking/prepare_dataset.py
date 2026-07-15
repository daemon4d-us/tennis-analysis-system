"""Turn harvested labels + videos into a train-ready frame dataset.

For every labeled frame f (with f>=2) we extract the triplet (f-2, f-1, f),
resized to the training resolution, as JPEGs. This is a single *sequential*
decode per clip (fast, no per-frame seeking) and yields a folder that reads
quickly during training and is easy to upload to a cloud box -- no video decode
or seeking on the training host.

Output layout:
  <out>/frames/<clip_stem>/<frame>.jpg      (resized to --res)
  <out>/manifest.csv  columns [clip_stem, frame, x, y, visible]   (x,y at --res)

Usage:
  python -m ball_tracking.prepare_dataset --labels ball_tracking/labels/*.csv \
      --res 288 512 --out ball_tracking/dataset
"""
import argparse
import csv
import glob
import os

import cv2
import pandas as pd
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="harvest CSV(s); globs ok")
    ap.add_argument("--res", type=int, nargs=2, default=[288, 512], help="H W")
    ap.add_argument("--out", default="ball_tracking/dataset")
    ap.add_argument("--append", action="store_true",
                    help="add to an existing dataset/manifest instead of overwriting "
                         "(e.g. to fold in negatives without re-extracting positives)")
    args = ap.parse_args()
    H, W = args.res

    csvs = [p for pat in args.labels for p in glob.glob(pat)]
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    frames_root = os.path.join(args.out, "frames")
    os.makedirs(frames_root, exist_ok=True)

    manifest_path = os.path.join(args.out, "manifest.csv")
    write_header = not (args.append and os.path.exists(manifest_path))
    manifest = open(manifest_path, "a" if args.append else "w", newline="")
    mw = csv.writer(manifest)
    if write_header:
        mw.writerow(["clip_stem", "frame", "x", "y", "visible"])
    n_samples = 0

    for clip, g in df.groupby("clip"):
        stem = os.path.splitext(os.path.basename(clip))[0]
        outdir = os.path.join(frames_root, stem)
        os.makedirs(outdir, exist_ok=True)
        g = g[g["frame"] >= 2]
        # frames we must extract = each labeled frame and its two predecessors
        needed = set()
        for f in g["frame"]:
            needed.update((f - 2, f - 1, f))
        cap = cv2.VideoCapture(clip)
        if not cap.isOpened():
            print(f"  WARN cannot open {clip}, skipping")
            continue
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sx, sy = W / ow, H / oh
        last = max(needed)
        idx = 0
        with tqdm(total=last + 1, desc=f"extract {stem}", unit="f") as bar:
            while idx <= last:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx in needed:
                    small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(os.path.join(outdir, f"{idx}.jpg"), small)
                idx += 1
                bar.update(1)
        cap.release()
        # write manifest rows (labels scaled to res); triplet guaranteed extracted
        for r in g.itertuples():
            mw.writerow([stem, int(r.frame), round(r.x * sx, 2), round(r.y * sy, 2), int(r.visible)])
            n_samples += 1
    manifest.close()
    print(f"prepared {n_samples} samples -> {args.out}/manifest.csv")


if __name__ == "__main__":
    main()
