"""Run a trained TrackNet over a video -> dense ball track.

Produces a CSV [frame, x, y, score] (x,y in source pixels; NaN when the ball is
below --thresh) and optionally an overlay video for eyeballing coverage.

  python -m ball_tracking.infer --ckpt ball_tracking/runs/tracknet_v1/best.pt \
      --video inputs/sample2_trimmed.mp4 --out-csv ball_tracking/tracks/sample2.csv \
      --overlay ball_tracking/tracks/sample2_overlay.mp4
"""
import argparse
import csv
import os

import cv2
import numpy as np
import torch

from ball_tracking.tracknet import TrackNet, heatmap_to_xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--res", type=int, nargs=2, default=[288, 512])
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--overlay", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    H, W = args.res
    model = TrackNet().to(device).eval()
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"])

    cap = cv2.VideoCapture(args.video)
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if args.overlay:
        os.makedirs(os.path.dirname(args.overlay) or ".", exist_ok=True)
        writer = cv2.VideoWriter(args.overlay, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    buf = []  # last up-to-3 resized RGB frames
    n_hit = 0
    idx = 0
    with open(args.out_csv, "w", newline="") as f, torch.no_grad():
        wr = csv.writer(f); wr.writerow(["frame", "x", "y", "score"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            buf.append(small)
            if len(buf) > 3:
                buf.pop(0)
            x = y = None
            score = 0.0
            if len(buf) == 3:
                inp = np.concatenate(buf, axis=2).astype(np.float32) / 255.0
                inp = torch.from_numpy(inp).permute(2, 0, 1)[None].to(device)
                prob = torch.sigmoid(model(inp))[0, 0]
                x, y, score = heatmap_to_xy(prob, ow, oh, args.thresh)
            wr.writerow([idx, "" if x is None else round(x, 2),
                         "" if y is None else round(y, 2), round(score, 4)])
            if x is not None:
                n_hit += 1
            if writer is not None:
                if x is not None:
                    cv2.circle(frame, (int(x), int(y)), 8, (0, 255, 255), 2)
                writer.write(frame)
            idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    print(f"{args.video}: ball found in {n_hit}/{idx} frames ({100*n_hit/max(idx,1):.1f}%) -> {args.out_csv}")


if __name__ == "__main__":
    main()
