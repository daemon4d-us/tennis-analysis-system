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

from ball_tracking.tracknet import TrackNet, heatmap_peaks, heatmap_to_xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--res", type=int, nargs=2, default=[288, 512])
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--overlay", default=None)
    ap.add_argument("--cand-csv", default=None,
                    help="also write top-k heatmap peaks per frame, for smooth_track")
    ap.add_argument("--topk", type=int, default=20, help="peaks per frame for --cand-csv")
    ap.add_argument("--nms-radius", type=int, default=14,
                    help="suppression box radius in heatmap px; too small and all "
                         "k peaks come from one blob instead of k hypotheses")
    ap.add_argument("--half", action="store_true",
                    help="fp16 inference (~2x faster on consumer GPUs; measured "
                         "38->74 fps on a 4060). Batching does NOT help: this "
                         "U-Net runs at full resolution and is already compute-"
                         "bound at batch 1, where larger batches measured slower.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    H, W = args.res
    model = TrackNet().to(device).eval()
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"])
    half = args.half and device == "cuda"
    if half:
        model = model.half()

    cap = cv2.VideoCapture(args.video)
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if args.overlay:
        os.makedirs(os.path.dirname(args.overlay) or ".", exist_ok=True)
        writer = cv2.VideoWriter(args.overlay, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    cf = cwr = None
    if args.cand_csv:
        os.makedirs(os.path.dirname(args.cand_csv) or ".", exist_ok=True)
        cf = open(args.cand_csv, "w", newline="")
        cwr = csv.writer(cf); cwr.writerow(["frame", "cand", "x", "y", "score"])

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
                if half:
                    inp = inp.half()
                # peak-picking downstream is float32; fp16 only affects the forward
                prob = torch.sigmoid(model(inp))[0, 0].float()
                x, y, score = heatmap_to_xy(prob, ow, oh, args.thresh)
                if cwr is not None:
                    for ci, (cx, cy, cs) in enumerate(
                            heatmap_peaks(prob, ow, oh, args.topk, args.nms_radius)):
                        cwr.writerow([idx, ci, round(cx, 2), round(cy, 2), round(cs, 4)])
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
    if cf is not None:
        cf.close()
        print(f"candidates (top-{args.topk}) -> {args.cand_csv}")
    print(f"{args.video}: ball found in {n_hit}/{idx} frames ({100*n_hit/max(idx,1):.1f}%) -> {args.out_csv}")


if __name__ == "__main__":
    main()
