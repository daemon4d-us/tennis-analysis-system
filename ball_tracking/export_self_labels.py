"""Turn verified tracker output back into training labels (self-training).

The Phase-1 checkpoint was trained on YOLO detections: sparse (~9% of frames),
and biased toward the easy frames YOLO could already handle. The result fires
confidently on a static net-post logo and misses the ball on ~a third of play
frames.

`smooth_track.py` output is a much better label source. It is dense where it
fires (2947 vs 326 YOLO labels on a 5-min clip) and, unlike a confidence
threshold, each point survived a global trajectory fit — a position is only
kept if it is consistent with the ball's motion several frames either side.
That is a far stronger correctness argument than "the detector was confident",
which we have already shown means nothing here (dropped frames average 0.993).

Self-training amplifies its own errors, so two guards:
  - only frames inside a tracked run of --min-run, so isolated picks that
    happened to fit two neighbours are excluded;
  - --yolo cross-checks against the independent original labels and reports
    agreement. Low agreement means the tracker drifted and the export should
    not be trusted — check it before training on the result.

On the net post specifically: we deliberately do NOT emit visible=0 for play
frames where the tracker found nothing. The ball is still somewhere in those
frames, so an all-zero heatmap target would be a lie that suppresses real
detections. The post gets its negative supervision implicitly instead — it
appears in nearly every play frame, and every positive's target is zero there,
so 2947 dense positives supervise it as background 9x more often than the 326
YOLO labels did.

Negatives come only from frames the play gate rejected AND that look nothing
like the play camera (--neg-sim), i.e. deep cutaways where no ball is in play.
The gate alone is too broad: it rejects mid-court close-ups where a player may
be holding a ball, and labelling those "no ball" teaches the wrong thing.

Output matches harvest_labels' schema so prepare_dataset.py consumes it as-is:
  <stem>_self_labels.csv       visible=1, from the smoothed track
  <stem>_self_neg_labels.csv   visible=0, deep cutaways

Usage:
  python -m ball_tracking.export_self_labels \
      --video inputs/clip.mp4 \
      --track ball_tracking/tracks/clip_smooth.csv \
      --play ball_tracking/tracks/clip_play.csv \
      --yolo ball_tracking/labels/clip_ball_labels.csv \
      --out-dir ball_tracking/labels
"""
import argparse
import csv
import os

import numpy as np


def load_track(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["x"]:
            out[int(r["frame"])] = (float(r["x"]), float(r["y"]), float(r["score"]))
    return out


def runs_of(frames, min_run):
    """Frames belonging to a contiguous tracked run of at least min_run."""
    frames = sorted(frames)
    keep, cur = [], []
    for f in frames:
        if cur and f == cur[-1] + 1:
            cur.append(f)
        else:
            if len(cur) >= min_run:
                keep.extend(cur)
            cur = [f]
    if len(cur) >= min_run:
        keep.extend(cur)
    return keep


def agreement(track, yolo_csv, tol):
    """Do self-labels land where the independent YOLO labels did?"""
    if not yolo_csv or not os.path.exists(yolo_csv):
        return None
    ys = {}
    for r in csv.DictReader(open(yolo_csv)):
        if int(r["visible"]) == 1:
            ys[int(r["frame"])] = (float(r["x"]), float(r["y"]))
    both = [f for f in track if f in ys]
    if not both:
        return (0, 0, float("nan"))
    d = np.array([np.hypot(track[f][0] - ys[f][0], track[f][1] - ys[f][1])
                  for f in both])
    return (len(both), int((d <= tol).sum()), float(np.median(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="source video (goes in the clip column)")
    ap.add_argument("--track", required=True, help="smoothed track CSV")
    ap.add_argument("--play", required=True, help="play-state CSV")
    ap.add_argument("--yolo", default=None, help="original YOLO labels, for cross-check")
    ap.add_argument("--out-dir", default="ball_tracking/labels")
    ap.add_argument("--min-run", type=int, default=5,
                    help="drop tracked runs shorter than this")
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every Nth frame within a run; adjacent frames are "
                         "near-duplicates, so this cuts samples not information")
    ap.add_argument("--tol", type=float, default=12.0,
                    help="px tolerance for the YOLO agreement check")
    ap.add_argument("--neg-sim", type=float, default=0.25,
                    help="non-play frames below this play-camera similarity become negatives")
    ap.add_argument("--neg-stride", type=int, default=10)
    # NB: the default --max-neg used to bind on every long clip, yielding 3%
    # negatives against 28% in the bootstrap dataset. Absence supervision is
    # exactly what this model lacks, so keep an eye on the ratio.
    ap.add_argument("--max-neg", type=int, default=800)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    track = load_track(args.track)
    play = {int(r["frame"]): (int(r["play"]), float(r["sim"]))
            for r in csv.DictReader(open(args.play))}

    kept = runs_of(track.keys(), args.min_run)
    print(f"tracked={len(track)}  kept in runs>={args.min_run}: {len(kept)} "
          f"({100*len(kept)/max(len(track),1):.1f}%)")
    if args.stride > 1:
        # Consecutive frames inside a run are near-duplicates, so training on
        # all of them mostly buys epoch time. Striding does not shrink the
        # dataset on disk (prepare_dataset still extracts f-2,f-1,f, and those
        # windows overlap into the same contiguous range) — it cuts samples.
        strided, cur = [], []
        for f in kept:
            if cur and f == cur[-1] + 1:
                cur.append(f)
            else:
                strided.extend(cur[::args.stride])
                cur = [f]
        strided.extend(cur[::args.stride])
        kept = strided
        print(f"  stride {args.stride}: {len(kept)} positives")

    ag = agreement({f: track[f] for f in kept}, args.yolo, args.tol)
    if ag:
        n, hit, med = ag
        print(f"cross-check vs YOLO: {n} shared frames, "
              f"{hit} within {args.tol:.0f}px ({100*hit/max(n,1):.1f}%), "
              f"median offset {med:.1f}px")
        # The agreeing fraction is NOT a drift measure: disagreements here are
        # bimodal (within 2px, or >100px), and the gross ones are usually YOLO
        # firing on the net-post logo, not the tracker wandering. Measured on
        # one clip, 5.4% of all YOLO labels sit in a single 20px cell. Median
        # offset is the honest drift signal — drift moves the whole
        # distribution, label noise only adds a tail.
        if med > args.tol:
            print(f"  WARNING: median offset {med:.1f}px exceeds tolerance — the "
                  "tracker may have drifted; inspect before training on this export")
        elif n and hit / n < 0.8:
            print(f"  note: {100*(1-hit/max(n,1)):.0f}% gross disagreements but median "
                  f"{med:.1f}px — consistent with YOLO label noise, not drift. "
                  "Spot-check a few before trusting either source.")

    pos_csv = os.path.join(args.out_dir, f"{stem}_self_labels.csv")
    with open(pos_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame", "x", "y", "visible", "conf"])
        for fr in sorted(kept):
            x, y, s = track[fr]
            w.writerow([args.video, fr, round(x, 2), round(y, 2), 1, round(s, 4)])
    print(f"-> {pos_csv}  ({len(kept)} positives)")

    negs = [f for f, (p, sim) in sorted(play.items())
            if not p and sim < args.neg_sim and f % args.neg_stride == 0 and f >= 2]
    negs = negs[:args.max_neg]
    neg_csv = os.path.join(args.out_dir, f"{stem}_self_neg_labels.csv")
    with open(neg_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame", "x", "y", "visible", "conf"])
        for fr in negs:
            w.writerow([args.video, fr, 0, 0, 0, 0.0])
    print(f"-> {neg_csv}  ({len(negs)} negatives, sim<{args.neg_sim})")


if __name__ == "__main__":
    main()
