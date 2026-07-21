"""Label each frame as wide-play-camera vs anything else, and gate a ball track.

TrackNet emits a confident peak on almost every frame, including frames with no
ball in them at all — player close-ups, crowd cutaways, the YouTube outro card.
Those false positives inflate coverage and, worse, manufacture spurious local
maxima that a bounce-candidate proposer would happily pick up. So we need to
know which frames are actually play.

The wide play camera is, by a wide margin, the most-repeated shot in a match or
highlights package. That makes it findable with no labels at all: describe every
frame cheaply, then seek the dominant mode of those descriptors. The mode *is*
the play camera. Everything far from it is a cutaway.

We reuse `harvest_negatives.small_gray` as the descriptor so the similarity
scale here means the same thing it does during negative mining.

Raw per-frame decisions flicker (a player crossing frame, a brief graphic), so
we smooth with hysteresis plus a minimum segment length — a rally is seconds
long, never 3 frames.

Usage:
  # label frames
  python -m ball_tracking.play_state --video inputs/clip.mp4 \
      --out-csv ball_tracking/tracks/clip_play.csv

  # label, and gate an existing track (reports honest play-frame recall)
  python -m ball_tracking.play_state --video inputs/clip.mp4 \
      --out-csv ball_tracking/tracks/clip_play.csv \
      --track ball_tracking/tracks/clip.csv \
      --out-track ball_tracking/tracks/clip_gated.csv
"""
import argparse
import csv
import os

import cv2
import numpy as np
from tqdm import tqdm

from ball_tracking.harvest_negatives import small_gray

SMALL_WH = (64, 36)  # must match small_gray's internal resize


def sample_descriptors(cap, stride, cap_n, total):
    """Pass 1: cheap strided sample of frame descriptors (grab-skip between)."""
    desc, frames = [], []
    idx = 0
    with tqdm(total=total, desc="  sample", unit="f", leave=False) as bar:
        while len(desc) < cap_n:
            if idx % stride:
                if not cap.grab():
                    break
                idx += 1
                bar.update(1)
                continue
            ok, fr = cap.read()
            if not ok:
                break
            desc.append(small_gray(fr))
            frames.append(idx)
            idx += 1
            bar.update(1)
    return np.array(desc, dtype=np.float32), np.array(frames)


def dominant_mode(desc, sim_thresh=0.5):
    """Reference descriptor for the most-repeated shot.

    Descriptors are unit-norm, so desc @ desc.T is a cosine similarity matrix.
    A frame's "support" is how many other sampled frames look like it; the play
    camera recurs far more than any single cutaway, so the best-supported frame
    sits inside it. Average that frame's supporters for a denoised reference.
    """
    if len(desc) == 0:
        return None, 0.0
    sim = desc @ desc.T
    support = (sim > sim_thresh).sum(1)
    seed = int(np.argmax(support))
    members = sim[seed] > sim_thresh
    ref = desc[members].mean(0)
    n = float(np.linalg.norm(ref))
    ref = ref / n if n > 1e-6 else ref
    return ref, float(members.mean())


def score_frames(cap, ref, total):
    """Pass 2: per-frame similarity to the play reference, and motion energy."""
    sims, motion = [], []
    prev = None
    with tqdm(total=total, desc="  score", unit="f", leave=False) as bar:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            sims.append(float(np.dot(ref, small_gray(fr))))
            g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY),
                           SMALL_WH).astype(np.float32)
            motion.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
            prev = g
            bar.update(1)
    return np.array(sims), np.array(motion)


def hysteresis(sims, hi, lo):
    """Enter play only when clearly play; leave only when clearly not.

    A single threshold chatters on frames sitting right at it. Two thresholds
    make brief dips (a player filling frame mid-rally) not end the segment.
    """
    out = np.zeros(len(sims), dtype=bool)
    on = False
    for i, s in enumerate(sims):
        if on:
            on = s > lo
        else:
            on = s > hi
        out[i] = on
    return out


def enforce_min_len(flags, min_len):
    """Drop play/non-play runs shorter than min_len — rallies aren't 3 frames."""
    flags = flags.copy()
    n = len(flags)
    i = 0
    while i < n:
        j = i
        while j < n and flags[j] == flags[i]:
            j += 1
        if j - i < min_len and not (i == 0 and j == n):
            flags[i:j] = not flags[i]
        i = j
    return flags


def runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-csv", required=True, help="per-frame [frame,sim,motion,play]")
    ap.add_argument("--stride", type=int, default=10, help="pass-1 sampling stride")
    ap.add_argument("--sample-cap", type=int, default=1200,
                    help="max descriptors for mode-seeking (bounds the NxN sim matrix)")
    ap.add_argument("--mode-sim", type=float, default=0.5,
                    help="similarity that counts as 'same shot' when mode-seeking")
    ap.add_argument("--hi", type=float, default=0.55, help="enter-play similarity")
    ap.add_argument("--lo", type=float, default=0.40, help="leave-play similarity")
    ap.add_argument("--min-len", type=int, default=25, help="min run length (frames)")
    ap.add_argument("--track", default=None, help="ball track CSV to gate")
    ap.add_argument("--out-track", default=None, help="where to write the gated track")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    desc, _ = sample_descriptors(cap, args.stride, args.sample_cap, total)
    ref, frac = dominant_mode(desc, args.mode_sim)
    if ref is None:
        raise SystemExit("no frames sampled")
    print(f"reference shot: {100*frac:.1f}% of {len(desc)} sampled frames")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    sims, motion = score_frames(cap, ref, total)
    cap.release()

    play = enforce_min_len(hysteresis(sims, args.hi, args.lo), args.min_len)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "sim", "motion", "play"])
        for i, (s, m, p) in enumerate(zip(sims, motion, play)):
            w.writerow([i, round(s, 4), round(m, 3), int(p)])

    segs = runs(play)
    long_segs = [(a, b) for a, b in segs if b - a + 1 >= fps]
    print(f"frames={len(play)}  play={play.sum()} ({100*play.mean():.1f}%)  "
          f"segments={len(segs)} (>={fps:.0f}f: {len(long_segs)})")
    if segs:
        lens = np.array([b - a + 1 for a, b in segs])
        print(f"segment length: median={np.median(lens):.0f}f "
              f"max={lens.max()}f ({lens.max()/fps:.1f}s)")
    print(f"-> {args.out_csv}")

    if args.track:
        gate_track(args.track, args.out_track, play)


def gate_track(track_csv, out_csv, play):
    rows = list(csv.DictReader(open(track_csv)))
    n = min(len(rows), len(play))
    kept = dropped = 0
    out = []
    for i in range(n):
        r = dict(rows[i])
        had = bool(r["x"])
        if not play[i]:
            r["x"] = r["y"] = ""
            r["score"] = "0.0"
            if had:
                dropped += 1
        elif had:
            kept += 1
        out.append(r)

    n_play = int(play[:n].sum())
    print(f"\ngating {track_csv}:")
    print(f"  detections kept (in play)     : {kept}")
    print(f"  detections dropped (non-play) : {dropped}")
    print(f"  play frames                   : {n_play} ({100*n_play/max(n,1):.1f}% of clip)")
    # NB: coverage, not recall. This counts frames where a peak was emitted, not
    # frames where the peak is on the ball — the tracker still locks onto net
    # posts and line intersections mid-rally. Comparing this to the 28% YOLO
    # baseline would repeat exactly that error. Real recall needs hand labels.
    print(f"  play-frame coverage           : {100*kept/max(n_play,1):.1f}% "
          "(peak emitted; NOT verified on-ball)")

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["frame", "x", "y", "score"])
            w.writeheader()
            w.writerows(out)
        print(f"  -> {out_csv}")


if __name__ == "__main__":
    main()
