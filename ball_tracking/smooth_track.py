"""Pick the temporally coherent ball path from per-frame candidate peaks.

`infer.py` reports the heatmap argmax: the single highest-scoring blob, which is
not the same thing as the ball. On a 5-min clip, 16.6% of consecutive-frame
steps exceeded 5% of frame width even after non-play frames were gated out — a
speed no tennis ball reaches. Measured on that clip, one static location
(a net-post logo) accounted for 35% of all top-5 candidates.

Deciding per frame cannot fix this, so we choose the cheapest *sequence*: a
lower-scoring blob that continues the trajectory beats a high-scoring one that
would need the ball to teleport and come back. Three costs, each earning its
place against a specific observed failure:

  score    -log(peak)      prefer confident peaks
  static   occupancy       a ball never sits in one pixel for a whole rally,
                           so penalise candidates in locations that recur
                           across the clip. Without this the tracker locks
                           onto the net post: it is stationary, so it has zero
                           acceleration AND a high score, making it the
                           cheapest path under any purely-kinematic cost.
  accel    |p - predicted| deviation from constant-velocity prediction. NOT
                           raw displacement — penalising speed would make a
                           stationary distractor the cheapest path outright.

Plus a hard gate: no edge may imply a speed above --max-step. Edges may span up
to --max-gap frames, letting the path skip frames where the ball is occluded or
missed rather than being dragged onto a distractor to stay alive; the gate
widens with the gap, since a ball covers more ground in more frames.

Runs per play segment (from `play_state.py`) — one ball is in flight during a
rally, and no path should ever cross a cutaway.

Usage:
  python -m ball_tracking.smooth_track --cand ball_tracking/tracks/clip_cand.csv \
      --play ball_tracking/tracks/clip_play.csv \
      --out-csv ball_tracking/tracks/clip_smooth.csv --width 640
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np

INF = float("inf")


def load_candidates(path):
    """-> {frame: [(x, y, score), ...]} in descending score order."""
    cands = defaultdict(list)
    for r in csv.DictReader(open(path)):
        cands[int(r["frame"])].append(
            (float(r["x"]), float(r["y"]), float(r["score"])))
    return cands


def load_play(path):
    if not path:
        return None
    return {int(r["frame"]): int(r["play"]) for r in csv.DictReader(open(path))}


def occupancy_map(cands, frames, cell, w, h):
    """How often each cell hosts a candidate, over the frames considered.

    A real ball sweeps the court; a false peak sits still. Cells far above the
    typical occupancy are therefore static distractors, not the ball.
    """
    nx, ny = int(w / cell) + 1, int(h / cell) + 1
    grid = np.zeros((nx, ny), dtype=np.float32)
    n = 0
    for f in frames:
        cs = cands.get(f)
        if not cs:
            continue
        n += 1
        for x, y, _ in cs:
            grid[min(int(x / cell), nx - 1), min(int(y / cell), ny - 1)] += 1
    return (grid / max(n, 1)), cell, nx, ny


def occ_of(occ, cell, nx, ny, x, y):
    return float(occ[min(int(x / cell), nx - 1), min(int(y / cell), ny - 1)])


def segments_from_play(play, n_frames):
    if play is None:
        return [(0, n_frames - 1)]
    out, start = [], None
    for i in range(n_frames):
        p = play.get(i, 0)
        if p and start is None:
            start = i
        elif not p and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, n_frames - 1))
    return out


def track_segment(frames, cands, node_cost, max_step, max_gap,
                  w_accel, w_gap, restart, accel_scale=1.0):
    """Min-cost path over one segment. -> {frame: (x, y, score)}.

    State is (gap_in, i_prev, i_cur): the two most recent tracked candidates
    and the frame distance between them. That triple fixes the velocity, which
    is what the acceleration cost needs — a first-order state could not express
    "moving fast but smoothly" and would be indistinguishable from jitter.

    Every frame in the segment is paid for exactly once — by a node cost when
    tracked, or by w_gap when skipped. Without that, total cost would fall with
    path length and the cheapest path would always be the shortest one.
    """
    T = len(frames)
    nodes = [cands.get(f, []) for f in frames]
    P = [np.array([(x, y) for x, y, _ in nd], dtype=np.float64).reshape(-1, 2)
         for nd in nodes]
    NC = [np.array([node_cost(x, y, s) for x, y, s in nd]) for nd in nodes]

    by_end = defaultdict(dict)   # t -> {(g, i, j): cost}, paid through t
    back = {}                    # (t, g, i, j) -> predecessor key or None
    # prefix[t] = cheapest way to be paid through t, tracking or not. Lets a
    # tracklet resume after an arbitrarily long loss, not just --max-gap.
    prefix = [(0.0, None)] * T

    def relax(key, cost, prev):
        t, g, i, j = key
        if cost < by_end[t].get((g, i, j), INF):
            by_end[t][(g, i, j)] = cost
            back[key] = prev

    for t in range(T):
        for g in range(1, min(max_gap, t) + 1):
            p = t - g
            if not len(P[t]) or not len(P[p]):
                continue
            d = np.linalg.norm(P[t][None, :, :] - P[p][:, None, :], axis=2) / g
            ok = d <= max_step
            if not ok.any():
                continue
            gapc = w_gap * (g - 1)
            # seed a tracklet here, resuming from whatever came before
            base_c, base_k = prefix[p - 1] if p >= 1 else (0.0, None)
            for i, j in zip(*np.nonzero(ok)):
                relax((t, g, int(i), int(j)),
                      base_c + restart + NC[p][i] + NC[t][j] + gapc, base_k)
            # extend states that end at p — each carries its own velocity
            for (pg, pi, pj), c in by_end[p].items():
                v = (P[p][pj] - P[p - pg][pi]) / pg
                # err in % of frame width, so w_accel means the same thing at
                # any source resolution
                err = np.linalg.norm(P[t] - (P[p][pj] + v * g), axis=1) / g * accel_scale
                for j in np.nonzero(ok[pj])[0]:
                    relax((t, g, int(pj), int(j)),
                          c + NC[t][j] + w_accel * err[j] + gapc,
                          (p, pg, pi, pj))

        # cheapest state ending exactly at t, vs. paying a gap to get here
        cur = (INF, None)
        for (g, i, j), c in by_end[t].items():
            if c < cur[0]:
                cur = (c, (t, g, i, j))
        carry = (prefix[t - 1][0] + w_gap, prefix[t - 1][1]) if t >= 1 else (w_gap, None)
        prefix[t] = cur if cur[0] <= carry[0] else carry

    # finish by paying for any trailing untracked frames
    best_c, best_k = INF, None
    for t in range(T):
        for (g, i, j), c in by_end[t].items():
            tot = c + w_gap * (T - 1 - t)
            if tot < best_c:
                best_c, best_k = tot, (t, g, i, j)
    if best_k is None:
        return {}

    out, key = {}, best_k
    while key is not None:
        t, g, i, j = key
        out[frames[t]] = nodes[t][j]
        out[frames[t - g]] = nodes[t - g][i]
        key = back[key]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, help="candidates CSV from infer.py --cand-csv")
    ap.add_argument("--play", default=None, help="play-state CSV from play_state.py")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--width", type=int, required=True, help="source frame width, px")
    ap.add_argument("--height", type=int, default=None, help="source frame height (default width*9/16)")
    ap.add_argument("--max-step", type=float, default=0.09,
                    help="max ball travel per frame, as a fraction of frame width")
    ap.add_argument("--max-gap", type=int, default=3, help="max frames an edge may span")
    ap.add_argument("--w-score", type=float, default=1.0, help="weight on -log(peak)")
    ap.add_argument("--w-static", type=float, default=6.0, help="weight on cell occupancy")
    ap.add_argument("--w-accel", type=float, default=0.5,
                    help="weight on accel, per 1%% of frame width")
    ap.add_argument("--w-gap", type=float, default=1.0, help="cost per skipped frame")
    ap.add_argument("--restart", type=float, default=4.0, help="cost to start a new tracklet")
    ap.add_argument("--cell", type=float, default=0.03, help="occupancy cell, fraction of width")
    args = ap.parse_args()

    H = args.height or int(args.width * 9 / 16)
    cands = load_candidates(args.cand)
    play = load_play(args.play)
    n_frames = max(cands) + 1 if cands else 0
    if play:
        n_frames = max(n_frames, max(play) + 1)
    segs = segments_from_play(play, n_frames)
    play_frames = [f for a, b in segs for f in range(a, b + 1)]

    cell = args.cell * args.width
    occ, cell, nx, ny = occupancy_map(cands, play_frames, cell, args.width, H)
    print(f"occupancy: max cell={occ.max():.2f} candidates/frame, "
          f"median={np.median(occ[occ > 0]):.4f}")

    def node_cost(x, y, s):
        return (args.w_score * -np.log(max(s, 1e-6))
                + args.w_static * min(occ_of(occ, cell, nx, ny, x, y), 2.0))

    max_step_px = args.max_step * args.width
    track = {}
    for a, b in segs:
        track.update(track_segment(list(range(a, b + 1)), cands, node_cost,
                                   max_step_px, args.max_gap, args.w_accel,
                                   args.w_gap, args.restart,
                                   accel_scale=100.0 / args.width))

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "score"])
        for i in range(n_frames):
            if i in track:
                x, y, s = track[i]
                w.writerow([i, round(x, 2), round(y, 2), round(s, 4)])
            else:
                w.writerow([i, "", "", 0.0])

    print(f"segments={len(segs)}  play frames={len(play_frames)}")
    print(f"tracked={len(track)} ({100*len(track)/max(len(play_frames),1):.1f}% of play frames)")
    print(f"-> {args.out_csv}")


if __name__ == "__main__":
    main()
