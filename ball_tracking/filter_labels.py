"""Strip static false positives from the bootstrap YOLO labels.

The YOLO ball detector fires on things that are round, white and static — most
persistently a net-post sponsor logo. Because those detections land on the same
pixels every time while real ball positions sweep the court, the logo ends up
the single most-labelled *location* in the training set (5.4% of all 19,095
labels sit in one 20px cell per clip, 22.7% on the worst). That is very likely
why the Phase-1 checkpoint learned to fire on it.

Discriminator: positional repetition. A real ball rarely lands within a few
pixels of another labelled position; a static object does it constantly. For
each label we count neighbours within --radius and drop it when that count
exceeds --thresh as a fraction of the clip's labels (a fraction, not an
absolute, because clips differ hugely in label count).

Validated against the velocity-gated tracker on a clip where the ground truth
is known — labels the tracker contradicts by >100px, having verified by eye
that the tracker is on the ball there. Recall 1.00 (all 33 caught), precision
0.89 (4 of 200 correct labels lost). Results are identical for any threshold
from 0.02 to 0.20 because the statistic is bimodal, so the exact value does
not matter much; --min-count guards small clips where a few coincidences
would otherwise clear the fraction.

Output: <stem>_ballclean_labels.csv, same schema. The input is left untouched.

Usage:
  python -m ball_tracking.filter_labels --labels 'ball_tracking/labels/*_ball_labels.csv'
  python -m ball_tracking.filter_labels --labels '...' --dry-run
"""
import argparse
import csv
import glob
import os

import numpy as np


def flag_static(rows, radius, thresh, min_count):
    """-> boolean mask, True = drop as a static false positive."""
    vis = [i for i, r in enumerate(rows) if int(r["visible"]) == 1]
    mask = np.zeros(len(rows), dtype=bool)
    if len(vis) < 2:
        return mask
    P = np.array([(float(rows[i]["x"]), float(rows[i]["y"])) for i in vis])
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    nb = (d <= radius).sum(1) - 1
    drop = (nb >= min_count) & (nb / len(vis) >= thresh)
    for i, k in zip(vis, drop):
        mask[i] = k
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="label CSV(s); globs ok")
    ap.add_argument("--radius", type=float, default=6.0, help="px; 'same place' radius")
    ap.add_argument("--thresh", type=float, default=0.05,
                    help="drop when neighbours exceed this fraction of the clip's labels")
    ap.add_argument("--min-count", type=int, default=8,
                    help="also require this many neighbours, so small clips survive")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    paths = sorted(p for pat in args.labels for p in glob.glob(pat))
    if not paths:
        raise SystemExit("no label files matched")

    tot = tot_drop = 0
    print(f"{'clip':<46}{'labels':>8}{'dropped':>9}{'':>3}")
    print("-" * 68)
    for p in paths:
        rows = list(csv.DictReader(open(p)))
        if not rows:
            continue
        mask = flag_static(rows, args.radius, args.thresh, args.min_count)
        n, nd = len(rows), int(mask.sum())
        tot += n
        tot_drop += nd
        stem = os.path.basename(p).replace("_ball_labels.csv", "")[:44]
        bar = "  <-- heavy" if n and nd / n > 0.10 else ""
        print(f"{stem:<46}{n:8d}{nd:9d} ({100*nd/max(n,1):4.1f}%){bar}")
        if args.dry_run:
            continue
        out = p.replace("_ball_labels.csv", "_ballclean_labels.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows([r for r, m in zip(rows, mask) if not m])
    print("-" * 68)
    print(f"{'TOTAL':<46}{tot:8d}{tot_drop:9d} ({100*tot_drop/max(tot,1):4.1f}%)")
    if args.dry_run:
        print("\n(dry run — nothing written)")
    else:
        print("\nwrote *_ballclean_labels.csv alongside the originals")


if __name__ == "__main__":
    main()
