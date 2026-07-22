"""Train TrackNet on harvested ball labels. Designed to run on a cloud H100.

Example (single GPU):
  python -m ball_tracking.train \
    --data ball_tracking/dataset \
    --epochs 40 --batch 16 --res 288 512 --lr 1e-3 --amp \
    --out ball_tracking/runs/tracknet_v1

Loss: pixel BCE with a positive weight (ball pixels are rare). Val metric:
fraction of samples whose predicted peak lands within `--tol` px of the label
(the practical "did we find the ball" measure), plus mean peak distance.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

from ball_tracking.tracknet import TrackNet
from ball_tracking.dataset import TrackNetDataset


def peak_xy(hm):
    # hm: (B,1,H,W) probabilities -> (B,2) peak (x,y)
    B, _, H, W = hm.shape
    flat = hm.view(B, -1)
    idx = flat.argmax(1)
    return torch.stack([idx % W, idx // W], dim=1).float(), flat.max(1).values


@torch.no_grad()
def evaluate(model, loader, device, tol):
    model.eval()
    hit = tot = 0
    dsum = 0.0
    for inp, tgt in loader:
        inp = inp.to(device, non_blocking=True)
        prob = torch.sigmoid(model(inp)).cpu()
        pp, _ = peak_xy(prob)
        tp, tvis = peak_xy(tgt)              # target peak; tvis>0 => visible
        vis = tvis > 0.5
        if vis.any():
            d = (pp[vis] - tp[vis]).pow(2).sum(1).sqrt()
            hit += (d <= tol).sum().item()
            tot += vis.sum().item()
            dsum += d.sum().item()
    model.train()
    acc = hit / max(tot, 1)
    return acc, dsum / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset root from prepare_dataset.py")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--res", type=int, nargs=2, default=[288, 512])
    ap.add_argument("--sigma", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=200.0)
    ap.add_argument("--tol", type=float, default=6.0, help="hit tolerance px at net res")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="only used when --val-clip is absent")
    ap.add_argument("--val-clip", default=None,
                    help="substring of clip_stem to hold out entirely for validation")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="ball_tracking/runs/tracknet_v1")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke-test cap")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = TrackNetDataset(args.data, res=tuple(args.res), sigma=args.sigma)
    if args.val_clip:
        # Hold out whole clips. random_split puts frame f in train and f+1 in
        # val -- consecutive frames of the same rally, nearly identical images
        # -- so its val_acc measures memorisation, not generalisation.
        vi = [i for i, s in enumerate(ds.samples) if args.val_clip in s[0]]
        ti = [i for i, s in enumerate(ds.samples) if args.val_clip not in s[0]]
        if not vi:
            raise SystemExit(f"--val-clip {args.val_clip!r} matched no clip_stem")
        held = sorted({ds.samples[i][0] for i in vi})
        print(f"held out {len(held)} clip(s) for val: {', '.join(h[:40] for h in held)}")
        tr, va = Subset(ds, ti), Subset(ds, vi)
        n_tr, n_val = len(ti), len(vi)
    else:
        print("WARNING: random_split leaks adjacent frames between train and val; "
              "val_acc will be optimistic. Prefer --val-clip.")
        n_val = max(1, int(len(ds) * args.val_frac))
        n_tr = len(ds) - n_val
        g = torch.Generator().manual_seed(0)
        tr, va = random_split(ds, [n_tr, n_val], generator=g)
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    vl = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    print(f"device={device}  samples: train={n_tr} val={n_val}")

    model = TrackNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    pos_w = torch.tensor([args.pos_weight], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    log = open(os.path.join(args.out, "log.csv"), "w", newline="")
    logw = csv.writer(log); logw.writerow(["epoch", "train_loss", "val_acc", "val_dist", "sec"]); log.flush()

    best = -1.0
    step = 0
    for epoch in range(args.epochs):
        t0 = time.time()
        running = 0.0
        for inp, tgt in tl:
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp):
                out = model(inp)
                loss = loss_fn(out, tgt)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        acc, dist = evaluate(model, vl, device, args.tol)
        dt = time.time() - t0
        tr_loss = running / max(1, len(tl))
        logw.writerow([epoch, round(tr_loss, 5), round(acc, 4), round(dist, 2), round(dt, 1)]); log.flush()
        print(f"epoch {epoch:3d}  loss {tr_loss:.4f}  val_acc {acc:.3f}  val_dist {dist:.1f}px  {dt:.1f}s")
        torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(args.out, "last.pt"))
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(args.out, "best.pt"))
        if args.max_steps and step >= args.max_steps:
            print("hit --max-steps, stopping (smoke test)")
            break
    log.close()
    print(f"done. best val_acc={best:.3f}  ckpts in {args.out}")


if __name__ == "__main__":
    main()
