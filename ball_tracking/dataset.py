"""TrackNet dataset: reads the pre-extracted frame triplets from prepare_dataset.

  input  : frames (f-2, f-1, f) already at (H, W), stacked to 9 channels
  target : single-channel Gaussian heatmap at the ball position in frame f
           (all-zero when visible=0)

Reading JPEGs (vs decoding video per sample) keeps the DataLoader fast enough to
feed an H100 and lets the whole dataset be a portable folder.
"""
import os

import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset


def _gaussian(h, w, cx, cy, sigma):
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))


class TrackNetDataset(Dataset):
    def __init__(self, root, res=(288, 512), sigma=3.0):
        self.root = root
        self.frames = os.path.join(root, "frames")
        self.H, self.W = res
        self.sigma = sigma
        df = pd.read_csv(os.path.join(root, "manifest.csv"))
        self.samples = [
            (r.clip_stem, int(r.frame), float(r.x), float(r.y), int(r.visible))
            for r in df.itertuples()
        ]

    def __len__(self):
        return len(self.samples)

    def _load(self, stem, frame):
        p = os.path.join(self.frames, stem, f"{frame}.jpg")
        im = cv2.imread(p)
        if im is None:
            return np.zeros((self.H, self.W, 3), np.uint8)
        if im.shape[:2] != (self.H, self.W):
            im = cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return im[:, :, ::-1]  # BGR->RGB

    def __getitem__(self, i):
        stem, frame, x, y, visible = self.samples[i]
        imgs = [self._load(stem, f) for f in (frame - 2, frame - 1, frame)]
        inp = np.concatenate(imgs, axis=2).astype(np.float32) / 255.0  # H,W,9
        inp = torch.from_numpy(np.ascontiguousarray(inp)).permute(2, 0, 1)
        if visible:
            tgt = _gaussian(self.H, self.W, x, y, self.sigma)[None]
        else:
            tgt = np.zeros((1, self.H, self.W), np.float32)
        return inp, torch.from_numpy(tgt.astype(np.float32))
