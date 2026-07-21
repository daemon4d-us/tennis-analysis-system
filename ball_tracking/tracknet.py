"""TrackNet: dense tennis-ball heatmap tracker.

A U-Net style encoder-decoder that takes a stack of 3 consecutive RGB frames
(9 channels) and regresses a single-channel heatmap for the ball in the *last*
frame. Stacking consecutive frames gives the network the motion cue a
single-frame detector (YOLO) lacks, which is what lets it find the small, fast,
motion-blurred ball in frames where per-frame detection fails.

Input : (B, 9, H, W)  -- three RGB frames concatenated on the channel axis
Output: (B, 1, H, W)  -- ball heatmap logits (apply sigmoid for probability)

Default resolution is 288x512 (the TrackNet convention). The ball location is
argmax of the heatmap, upscaled to the source frame; a low peak value means
"not visible", giving us an explicit visibility signal.
"""
import torch
import torch.nn as nn


def _cbr(in_ch, out_ch):
    # conv -> relu -> batchnorm, the TrackNet block
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.BatchNorm2d(out_ch),
    )


class TrackNet(nn.Module):
    def __init__(self, in_channels=9, out_channels=1):
        super().__init__()
        self.enc1 = nn.Sequential(_cbr(in_channels, 64), _cbr(64, 64))
        self.enc2 = nn.Sequential(_cbr(64, 128), _cbr(128, 128))
        self.enc3 = nn.Sequential(_cbr(128, 256), _cbr(256, 256), _cbr(256, 256))
        self.enc4 = nn.Sequential(_cbr(256, 512), _cbr(512, 512), _cbr(512, 512))

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')

        # decoder blocks take concatenated skip connections (U-Net)
        self.dec3 = nn.Sequential(_cbr(512 + 256, 256), _cbr(256, 256), _cbr(256, 256))
        self.dec2 = nn.Sequential(_cbr(256 + 128, 128), _cbr(128, 128))
        self.dec1 = nn.Sequential(_cbr(128 + 64, 64), _cbr(64, 64))
        self.head = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)                     # 64,  H
        x2 = self.enc2(self.pool(x1))         # 128, H/2
        x3 = self.enc3(self.pool(x2))         # 256, H/4
        x4 = self.enc4(self.pool(x3))         # 512, H/8

        y = self.dec3(torch.cat([self.up(x4), x3], dim=1))  # 256, H/4
        y = self.dec2(torch.cat([self.up(y), x2], dim=1))   # 128, H/2
        y = self.dec1(torch.cat([self.up(y), x1], dim=1))   # 64,  H
        return self.head(y)                                  # logits, H


@torch.no_grad()
def heatmap_to_xy(heatmap, orig_w, orig_h, thresh=0.5):
    """Argmax a (H,W) probability heatmap -> (x, y, score) in source pixels.

    Returns (None, None, score) when the peak is below `thresh` (ball not
    visible this frame).
    """
    h, w = heatmap.shape[-2:]
    flat = heatmap.reshape(-1)
    idx = int(torch.argmax(flat))
    score = float(flat[idx])
    if score < thresh:
        return None, None, score
    py, px = divmod(idx, w)
    return px * orig_w / w, py * orig_h / h, score


@torch.no_grad()
def heatmap_peaks(heatmap, orig_w, orig_h, k=5, nms_radius=4, min_score=0.05):
    """Top-k local maxima of a (H,W) probability heatmap -> [(x, y, score), ...].

    The single argmax is not recoverable if it lands on a distractor — net-post
    logos and line intersections look ball-like and routinely outscore the real
    ball. Emitting the runners-up lets a downstream tracker pick the candidate
    that fits the trajectory instead of the one that merely scored highest.

    Greedy peak-picking with box suppression: take the max, blank a
    (2*nms_radius+1)^2 box around it so the same blob can't be returned twice,
    repeat. Returned in descending score order, possibly fewer than k.
    """
    h, w = heatmap.shape[-2:]
    hm = heatmap.reshape(h, w).clone()
    out = []
    for _ in range(k):
        idx = int(torch.argmax(hm))
        score = float(hm.reshape(-1)[idx])
        if score < min_score:
            break
        py, px = divmod(idx, w)
        out.append((px * orig_w / w, py * orig_h / h, score))
        y0, y1 = max(0, py - nms_radius), min(h, py + nms_radius + 1)
        x0, x1 = max(0, px - nms_radius), min(w, px + nms_radius + 1)
        hm[y0:y1, x0:x1] = -1.0
    return out


if __name__ == "__main__":
    # quick shape/VRAM sanity check
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = TrackNet().to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    x = torch.randn(2, 9, 288, 512, device=dev)
    y = net(x)
    print(f"device={dev}  params={n_params/1e6:.1f}M  in={tuple(x.shape)}  out={tuple(y.shape)}")
