#!/usr/bin/env bash
#
# Re-label a clip with the current TrackNet, for a self-training round.
#
#   infer (top-k candidates) -> play gate -> velocity-gated track -> labels
#
# The Phase-1 checkpoint was trained on YOLO detections that are ~5% polluted
# by a static net-post false positive (concentrated on one location, so the
# model learned it). This pipeline produces labels that survived a global
# trajectory fit instead, which is a much stronger correctness argument than
# detector confidence — measured on this checkpoint, confidence is 0.993 even
# on frames where the ball is absent from the heatmap entirely.
#
# Usage:
#   scripts/self_label.sh inputs/clip.mp4
#   scripts/self_label.sh inputs/*.mp4              # batch
#   CKPT=... OUT=... scripts/self_label.sh inputs/clip.mp4
#
# Env: CKPT (checkpoint) TRACKS (track dir) OUT (label dir) PY (python)
#
# Env: HALF=1 for fp16 inference (~2x; 38->74 fps on a 4060). Verified against
# fp32 end-to-end: labels differ by at most 2.5px after the tracker.
#
# GPU-bound: ~2.2x realtime per clip on a laptop 4060 with HALF=1.

set -euo pipefail

PY="${PY:-tennis_env/bin/python}"
CKPT="${CKPT:-ball_tracking/runs/tracknet_v1/best.pt}"
TRACKS="${TRACKS:-ball_tracking/tracks}"
OUT="${OUT:-ball_tracking/labels}"
LABELS="${LABELS:-ball_tracking/labels}"
HALF="${HALF:-1}"

[[ $# -gt 0 ]] || { sed -n '2,20p' "$0"; exit 0; }
test -f "$CKPT" || { echo "ERROR: no checkpoint at $CKPT" >&2; exit 1; }
mkdir -p "$TRACKS" "$OUT"

for video in "$@"; do
  [[ -f "$video" ]] || { echo "skip (not a file): $video" >&2; continue; }
  stem="$(basename "${video%.*}")"
  echo "=== $stem ==="

  # source geometry — smooth_track's thresholds are fractions of frame width
  read -r w h < <(ffprobe -v error -select_streams v:0 \
    -show_entries stream=width,height -of csv=p=0 "$video" | head -1 | tr ',' ' ')
  echo "  ${w}x${h}"

  echo "  [1/4] infer + candidates"
  "$PY" -m ball_tracking.infer --ckpt "$CKPT" --video "$video" \
    --out-csv "$TRACKS/${stem}_argmax.csv" \
    --cand-csv "$TRACKS/${stem}_cand.csv" ${HALF:+--half} 2>&1 | tail -2

  echo "  [2/4] play gate"
  "$PY" -m ball_tracking.play_state --video "$video" \
    --out-csv "$TRACKS/${stem}_play.csv" 2>&1 | grep -vE '^\s*(sample|score):' | tail -3

  echo "  [3/4] velocity-gated track"
  "$PY" -m ball_tracking.smooth_track --cand "$TRACKS/${stem}_cand.csv" \
    --play "$TRACKS/${stem}_play.csv" --out-csv "$TRACKS/${stem}_smooth.csv" \
    --width "$w" --height "$h" 2>&1 | tail -3

  echo "  [4/4] export labels"
  yolo="$LABELS/${stem}_ball_labels.csv"
  "$PY" -m ball_tracking.export_self_labels --video "$video" \
    --track "$TRACKS/${stem}_smooth.csv" --play "$TRACKS/${stem}_play.csv" \
    --out-dir "$OUT" ${yolo:+$([[ -f "$yolo" ]] && echo --yolo "$yolo")}
done

echo
echo "done. Build a dataset from the self-labels with:"
echo "  $PY -m ball_tracking.prepare_dataset --labels '$OUT/*_self_labels.csv' \\"
echo "      --res 288 512 --out ball_tracking/dataset_v2"
echo "  $PY -m ball_tracking.prepare_dataset --labels '$OUT/*_self_neg_labels.csv' \\"
echo "      --res 288 512 --out ball_tracking/dataset_v2 --append"
