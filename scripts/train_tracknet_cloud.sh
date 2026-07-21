#!/usr/bin/env bash
#
# One-command TrackNet training on a cloud GPU box (e.g. Nebius H100).
#
# On the cloud box, from the repo root, after copying up the repo and the
# prepared dataset (ball_tracking/dataset -> frames/ + manifest.csv):
#
#   scripts/train_tracknet_cloud.sh                 # install deps, checks, train
#   scripts/train_tracknet_cloud.sh --skip-install  # deps already present
#   scripts/train_tracknet_cloud.sh -- --max-steps 20   # quick sanity run
#
# Tunables via env:  DATA OUT EPOCHS BATCH WORKERS PY TORCH_INDEX
#   e.g.  BATCH=96 EPOCHS=60 scripts/train_tracknet_cloud.sh
#
# If the dataset isn't present locally, set S3_DATA to have it pulled first from
# object storage (Nebius/S3) — saves the slow direct copy:
#   S3_DATA=s3://<bucket>/tennis/dataset scripts/train_tracknet_cloud.sh
# (uses the `default` aws profile; override with AWS_PROFILE=<name>)
#
# Anything after `--` is passed straight through to ball_tracking.train.

set -euo pipefail

# Many cloud images ship python3 with no `python` shim.
if [[ -z "${PY:-}" ]]; then
  if command -v python >/dev/null 2>&1; then PY=python; else PY=python3; fi
fi
DATA="${DATA:-ball_tracking/dataset}"
OUT="${OUT:-ball_tracking/runs/tracknet_v1}"
EPOCHS="${EPOCHS:-40}"
BATCH="${BATCH:-64}"
WORKERS="${WORKERS:-32}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
SKIP_INSTALL=0
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-install) SKIP_INSTALL=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1 (pass train.py args after --)" >&2; exit 1 ;;
  esac
done

echo "== 1/4 Python & deps =="
"$PY" --version
if [[ $SKIP_INSTALL -eq 0 ]]; then
  if "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "torch+CUDA already available — skipping torch install"
  else
    echo "installing torch/torchvision from $TORCH_INDEX ..."
    "$PY" -m pip install --quiet torch torchvision --index-url "$TORCH_INDEX"
  fi
  "$PY" -m pip install --quiet -r ball_tracking/requirements-train.txt
fi

echo "== 2/4 GPU check =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || { echo "ERROR: no nvidia-smi / GPU visible" >&2; exit 1; }
"$PY" - <<'PYEOF'
import torch
assert torch.cuda.is_available(), "CUDA not available to torch"
print(f"torch {torch.__version__}  GPU {torch.cuda.get_device_name(0)}  "
      f"count={torch.cuda.device_count()}")
if torch.cuda.device_count() > 1:
    print("note: train.py is single-GPU; it will use GPU 0 (multi-GPU DDP is a future step)")
PYEOF

echo "== 3/4 Dataset check =="
# If the dataset isn't here yet and S3_DATA is set, pull it from object storage
# (Nebius Object Storage / any S3-compatible endpoint via the AWS_PROFILE).
if [[ ! -f "$DATA/manifest.csv" && -n "${S3_DATA:-}" ]]; then
  echo "dataset missing locally — pulling from $S3_DATA (profile ${AWS_PROFILE:-default}) ..."
  command -v aws >/dev/null 2>&1 || { echo "ERROR: aws CLI not found; can't pull $S3_DATA" >&2; exit 1; }
  aws s3 sync "$S3_DATA" "$DATA" --profile "${AWS_PROFILE:-default}"
fi
test -f "$DATA/manifest.csv" || { echo "ERROR: missing $DATA/manifest.csv — copy the prepared dataset up (or set S3_DATA=s3://<bucket>/<prefix>/dataset)" >&2; exit 1; }
"$PY" - "$DATA" <<'PYEOF'
import sys, csv, os
root = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(root, "manifest.csv"))))
pos = sum(1 for r in rows if r["visible"] == "1")
print(f"samples={len(rows)}  positives={pos}  negatives={len(rows)-pos}")
assert len(rows) > 0, "empty manifest"
miss = [r for r in rows[:300]
        if not os.path.exists(os.path.join(root, "frames", r["clip_stem"], f'{r["frame"]}.jpg'))]
assert not miss, f"{len(miss)}/300 sampled frames missing under {root}/frames (bad copy?)"
print("frame spot-check OK")
PYEOF

echo "== 4/4 Train =="
echo "data=$DATA out=$OUT epochs=$EPOCHS batch=$BATCH workers=$WORKERS extra=${EXTRA[*]:-<none>}"
set -x
"$PY" -m ball_tracking.train --data "$DATA" --epochs "$EPOCHS" --batch "$BATCH" \
  --workers "$WORKERS" --amp --out "$OUT" ${EXTRA[@]+"${EXTRA[@]}"}
set +x
echo "done. checkpoints in $OUT (best.pt / last.pt); metrics in $OUT/log.csv"
case "$OUT" in /*) CKPT="$OUT/best.pt" ;; *) CKPT="$(pwd)/$OUT/best.pt" ;; esac
echo "pull back: scp <box>:$CKPT ball_tracking/runs/tracknet_v1/"
