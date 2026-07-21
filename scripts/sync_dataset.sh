#!/usr/bin/env bash
#
# Move the TrackNet dataset / checkpoints between here and Nebius Object Storage
# (S3-compatible), so you upload once from your laptop and pull fast on any GPU
# box in the same region — no slow direct rsync, no GPU time wasted on copies.
#
# Usage:
#   scripts/sync_dataset.sh up               # laptop -> bucket : push dataset
#   scripts/sync_dataset.sh down             # box    -> local  : pull dataset
#   scripts/sync_dataset.sh up-ckpt          # box    -> bucket : push checkpoints
#   scripts/sync_dataset.sh down-ckpt        # bucket -> local  : pull checkpoints
#   scripts/sync_dataset.sh up-videos        # laptop -> bucket : push raw .mp4s
#
# Anything after `--` passes straight through to `aws s3 sync` (e.g. --dryrun).
#   scripts/sync_dataset.sh up -- --dryrun
#
# Config via env (with defaults):
#   S3_BUCKET   bucket name                         (required, no default)
#   S3_PREFIX   key prefix inside the bucket        (default: tennis)
#   AWS_PROFILE aws profile with the Nebius endpoint(default: default)
#   DATA        local dataset dir                   (default: ball_tracking/dataset)
#   RUNS        local runs/checkpoints dir          (default: ball_tracking/runs/tracknet_v1)
#   VIDEOS      local videos dir                    (default: inputs)
#
# One-time: create the bucket and add a [default] block to ~/.aws/config
# (see docs/BOUNCE_SCORING.md) on both your laptop and the box.

set -uo pipefail

MODE="${1:-}"
shift || true

EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1 (pass 'aws s3 sync' args after --)" >&2; exit 1 ;;
  esac
done

case "$MODE" in ""|-h|--help) sed -n '2,27p' "$0"; exit 0 ;; esac

S3_BUCKET="${S3_BUCKET:-}"
S3_PREFIX="${S3_PREFIX:-tennis}"
AWS_PROFILE="${AWS_PROFILE:-default}"
DATA="${DATA:-ball_tracking/dataset}"
RUNS="${RUNS:-ball_tracking/runs/tracknet_v1}"
VIDEOS="${VIDEOS:-inputs}"

if ! command -v aws >/dev/null 2>&1; then
  echo "error: aws CLI not found on PATH (pip install awscli)" >&2
  exit 1
fi
if [[ -z "$S3_BUCKET" ]]; then
  echo "error: set S3_BUCKET (e.g. S3_BUCKET=my-bucket scripts/sync_dataset.sh $MODE)" >&2
  exit 1
fi

BASE="s3://$S3_BUCKET/$S3_PREFIX"

run() {
  echo "+ aws s3 sync $1 $2 --profile $AWS_PROFILE ${EXTRA[*]:-}"
  aws s3 sync "$1" "$2" --profile "$AWS_PROFILE" ${EXTRA[@]+"${EXTRA[@]}"}
}

case "$MODE" in
  up)
    test -f "$DATA/manifest.csv" || { echo "error: no $DATA/manifest.csv — prepare the dataset first" >&2; exit 1; }
    run "$DATA" "$BASE/dataset"
    ;;
  down)
    run "$BASE/dataset" "$DATA"
    test -f "$DATA/manifest.csv" || { echo "warn: no manifest.csv after sync — is the bucket/prefix right?" >&2; }
    ;;
  up-ckpt)
    test -d "$RUNS" || { echo "error: no $RUNS to upload" >&2; exit 1; }
    run "$RUNS" "$BASE/runs/$(basename "$RUNS")"
    ;;
  down-ckpt)
    run "$BASE/runs/$(basename "$RUNS")" "$RUNS"
    ;;
  up-videos)
    run "$VIDEOS" "$BASE/inputs" # add: -- --exclude '*' --include '*.mp4'  to limit to videos
    ;;
  *)
    echo "unknown mode: $MODE (up|down|up-ckpt|down-ckpt|up-videos)" >&2; exit 1 ;;
esac

echo "done."
