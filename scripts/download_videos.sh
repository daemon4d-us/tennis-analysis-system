#!/usr/bin/env bash
#
# Batch-download tennis videos from a list of links, a few in parallel.
#
# Usage:
#   scripts/download_videos.sh <links.txt> [parallel] [out_dir]
#     links.txt : one URL per line; blank lines and lines starting with '#' are ignored
#     parallel  : how many downloads to run at once (default 3)
#     out_dir   : destination folder (default: inputs)
#
# Re-runs are safe: completed videos are recorded in <out_dir>/.download-archive.txt
# and skipped next time, so you can add more links and re-run.

set -uo pipefail

LINKS_FILE="${1:-}"
PARALLEL="${2:-3}"
OUT_DIR="${3:-inputs}"

if [[ -z "$LINKS_FILE" || ! -f "$LINKS_FILE" ]]; then
  echo "Usage: $0 <links.txt> [parallel=3] [out_dir=inputs]" >&2
  exit 1
fi
if ! command -v yt-dlp >/dev/null 2>&1; then
  echo "error: yt-dlp not found on PATH" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
ARCHIVE="$OUT_DIR/.download-archive.txt"

# Collect real links (drop blank lines and # comments).
mapfile -t LINKS < <(grep -vE '^[[:space:]]*(#|$)' "$LINKS_FILE")
if [[ ${#LINKS[@]} -eq 0 ]]; then
  echo "No links found in $LINKS_FILE" >&2
  exit 1
fi

echo "Downloading ${#LINKS[@]} link(s), ${PARALLEL} at a time, into ${OUT_DIR}/ ..."

# One yt-dlp process per link, up to $PARALLEL concurrently (xargs -P).
# Format: best <=1080p mp4 video + best m4a audio, merged to mp4. Keeps audio
# (needed later for audio-based bounce labeling). --restrict-filenames -> ASCII,
# no spaces, so downstream globs stay simple.
printf '%s\n' "${LINKS[@]}" | xargs -P "$PARALLEL" -n 1 -I {} \
  yt-dlp \
    --no-progress \
    --no-playlist \
    --restrict-filenames \
    --download-archive "$ARCHIVE" \
    -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]" \
    --merge-output-format mp4 \
    -o "${OUT_DIR}/%(title).60s-%(id)s.%(ext)s" \
    {} \
  || echo "note: one or more downloads reported errors (see output above)"

echo "Done. $(find "$OUT_DIR" -maxdepth 1 -name '*.mp4' | wc -l) mp4 file(s) in ${OUT_DIR}/"
