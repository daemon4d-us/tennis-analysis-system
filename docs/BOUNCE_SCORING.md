# Bounce-based scoring — project roadmap

Goal: derive the match score from computer vision alone (no scoreboard OCR).
The score is decided by whether rallies end with the ball landing **in** or
**out**, which requires reliably detecting the **bounce frame** of each shot.
The on-screen broadcast scoreboard is used **only** to visually verify output.

Domain: WTA broadcast footage (25 fps, single view with camera cuts, has audio,
on-screen scoreboard). More clips can be pulled from the WTA YouTube channel.

## Why this is hard (established empirically)

- The current YOLO ball detector (`models/best.pt`) finds the ball in only
  **~28%** of frames — too sparse for trajectory analysis.
- A bounce and a racket-hit are **both** local maxima of the ball's image-Y, so
  a trajectory-kink heuristic can't separate them (it fired on racket contacts).
- The ball is airborne, so its pixel position ≠ ground position — **except at a
  bounce**, when the ball is on the ground and a court homography maps it to
  court coordinates correctly. So accurate bounce-frame detection is the crux.

## Pipeline & phase decisions

1. **Dense ball tracking — TrackNet** (`ball_tracking/`). A 3-frame heatmap model
   (motion cue → finds the ball where single-frame YOLO fails). Target ≥90%
   recall on play frames. *Status: model implemented (`tracknet.py`), 11.3M params.*
2. **Bounce labels — heuristic-seed + manual correction.** Trajectory kinks on the
   dense track propose candidate frames; a labeling tool lets the user accept/
   reject each as bounce / hit / neither.
3. **Bounce classifier — visual CNN on frame-stacks** (`bounce_detection/`).
   Classifies from image crops around the ball (appearance: squash, shadow,
   court contact), using the candidate frames as inputs.
4. **Homography → in/out.** Map bounce-frame ball position to court coords
   (per-rally court keypoints), test vs singles lines; handle net errors.
5. **Scoring + visual verification.** Rally outcome → point → game/set; overlay
   and eyeball against the broadcast scoreboard.

## Environment

RTX 4060 Laptop (8 GB VRAM), torch 2.13 + CUDA, venv `tennis_env/`. Use mixed
precision + moderate batch sizes for the 8 GB budget.

## Phase 1 training workflow (code-complete, smoke-tested)

All under `ball_tracking/`. Runs locally for prep; train on the cloud H100.

1. **Harvest labels** from the YOLO ball detector (high-confidence = high-precision
   sparse labels; ~9% of frames per clip at conf 0.4):
   ```
   python -m ball_tracking.harvest_labels --videos inputs/*.mp4 --conf 0.4 \
       --out-dir ball_tracking/labels
   ```
2. **Prepare dataset** (sequential decode → extracted frame triplets + manifest;
   portable folder to upload):
   ```
   python -m ball_tracking.prepare_dataset --labels "ball_tracking/labels/*.csv" \
       --res 288 512 --out ball_tracking/dataset
   ```
2b. **Mine negatives** (teach the net "no ball" — deep-cutaway frames with low
   similarity to the play camera; strict threshold avoids replays, guard avoids
   in-rally misses). Appended to the same dataset:
   ```
   python -m ball_tracking.harvest_negatives --videos inputs/*.mp4 \
       --labels-dir ball_tracking/labels --stride 15 --sim-thresh 0.25 --max-neg 500
   python -m ball_tracking.prepare_dataset --labels "ball_tracking/labels/*_neg_labels.csv" \
       --res 288 512 --out ball_tracking/dataset --append
   ```
3. **Train** (on the H100). One-command helper (installs deps, checks GPU +
   dataset, launches with H100 defaults; anything after `--` passes through):
   ```
   scripts/train_tracknet_cloud.sh                    # BATCH=64 EPOCHS=40 by default
   BATCH=96 EPOCHS=60 scripts/train_tracknet_cloud.sh # override via env
   ```
   Or drive it directly:
   ```
   python -m ball_tracking.train --data ball_tracking/dataset \
       --epochs 40 --batch 64 --workers 32 --amp --out ball_tracking/runs/tracknet_v1
   ```
4. **Infer / measure coverage** vs the 28% baseline:
   ```
   python -m ball_tracking.infer --ckpt ball_tracking/runs/tracknet_v1/best.pt \
       --video inputs/sample2_trimmed.mp4 --out-csv ball_tracking/tracks/s2.csv \
       --overlay ball_tracking/tracks/s2_overlay.mp4
   ```

### Nebius H100 notes
- Fresh box: install torch/torchvision for the box CUDA, then
  `pip install -r ball_tracking/requirements-train.txt`.
- Upload `ball_tracking/dataset/` (frames + manifest) — no videos/decode needed on
  the training host. Prep locally, train on cloud, pull back the checkpoint.
- 8 GB laptop can't train comfortably; H100 handles full batches + higher res.

## Open decisions / next steps

- [ ] Assemble ~10-20 WTA clips (YouTube) and harvest → a real dataset (10k+ labels).
- [ ] Consider fine-tuning public tennis TrackNet weights vs training from scratch on
      our bootstrap labels; compare recall.
- [ ] Add `visible=0` negatives (cutaway / no-ball frames) so the net learns absence.
- [ ] Success gate before Phase 2: ball recall ≫ 28% baseline on held-out clips.
