"""
Run the tennis-analysis pipeline on a djokovich-vision WTA sample clip.

Differences vs main.py (kept separate so upstream main.py stays untouched):
  - input defaults to a WTA sample; stubs are per-video so re-runs are fast
  - fps is read from the actual video (main.py hardcodes 24)
  - optional --scale downscales frames on read to survive RAM limits
  - optional --max-frames for a quick smoke test
  - output written next to the input under output_videos/

Usage:
  python run_wta.py                          # full sample2.mp4 at native res
  python run_wta.py --scale 0.5              # half res (~1/4 the RAM)
  python run_wta.py --max-frames 500         # quick smoke test
  python run_wta.py --input inputs/foo.mp4
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import time
from copy import deepcopy

import cv2
import pandas as pd
from tqdm import tqdm

import constants
from utils import measure_distance, draw_player_stats, convert_pixel_distance_to_meters
from trackers import PlayerTracker, BallTracker
from court_line_detector import CourtLineDetector
from mini_court import MiniCourt

# A single ball flight between two hits lasts roughly this long. Intervals shorter
# than the min are double-detections of one hit; longer than the max span missed
# hits, point breaks or changeovers. Both fabricate bogus shot speeds (noise / a
# huge time denominator -> near-zero km/h) that drag the averages down, so pairs
# outside this band are not counted as shots.
MIN_SHOT_INTERVAL_S = 0.4
MAX_SHOT_INTERVAL_S = 2.5


def read_video(path, scale=1.0, max_frames=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if max_frames is not None:
        total = max_frames if total is None else min(total, max_frames)
    frames = []
    with tqdm(total=total, desc="Reading frames", unit="f") as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames.append(frame)
            bar.update(1)
            if max_frames is not None and len(frames) >= max_frames:
                break
    cap.release()
    return frames, fps


def save_video(frames, path, fps):
    if not frames:
        print("No frames to save.")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in tqdm(frames, desc="Writing frames", unit="f"):
        writer.write(f)
    writer.release()


def _small_gray(frame):
    """Tiny mean-centered, L2-normalised grayscale vector for frame similarity."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (64, 36)).astype('float32').ravel()
    s -= s.mean()
    nrm = float((s * s).sum()) ** 0.5
    return s / nrm if nrm > 1e-6 else s


def _court_bounds(court_keypoints):
    """Net-line y and a generous play-area bbox derived from the court corners.

    Keypoints 0/1 are the top (far) baseline corners, 2/3 the bottom (near)
    baseline corners. The net sits at the vertical midpoint. Margins are relative
    to court size: a little above the far baseline (crowd sits just past it) and
    well below the near baseline (the near player stands deep toward the camera).
    """
    xs, ys = court_keypoints[0::2], court_keypoints[1::2]
    y_top = min(ys[0], ys[1])
    y_bot = max(ys[2], ys[3])
    y_net = (y_top + y_bot) / 2
    x_min, x_max = min(xs), max(xs)
    cw, ch = x_max - x_min, y_bot - y_top
    return y_net, (x_min - 0.15 * cw, x_max + 0.15 * cw, y_top - 0.10 * ch, y_bot + 0.35 * ch)


def assign_players_by_court_half(court_keypoints, player_detections, video_frames, sim_threshold=0.45):
    """Select the two players per frame by court position, ignoring track ids.

    Broadcast footage has camera cuts (replays, close-ups, graphics) that
    fragment each player into dozens of short-lived ByteTrack ids, so picking two
    fixed ids for the whole clip fails. Instead, for every frame:

      1. Gate out cutaways: keep only frames whose look matches the (static) main
         play camera, measured as similarity to frame 0.
      2. On a kept frame, take the person boxes whose feet fall inside the court
         area and split them by the net line: the one nearest the court in the
         top (far) half is Player 1, in the bottom (near) half is Player 2.

    Identity comes from where a player stands, not from a track id, so it is
    immune to id churn across cuts. Output is keyed to ids 1/2 as the downstream
    stats/height tables expect; cutaway frames yield an empty dict.

    Returns (player_detections, is_play) where is_play[i] is True when frame i
    shows the main play camera (passed the cutaway gate).
    """
    y_net, (xlo, xhi, ylo, yhi) = _court_bounds(court_keypoints)
    kp = [(court_keypoints[i], court_keypoints[i + 1]) for i in range(0, len(court_keypoints), 2)]
    ref = _small_gray(video_frames[0])

    out, is_play = [], []
    for frame, dets in zip(video_frames, player_detections):
        play = float((ref * _small_gray(frame)).sum()) >= sim_threshold
        is_play.append(play)
        if not play:
            out.append({})  # camera cut / non-play shot
            continue
        top, bottom = [], []
        for bbox in dets.values():
            fx, fy = (bbox[0] + bbox[2]) / 2, bbox[3]  # foot position
            if not (xlo <= fx <= xhi and ylo <= fy <= yhi):
                continue  # crowd / line judge / ballkid outside the play area
            d = min(((fx - x) ** 2 + (fy - y) ** 2) ** 0.5 for x, y in kp)
            (top if fy < y_net else bottom).append((d, bbox))
        players = {}
        if top:
            players[1] = min(top, key=lambda t: t[0])[1]
        if bottom:
            players[2] = min(bottom, key=lambda t: t[0])[1]
        out.append(players)
    return out, is_play


def compute_rally_numbers(is_play, min_cut_frames=13):
    """Assign a 0-based rally index to every frame.

    A rally is a contiguous run of play-camera frames; the next play segment
    after a cutaway is a new rally. A new rally is only started once the play
    camera has returned after a cutaway lasting at least `min_cut_frames`
    (~0.5s at 25fps), so a brief single-frame gate dropout inside a point does
    not split it into two rallies. The first rally is numbered 0; frames before
    any play (e.g. an intro) also read 0.
    """
    rally = [0] * len(is_play)
    cur = -1
    cut_len = min_cut_frames  # so the first play frame opens rally 0
    for i, p in enumerate(is_play):
        if p:
            if cut_len >= min_cut_frames:
                cur += 1
            cut_len = 0
        else:
            cut_len += 1
        rally[i] = max(cur, 0)
    return rally


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='inputs/sample2.mp4')
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--max-frames', type=int, default=None)
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.input))[0]
    t_start = time.time()

    def stage(msg):
        print(f"[{time.time() - t_start:6.1f}s] {msg}", flush=True)

    stage(f"Reading {args.input} (scale={args.scale}, max_frames={args.max_frames}) ...")
    video_frames, fps = read_video(args.input, scale=args.scale, max_frames=args.max_frames)
    # Frame count is part of the tag so partial (smoke) and full runs don't
    # collide on the same cached detection stubs.
    tag = f"{stem}_s{args.scale}_n{len(video_frames)}"
    stage(f"  {len(video_frames)} frames @ {fps:.2f} fps, "
          f"~{len(video_frames) * video_frames[0].nbytes / 1e9:.1f} GB in RAM")

    # Detect Players and Ball (stubs are per-video + per-scale so re-runs are instant)
    stage("Loading trackers ...")
    player_tracker = PlayerTracker(model_path='yolov8x.pt')
    ball_tracker = BallTracker(model_path='models/best.pt')

    stage("Detecting players ...")
    player_detections = player_tracker.detect_frames(
        video_frames, read_from_stub=True, stub_path=f"tracker_stubs/{tag}_player.pkl")
    stage("Detecting ball ...")
    ball_detections = ball_tracker.detect_frames(
        video_frames, read_from_stub=True, stub_path=f"tracker_stubs/{tag}_ball.pkl")
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)

    # Court Line Detector (NOTE: predicts on frame 0 only -> assumes a static camera;
    # broadcast cuts/zooms will make these keypoints wrong for later frames)
    stage("Detecting court keypoints ...")
    court_line_detector = CourtLineDetector("models/keypoints_model.pth")
    court_keypoints = court_line_detector.predict(video_frames[0])

    player_detections, play_frame_mask = assign_players_by_court_half(
        court_keypoints, player_detections, video_frames)
    rally_numbers = compute_rally_numbers(play_frame_mask)
    stage(f"  segmented into {max(rally_numbers) + 1} rallies")

    stage("Building mini-court + detecting shots ...")
    mini_court = MiniCourt(video_frames[0])
    ball_shot_frames = ball_tracker.get_ball_shot_frames(ball_detections)
    stage(f"  detected {len(ball_shot_frames)} ball-shot frames")

    player_mini_court_detections, ball_mini_court_detections = \
        mini_court.convert_bounding_boxes_to_mini_court_coordinates(
            player_detections, ball_detections, court_keypoints)

    player_stats_data = [{
        'frame_num': 0,
        'player_1_number_of_shots': 0, 'player_1_total_shot_speed': 0, 'player_1_last_shot_speed': 0,
        'player_1_total_player_speed': 0, 'player_1_last_player_speed': 0,
        'player_2_number_of_shots': 0, 'player_2_total_shot_speed': 0, 'player_2_last_shot_speed': 0,
        'player_2_total_player_speed': 0, 'player_2_last_player_speed': 0,
    }]

    skipped_intervals = 0
    for ball_shot_ind in range(len(ball_shot_frames) - 1):
        start_frame = ball_shot_frames[ball_shot_ind]
        end_frame = ball_shot_frames[ball_shot_ind + 1]
        ball_shot_time_in_seconds = (end_frame - start_frame) / fps  # real fps, not hardcoded 24

        # Only count physically plausible single ball flights (see constants).
        if not (MIN_SHOT_INTERVAL_S <= ball_shot_time_in_seconds <= MAX_SHOT_INTERVAL_S):
            skipped_intervals += 1
            continue

        player_positions = player_mini_court_detections[start_frame]
        end_positions = player_mini_court_detections[end_frame]
        # A shot boundary can land where the chosen players aren't both visible
        # (camera cut / occlusion). Skip those rather than crash or fabricate.
        if not player_positions:
            continue

        distance_covered_by_ball_pixels = measure_distance(
            ball_mini_court_detections[start_frame][1], ball_mini_court_detections[end_frame][1])
        distance_covered_by_ball_meters = convert_pixel_distance_to_meters(
            distance_covered_by_ball_pixels, constants.DOUBLE_LINE_WIDTH, mini_court.get_width_of_mini_court())
        speed_of_ball_shot = distance_covered_by_ball_meters / ball_shot_time_in_seconds * 3.6

        player_shot_ball = min(player_positions.keys(), key=lambda pid: measure_distance(
            player_positions[pid], ball_mini_court_detections[start_frame][1]))

        opponent_player_id = 1 if player_shot_ball == 2 else 2
        if opponent_player_id in player_positions and opponent_player_id in end_positions:
            distance_covered_by_opponent_pixels = measure_distance(
                player_positions[opponent_player_id], end_positions[opponent_player_id])
            distance_covered_by_opponent_meters = convert_pixel_distance_to_meters(
                distance_covered_by_opponent_pixels, constants.DOUBLE_LINE_WIDTH, mini_court.get_width_of_mini_court())
            speed_of_opponent = distance_covered_by_opponent_meters / ball_shot_time_in_seconds * 3.6
        else:
            speed_of_opponent = 0

        current = deepcopy(player_stats_data[-1])
        current['frame_num'] = start_frame
        current[f'player_{player_shot_ball}_number_of_shots'] += 1
        current[f'player_{player_shot_ball}_total_shot_speed'] += speed_of_ball_shot
        current[f'player_{player_shot_ball}_last_shot_speed'] = speed_of_ball_shot
        current[f'player_{opponent_player_id}_total_player_speed'] += speed_of_opponent
        current[f'player_{opponent_player_id}_last_player_speed'] = speed_of_opponent
        player_stats_data.append(current)

    stage(f"  counted {len(player_stats_data) - 1} shots, "
          f"skipped {skipped_intervals} implausible intervals "
          f"(outside {MIN_SHOT_INTERVAL_S}-{MAX_SHOT_INTERVAL_S}s)")

    player_stats_data_df = pd.DataFrame(player_stats_data)
    frames_df = pd.DataFrame({'frame_num': list(range(len(video_frames)))})
    player_stats_data_df = pd.merge(frames_df, player_stats_data_df, on='frame_num', how='left').ffill()

    player_stats_data_df['player_1_average_shot_speed'] = (
        player_stats_data_df['player_1_total_shot_speed'] / player_stats_data_df['player_1_number_of_shots'])
    player_stats_data_df['player_2_average_shot_speed'] = (
        player_stats_data_df['player_2_total_shot_speed'] / player_stats_data_df['player_2_number_of_shots'])
    player_stats_data_df['player_1_average_player_speed'] = (
        player_stats_data_df['player_1_total_player_speed'] / player_stats_data_df['player_2_number_of_shots'])
    player_stats_data_df['player_2_average_player_speed'] = (
        player_stats_data_df['player_2_total_player_speed'] / player_stats_data_df['player_1_number_of_shots'])

    # Per-frame rally index (frames are ordered 0..N-1 after the merge above).
    player_stats_data_df['rally_num'] = rally_numbers

    # Draw overlays
    stage("Drawing overlays ...")
    output = player_tracker.draw_bboxes(video_frames, player_detections)
    output = ball_tracker.draw_bboxes(output, ball_detections)
    # Only overlay court keypoints on play frames; on cutaways the frame-0
    # keypoints would land on arbitrary spots.
    output = court_line_detector.draw_keypoints_on_video(output, court_keypoints, draw_mask=play_frame_mask)
    output = mini_court.draw_mini_court(output)
    output = mini_court.draw_points_on_mini_court(output, player_mini_court_detections)
    output = mini_court.draw_points_on_mini_court(output, ball_mini_court_detections, color=(0, 255, 255))
    output = draw_player_stats(output, player_stats_data_df)
    for i, frame in enumerate(output):
        cv2.putText(frame, f"Frame: {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    out_path = f"output_videos/{tag}_output.mp4"
    stage(f"Saving {out_path} ...")
    save_video(output, out_path, fps)

    # Final summary
    final = player_stats_data_df.iloc[-1]
    stage("Done. Match summary:")
    for pid in (1, 2):
        print(f"  Player {pid}: "
              f"{int(final[f'player_{pid}_number_of_shots'])} shots, "
              f"avg shot {final[f'player_{pid}_average_shot_speed']:.1f} km/h, "
              f"avg run {final[f'player_{pid}_average_player_speed']:.1f} km/h")
    stage(f"Saved {out_path}")


if __name__ == "__main__":
    main()
