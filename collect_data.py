# to run use "python collect_data.py --participant yassine --session s01"

import argparse
import os
import time
import cv2
import numpy as np

# import des fonctions d'apres le fichier preprocessing.py
from preprocessing import (
    DEFAULT_CONFIG,
    extract_roi,
    orient_frame,
    prepare_gray,
    process_frame,
)

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up",
]

# 
#   participant_id:  e.g., "participant_01"
#   session_id:      e.g., "s01" or "s02"
#   active_gesture:  One of the 5 fixed classes
#   counts:          Existing PNG count per class on disk
#   last_saved:      Last 64x64 mask for dissimilarity check

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant", type=str, required=True)
    parser.add_argument("--session", type=str, required=True)
    parser.add_argument("--dataset-dir", type=str, default="dataset")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--cooldown", type=float, default=0.4)
    parser.add_argument("--min-diff", type=float, default=0.05)
    return parser.parse_args()


def ensure_directories(dataset_dir, participant_id):
    counts = {}
    for gesture in GESTURES:
        path = os.path.join(dataset_dir, participant_id, gesture)
        os.makedirs(path, exist_ok=True)
        existing = [f for f in os.listdir(path) if f.lower().endswith(".png")]
        counts[gesture] = len(existing)
    return counts

# a safeguard to avoid similar frames (use temporal cooldown, and comparison between two consecuive frames)  
def is_sufficiently_different(candidate, last_saved, min_diff):
    if last_saved is None:
        return True
    diff_ratio = np.mean(candidate != last_saved)
    return diff_ratio >= min_diff


def save_silhouette(silhouette, dataset_dir, participant_id, gesture, session_id, seq):
    folder = os.path.join(dataset_dir, participant_id, gesture)
    timestamp_ms = int(time.time() * 1000)
    filename = f"{session_id}_{timestamp_ms}_{seq:03d}.png"
    filepath = os.path.join(folder, filename)
    cv2.imwrite(filepath, silhouette)
    return filepath


def run_collection():
    args = parse_args()
    cfg = DEFAULT_CONFIG
    counts = ensure_directories(args.dataset_dir, args.participant)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["frame_height"])

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    background_gray = None
    active_idx = 0
    auto_capture = False
    last_save_time = 0.0
    last_saved_by_gesture = {g: None for g in GESTURES}
    saved_history = {g: [] for g in GESTURES}
    feedback_msg = "Press 'b' to calibrate background"
    feedback_colour = (0, 0, 255)

    x1, y1, x2, y2 = cfg["roi_coords"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = orient_frame(frame, cfg["flip_horizontal"])
        roi = extract_roi(frame, cfg["roi_coords"])
        display = frame.copy()
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        active_gesture = GESTURES[active_idx]
        result = None

        if background_gray is not None:
            result = process_frame(roi, background_gray, cfg)
            if result["hand_present"]:
                preview = cv2.resize(
                    result["silhouette"], (256, 256), interpolation=cv2.INTER_NEAREST
                )
                cv2.imshow("Silhouette 64x64", preview)
            else:
                cv2.imshow("Silhouette 64x64", np.zeros((256, 256), dtype=np.uint8))

            now = time.time()
            if (
                auto_capture
                and result["hand_present"]
                and counts[active_gesture] < args.target
                and (now - last_save_time) >= args.cooldown
            ):
                candidate = result["silhouette"]
                if is_sufficiently_different(
                    candidate, last_saved_by_gesture[active_gesture], args.min_diff
                ):
                    counts[active_gesture] += 1
                    path = save_silhouette(
                        candidate,
                        args.dataset_dir,
                        args.participant,
                        active_gesture,
                        args.session,
                        counts[active_gesture],
                    )
                    last_saved_by_gesture[active_gesture] = candidate.copy()
                    saved_history[active_gesture].append(path)
                    last_save_time = now
                    feedback_msg = f"Saved {active_gesture} ({counts[active_gesture]}/{args.target})"
                    feedback_colour = (0, 255, 0)
                else:
                    feedback_msg = "Shift hand slightly for diversity"
                    feedback_colour = (0, 165, 255)

        mode_str = "AUTO" if auto_capture else "MANUAL"
        cv2.putText(
            display,
            f"{args.participant} | {args.session} | Mode: {mode_str}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            display,
            f"Gesture [{active_idx + 1}]: {active_gesture} ({counts[active_gesture]}/{args.target})",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            display,
            feedback_msg,
            (10, 465),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            feedback_colour,
            2,
        )

        cv2.imshow("Data Collection", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("b"):
            background_gray = prepare_gray(roi, cfg["blur_ksize"])
            feedback_msg = "Background calibrated"
            feedback_colour = (0, 255, 0)
        elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
            active_idx = key - ord("1")
            auto_capture = False
            feedback_msg = f"Switched to {GESTURES[active_idx]}"
            feedback_colour = (255, 255, 0)
        elif key == ord("a"):
            if background_gray is None:
                feedback_msg = "Calibrate background ('b') first"
                feedback_colour = (0, 0, 255)
            else:
                auto_capture = not auto_capture
                feedback_msg = "Auto-capture ON" if auto_capture else "Auto-capture OFF"
                feedback_colour = (0, 255, 255)
        elif key == ord(" "):
            if background_gray is None:
                feedback_msg = "Calibrate background ('b') first"
                feedback_colour = (0, 0, 255)
            elif result is None or not result["hand_present"]:
                feedback_msg = "No valid hand detected"
                feedback_colour = (0, 0, 255)
            else:
                candidate = result["silhouette"]
                if is_sufficiently_different(
                    candidate, last_saved_by_gesture[active_gesture], args.min_diff
                ):
                    counts[active_gesture] += 1
                    path = save_silhouette(
                        candidate,
                        args.dataset_dir,
                        args.participant,
                        active_gesture,
                        args.session,
                        counts[active_gesture],
                    )
                    last_saved_by_gesture[active_gesture] = candidate.copy()
                    saved_history[active_gesture].append(path)
                    last_save_time = time.time()
                    feedback_msg = f"Saved {active_gesture} ({counts[active_gesture]}/{args.target})"
                    feedback_colour = (0, 255, 0)
                else:
                    feedback_msg = "Too similar to previous frame"
                    feedback_colour = (0, 165, 255)
        elif key == ord("z"):
            if saved_history[active_gesture]:
                last_path = saved_history[active_gesture].pop()
                if os.path.exists(last_path):
                    os.remove(last_path)
                    counts[active_gesture] = max(0, counts[active_gesture] - 1)
                    last_saved_by_gesture[active_gesture] = None
                    feedback_msg = f"Deleted last {active_gesture} image"
                    feedback_colour = (0, 165, 255)
            else:
                feedback_msg = "Nothing to undo for this gesture"
                feedback_colour = (0, 165, 255)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_collection()