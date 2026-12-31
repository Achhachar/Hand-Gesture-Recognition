import ctypes
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
import cv2
import joblib
import numpy as np

from features import extract_features
from preprocessing import (
    extract_roi,
    orient_frame,
    prepare_gray,
    process_frame,
)

VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PLAY_PAUSE = 0xB3

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

GESTURE_BINDINGS = {
    "open_hand": (
        "PLAY / PAUSE",
        VK_MEDIA_PLAY_PAUSE,
        1,
        ["playerctl", "play-pause"],
    ),
    "fist": (
        "MUTE / UNMUTE",
        VK_VOLUME_MUTE,
        1,
        ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"],
    ),
    "two_fingers": (
        "NEXT TRACK",
        VK_MEDIA_NEXT_TRACK,
        1,
        ["playerctl", "next"],
    ),
    "one_finger": (
        "VOLUME DOWN",
        VK_VOLUME_DOWN,
        3,
        ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-6%"],
    ),
    "thumbs_up": (
        "VOLUME UP",
        VK_VOLUME_UP,
        3,
        ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+6%"],
    ),
}


class GestureStabilizer:
    def __init__(self, window_size=5, min_votes=3):
        self.window_size = window_size
        self.min_votes = min_votes
        self.history = deque(maxlen=window_size)

    def update(self, prediction):
        self.history.append(prediction)
        if len(self.history) < self.window_size:
            return None
        label, count = Counter(self.history).most_common(1)[0]
        return label if count >= self.min_votes else None

    def reset(self):
        self.history.clear()


class CrossPlatformMediaDeck:
    def __init__(self):
        if sys.platform == "win32":
            self.backend = "windows"
        elif sys.platform.startswith("linux"):
            self.backend = "linux"
        else:
            self.backend = "unsupported"

        self.linux_tools = {
            "playerctl": shutil.which("playerctl") is not None,
            "pactl": shutil.which("pactl") is not None,
        }
        self.last_command = "READY"
        self.last_gesture = "NONE"
        self.last_trigger_time = 0.0
        self.action_log = deque(maxlen=5)

    def _send_windows_vk(self, vk_code, repeat=1):
        user32 = ctypes.windll.user32
        for _ in range(repeat):
            user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY, 0)
            user32.keybd_event(
                vk_code, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0
            )
            time.sleep(0.02)

    def _send_linux_cmd(self, cmd):
        tool = cmd[0]
        if not self.linux_tools.get(tool, False):
            return False
        subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True

    def handle_gesture(self, gesture):
        binding = GESTURE_BINDINGS.get(gesture)
        if binding is None:
            return "NONE"

        command_label, vk_code, repeat, linux_cmd = binding
        executed = True

        if self.backend == "windows":
            self._send_windows_vk(vk_code, repeat=repeat)
        elif self.backend == "linux":
            executed = self._send_linux_cmd(linux_cmd)
        else:
            executed = False

        status_suffix = "" if executed else " (UNAVAILABLE)"
        self.last_command = f"{command_label}{status_suffix}"
        self.last_gesture = gesture
        self.last_trigger_time = time.time()
        ts = time.strftime("%H:%M:%S")
        self.action_log.appendleft(f"[{ts}] {gesture} -> {self.last_command}")
        return self.last_command

    def _backend_status_text(self):
        if self.backend == "windows":
            return "Backend: Windows Win32 ctypes (Active)", (150, 220, 170)
        if self.backend == "linux":
            missing = [k for k, v in self.linux_tools.items() if not v]
            if not missing:
                return "Backend: Linux (playerctl + pactl Active)", (150, 220, 170)
            return f"Backend: Linux (Missing: {', '.join(missing)})", (0, 165, 255)
        return "Backend: Simulation Mode (Unsupported OS)", (0, 165, 255)

    def render(self):
        canvas = np.full((380, 520, 3), (28, 28, 34), dtype=np.uint8)
        is_flashing = (time.time() - self.last_trigger_time) < 0.6

        header_colour = (0, 220, 140) if is_flashing else (220, 220, 220)
        cv2.putText(
            canvas,
            "CROSS-PLATFORM MEDIA & AUDIO DECK",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            header_colour,
            2,
        )

        status_text, status_colour = self._backend_status_text()
        cv2.putText(
            canvas,
            status_text,
            (20, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            status_colour,
            1,
        )

        cv2.line(canvas, (20, 78), (500, 78), (70, 70, 85), 1)

        cv2.putText(
            canvas,
            f"LAST ACTION: {self.last_command}",
            (20, 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 255, 255) if is_flashing else (255, 255, 255),
            2,
        )

        y_pos = 152
        for gesture, (label, _, _, _) in GESTURE_BINDINGS.items():
            active = gesture == self.last_gesture and is_flashing
            colour = (0, 255, 160) if active else (195, 195, 210)
            cv2.putText(
                canvas,
                f"{gesture:<13} : {label}",
                (25, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                colour,
                2 if active else 1,
            )
            y_pos += 26

        cv2.line(canvas, (20, 285), (500, 285), (70, 70, 85), 1)
        cv2.putText(
            canvas,
            "RECENT LOG:",
            (20, 306),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (140, 140, 160),
            1,
        )

        log_y = 328
        for entry in list(self.action_log)[:3]:
            cv2.putText(
                canvas,
                entry,
                (25, log_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (180, 210, 230),
                1,
            )
            log_y += 18

        return canvas


def load_model_bundle(model_path="models/final_model.joblib"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    return joblib.load(model_path)


def run_app(model_path="models/final_model.joblib", camera_index=0):
    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    feature_type = bundle["feature_type"]
    hog_params = bundle["hog_params"]
    cfg = bundle["preprocessing_config"]

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["frame_height"])

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    stabilizer = GestureStabilizer(window_size=5, min_votes=3)
    deck = CrossPlatformMediaDeck()

    background_gray = None
    last_triggered_gesture = None
    prev_time = time.perf_counter()
    fps = 0.0

    x1, y1, x2, y2 = cfg["roi_coords"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        dt = now - prev_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
        prev_time = now

        frame = orient_frame(frame, cfg["flip_horizontal"])
        roi = extract_roi(frame, cfg["roi_coords"])
        display = frame.copy()
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        mask_view = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        gesture_text = "Press 'b' to calibrate"
        text_colour = (0, 0, 255)

        if background_gray is not None:
            result = process_frame(roi, background_gray, cfg)
            mask_view = result["clean_mask"]

            if not result["hand_present"]:
                stabilizer.reset()
                last_triggered_gesture = None
                gesture_text = "Aucune main"
                text_colour = (0, 165, 255)
            else:
                shifted_contour = result["contour"] + np.array([[[x1, y1]]])
                cv2.drawContours(display, [shifted_contour], -1, (255, 0, 0), 2)

                features = extract_features(
                    result["silhouette"],
                    feature_type=feature_type,
                    hog_params=hog_params,
                )
                raw_pred = model.predict(features.reshape(1, -1))[0]
                stable_gesture = stabilizer.update(raw_pred)

                if stable_gesture is not None:
                    gesture_text = f"Gesture: {stable_gesture}"
                    text_colour = (0, 255, 0)
                    if stable_gesture != last_triggered_gesture:
                        deck.handle_gesture(stable_gesture)
                        last_triggered_gesture = stable_gesture
                else:
                    gesture_text = f"Stabilising ({raw_pred})..."
                    text_colour = (0, 255, 255)

        cv2.putText(
            display,
            gesture_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            text_colour,
            2,
        )
        cv2.putText(
            display,
            f"FPS: {fps:.1f}",
            (520, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            display,
            f"Command: {deck.last_command}",
            (10, 465),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
        )

        deck_canvas = deck.render()
        cv2.imshow("Webcam - Gesture Recognition", display)
        cv2.imshow("Mask", mask_view)
        cv2.imshow("Media Deck", deck_canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            background_gray = prepare_gray(roi, cfg["blur_ksize"])
            stabilizer.reset()
            last_triggered_gesture = None
        elif key == ord("s"):
            os.makedirs("results/captures", exist_ok=True)
            ts = int(time.time())
            cv2.imwrite(f"results/captures/app_{ts}_webcam.png", display)
            cv2.imwrite(f"results/captures/app_{ts}_mask.png", mask_view)
            cv2.imwrite(f"results/captures/app_{ts}_deck.png", deck_canvas)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_app()