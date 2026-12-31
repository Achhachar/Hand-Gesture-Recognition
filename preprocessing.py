import os
import time
import cv2
import numpy as np

DEFAULT_CONFIG = {
    "frame_width": 640,
    "frame_height": 480,
    "flip_horizontal": True,
    "roi_coords": (300, 90, 600, 390),
    "blur_ksize": (5, 5),
    "threshold": 30,
    "morph_ksize": (3, 3),
    "min_contour_area": 3500,
    "target_size": 64,
}


def orient_frame(frame, flip_horizontal=True):
    return cv2.flip(frame, 1) if flip_horizontal else frame

# extracting dyal Region of Interest  (ROI)
def extract_roi(frame, roi_coords):
    x1, y1, x2, y2 = roi_coords
    return frame[y1:y2, x1:x2].copy()

# convertion de BGR ROI vers Grayscale
def prepare_gray(roi, blur_ksize=(5, 5)):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, blur_ksize, 0)

# seperate the foreground–background 
def segment_roi(current_gray, background_gray, threshold=30, morph_ksize=(3, 3)):
    diff_map = cv2.absdiff(current_gray, background_gray)
    _, raw_mask = cv2.threshold(diff_map, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_ksize)
    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    clean_mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return diff_map, raw_mask, clean_mask

# Extraction des contours extern
def extract_hand_silhouette(clean_mask, min_area=3500):
    contours, _ = cv2.findContours(
        clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, None, None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < min_area:
        return None, None, None

    isolated_mask = np.zeros_like(clean_mask)
    cv2.drawContours(isolated_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped_silhouette = isolated_mask[y : y + h, x : x + w]
    return largest_contour, (x, y, w, h), cropped_silhouette

# transform en 64x64 sans distostion du format
def normalize_silhouette(cropped_mask, target_size=64):
    h, w = cropped_mask.shape[:2]
    scale = target_size / float(max(h, w))
    new_w = min(target_size, max(1, int(round(w * scale))))
    new_h = min(target_size, max(1, int(round(h * scale))))

    resized = cv2.resize(
        cropped_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST
    )

    delta_w = target_size - new_w
    delta_h = target_size - new_h
    top = delta_h // 2
    bottom = delta_h - top
    left = delta_w // 2
    right = delta_w - left

    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
    )

# combine tt les fonction dans un seul travail (frame processing) and return a dictionary of the state of each thing
# PipelineResult {
#     hand_present: bool,            # False if no contour exceeds min_area
#     diff_map:     ndarray (300,300),
#     raw_mask:     ndarray (300,300),
#     clean_mask:   ndarray (300,300),
#     contour:      ndarray ou None,  # Largest external contour coordinates
#     bbox:         tuple   ou None,  # (x, y, w, h) relative to ROI
#     silhouette:   ndarray (64,64) ou None
# }
def process_frame(roi, background_gray, config=None):
    cfg = DEFAULT_CONFIG if config is None else config
    current_gray = prepare_gray(roi, cfg["blur_ksize"])
    diff_map, raw_mask, clean_mask = segment_roi(
        current_gray, background_gray, cfg["threshold"], cfg["morph_ksize"]
    )
    contour, bbox, cropped = extract_hand_silhouette(
        clean_mask, cfg["min_contour_area"]
    )

    if cropped is None:
        return {
            "hand_present": False,
            "diff_map": diff_map,
            "raw_mask": raw_mask,
            "clean_mask": clean_mask,
            "contour": None,
            "bbox": None,
            "silhouette": None,
        }

    silhouette = normalize_silhouette(cropped, cfg["target_size"])
    return {
        "hand_present": True,
        "diff_map": diff_map,
        "raw_mask": raw_mask,
        "clean_mask": clean_mask,
        "contour": contour,
        "bbox": bbox,
        "silhouette": silhouette,
    }

# fonction pour lle test si preprocessing.py est executé
# c'est ignorer quand les fonction sont just appeler par les programmes de collection de donnees
def run_diagnostic_loop(camera_index=0, config=None):
    cfg = DEFAULT_CONFIG if config is None else config
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["frame_height"])

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    background_gray = None
    x1, y1, x2, y2 = cfg["roi_coords"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = orient_frame(frame, cfg["flip_horizontal"])
        roi = extract_roi(frame, cfg["roi_coords"])
        display = frame.copy()
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        result = None
        contour_view = roi.copy()

        if background_gray is None:
            cv2.putText(
                display,
                "Press 'b' to calibrate background",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
        else:
            result = process_frame(roi, background_gray, cfg)
            cv2.imshow("Difference", result["diff_map"])
            cv2.imshow("Raw Mask", result["raw_mask"])
            cv2.imshow("Clean Mask", result["clean_mask"])

            if result["hand_present"]:
                cv2.drawContours(contour_view, [result["contour"]], -1, (0, 255, 0), 2)
                bx, by, bw, bh = result["bbox"]
                cv2.rectangle(
                    contour_view, (bx, by), (bx + bw, by + bh), (255, 0, 0), 2
                )
                silhouette_preview = cv2.resize(
                    result["silhouette"], (256, 256), interpolation=cv2.INTER_NEAREST
                )
                cv2.imshow("Silhouette 64x64", silhouette_preview)
                status_text = "Hand detected"
                status_colour = (0, 255, 0)
            else:
                cv2.imshow("Silhouette 64x64", np.zeros((256, 256), dtype=np.uint8))
                status_text = "Aucune main"
                status_colour = (0, 165, 255)

            cv2.putText(
                display,
                status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_colour,
                2,
            )
            cv2.imshow("Contour", contour_view)

        cv2.imshow("Webcam", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("b"):
            background_gray = prepare_gray(roi, cfg["blur_ksize"])
        elif key == ord("s") and result is not None:
            os.makedirs("results/captures", exist_ok=True)
            ts = int(time.time())
            cv2.imwrite(f"results/captures/{ts}_roi.png", roi)
            cv2.imwrite(f"results/captures/{ts}_diff.png", result["diff_map"])
            cv2.imwrite(f"results/captures/{ts}_raw_mask.png", result["raw_mask"])
            cv2.imwrite(f"results/captures/{ts}_clean_mask.png", result["clean_mask"])
            cv2.imwrite(f"results/captures/{ts}_contour.png", contour_view)
            if result["silhouette"] is not None:
                cv2.imwrite(f"results/captures/{ts}_silhouette.png", result["silhouette"])

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_diagnostic_loop()