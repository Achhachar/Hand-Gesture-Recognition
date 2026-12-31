import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.exposure import rescale_intensity
from skimage.feature import hog

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up",
]

DEFAULT_HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}

# Converts the 64x64 grayscale into a 1D float32 vector of 4096 value normalised to [0, 1] 
def extract_raw_pixels(image):
    return (image.flatten().astype(np.float32)) / 255.0

# 
def extract_hog_features(image, hog_params=None, visualize=False):
    params = DEFAULT_HOG_PARAMS if hog_params is None else hog_params
    result = hog(
        image,
        orientations=params["orientations"],
        pixels_per_cell=params["pixels_per_cell"],
        cells_per_block=params["cells_per_block"],
        block_norm=params["block_norm"],
        visualize=visualize,
    )
    if visualize:
        features, hog_image = result
        return features.astype(np.float32), hog_image
    return result.astype(np.float32)


def extract_features(image, feature_type="hog", hog_params=None):
    if feature_type == "pixels":
        return extract_raw_pixels(image)
    if feature_type == "hog":
        return extract_hog_features(image, hog_params=hog_params, visualize=False)
    raise ValueError(f"Unsupported feature_type: {feature_type}")


def load_dataset_matrices(dataset_dir="dataset", hog_params=None):
    params = DEFAULT_HOG_PARAMS if hog_params is None else hog_params
    x_pixels_list = []
    x_hog_list = []
    y_list = []
    participants_list = []
    filepaths_list = []

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    participant_dirs = sorted(
        d
        for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    )

    for participant in participant_dirs:
        participant_path = os.path.join(dataset_dir, participant)
        for gesture in GESTURES:
            gesture_path = os.path.join(participant_path, gesture)
            if not os.path.isdir(gesture_path):
                continue

            image_files = sorted(
                f for f in os.listdir(gesture_path) if f.lower().endswith(".png")
            )
            for filename in image_files:
                filepath = os.path.join(gesture_path, filename)
                image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape != (64, 64):
                    continue

                x_pixels_list.append(extract_raw_pixels(image))
                x_hog_list.append(
                    extract_hog_features(image, hog_params=params, visualize=False)
                )
                y_list.append(gesture)
                participants_list.append(participant)
                filepaths_list.append(filepath)

    if not y_list:
        raise ValueError(f"No valid 64x64 PNG images found in {dataset_dir}")

    return {
        "X_pixels": np.vstack(x_pixels_list),
        "X_hog": np.vstack(x_hog_list),
        "y": np.array(y_list),
        "participants": np.array(participants_list),
        "filepaths": np.array(filepaths_list),
    }


def save_hog_visualizations(
    dataset_dir="dataset",
    output_dir="results/hog_visualizations",
    hog_params=None,
):
    params = DEFAULT_HOG_PARAMS if hog_params is None else hog_params
    os.makedirs(output_dir, exist_ok=True)

    participant_dirs = sorted(
        d
        for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    )

    for gesture in GESTURES:
        sample_path = None
        for participant in participant_dirs:
            gesture_dir = os.path.join(dataset_dir, participant, gesture)
            if not os.path.isdir(gesture_dir):
                continue
            files = sorted(
                f for f in os.listdir(gesture_dir) if f.lower().endswith(".png")
            )
            if files:
                sample_path = os.path.join(gesture_dir, files[0])
                break

        if sample_path is None:
            continue

        image = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
        _, hog_image = extract_hog_features(image, hog_params=params, visualize=True)
        hog_rescaled = rescale_intensity(hog_image, in_range=(0, 10))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3), sharex=True, sharey=True)
        ax1.imshow(image, cmap=plt.cm.gray)
        ax1.set_title(f"{gesture} (64x64)")
        ax1.axis("off")

        ax2.imshow(hog_rescaled, cmap=plt.cm.gray)
        ax2.set_title("HOG Descriptor")
        ax2.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"hog_{gesture}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    data = load_dataset_matrices("dataset")
    print("X_pixels shape:", data["X_pixels"].shape)
    print("X_hog shape:", data["X_hog"].shape)
    print("y shape:", data["y"].shape)
    print("participants shape:", data["participants"].shape)
    save_hog_visualizations("dataset")
    print("HOG visualisations saved to results/hog_visualizations/")