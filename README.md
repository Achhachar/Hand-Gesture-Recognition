# Real-Time Hand Gesture Recognition (Classical Computer Vision & ML)

Real-time hand gesture recognition system built exclusively with classical computer vision (OpenCV, Scikit-image) and classical machine learning (Scikit-learn), without neural networks or pre-trained hand detectors. Recognised gestures drive a cross-platform (Windows and Linux) media and audio controller.

## Project Structure

- `preprocessing.py`: ROI extraction, horizontal mirroring, background subtraction, binary thresholding, morphological filtering, largest-contour isolation, and $64 \times 64$ silhouette normalisation.
- `collect_data.py`: Interactive webcam acquisition tool with calibration, presence, and dissimilarity safeguards.
- `features.py`: Raw pixel ($4{,}096$-D) and HOG ($1{,}764$-D) feature extraction, dataset matrix loader, and HOG visualisations.
- `train.py`: Subject-independent split (`participant_01` + `participant_02` for training, `participant_03` for testing) and training of four models (M1–M4).
- `evaluate.py`: Comparative evaluation (accuracy, macro precision, macro recall, macro F1-score, per-image latency), confusion matrices, and misclassified silhouette grids.
- `app.py`: Real-time webcam application with 5-frame majority-vote stabilisation, single-shot command triggering, and cross-platform media control.

## Installation

1. Create and activate a Python 3.11 virtual environment:
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Linux only** (for media and volume dispatch in `app.py`):
   ```bash
   sudo apt update && sudo apt install -y playerctl pulseaudio-utils
   ```

## Execution Pipeline

1. **Calibrate & Test Segmentation** (press `b` to calibrate background, `s` to save captures, `q` to quit):
   ```bash
   python preprocessing.py
   ```
2. **Collect Dataset** (repeat across participants and sessions `s01`, `s02`, etc.):
   ```bash
   python collect_data.py --participant participant_01 --session s01
   ```
3. **Verify Feature Matrices & Export HOG Visualisations**:
   ```bash
   python features.py
   ```
4. **Train Models (M1–M4)**:
   ```bash
   python train.py
   ```
5. **Evaluate & Benchmark Models**:
   ```bash
   python evaluate.py
   ```
6. **Launch Real-Time Media Deck**:
   ```bash
   python app.py
   ```

## Gesture-to-Command Mapping

| Gesture | Command | Windows Backend (`ctypes`) | Linux Backend (`subprocess`) |
| :--- | :--- | :--- | :--- |
| `open_hand` | Play / Pause | `VK_MEDIA_PLAY_PAUSE` | `playerctl play-pause` |
| `fist` | Mute / Unmute | `VK_VOLUME_MUTE` | `pactl set-sink-mute @DEFAULT_SINK@ toggle` |
| `two_fingers` | Next Track | `VK_MEDIA_NEXT_TRACK` | `playerctl next` |
| `one_finger` | Volume Down | `VK_VOLUME_DOWN` (x3) | `pactl set-sink-volume @DEFAULT_SINK@ -6%` |
| `thumbs_up` | Volume Up | `VK_VOLUME_UP` (x3) | `pactl set-sink-volume @DEFAULT_SINK@ +6%` |