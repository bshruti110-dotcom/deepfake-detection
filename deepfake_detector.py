"""
Deepfake Video Detection System — by Shruti Bhatt
Detects manipulated/synthetic video content using CNN (MobileNetV2).
Extracts frames from video, analyzes each with a trained model,
and returns a verdict with confidence score.
"""

import os
import numpy as np

# ── Dependency check ────────────────────────────────────────────
try:
    import cv2
except ImportError:
    print("[ERROR] OpenCV not found. Run: pip install opencv-python")
    exit(1)

try:
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
except ImportError:
    print("[ERROR] TensorFlow not found. Run: pip install tensorflow")
    exit(1)


# ── Constants ───────────────────────────────────────────────────
IMG_SIZE = (224, 224)
FRAMES_TO_SAMPLE = 20       # Number of frames extracted per video
CONFIDENCE_THRESHOLD = 0.5  # Above this = FAKE


# ── Model Builder ───────────────────────────────────────────────
def build_model():
    """
    Build a binary classifier on top of MobileNetV2 (transfer learning).
    Output: 1 neuron with sigmoid activation.
      - Close to 1.0 = FAKE
      - Close to 0.0 = REAL
    """
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    base.trainable = False  # Freeze pretrained layers

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


# ── Frame Extractor ─────────────────────────────────────────────
def extract_frames(video_path, num_frames=FRAMES_TO_SAMPLE):
    """
    Extract evenly spaced frames from a video file.
    Returns a list of preprocessed numpy arrays ready for the model.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"  Video info: {total_frames} frames | {fps:.1f} FPS | {duration:.1f}s duration")

    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, IMG_SIZE)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = preprocess_input(frame.astype(np.float32))
            frames.append(frame)

    cap.release()
    return np.array(frames)


# ── Predictor ───────────────────────────────────────────────────
def predict_video(model, video_path):
    """
    Analyze a video and return:
      - verdict: 'FAKE' or 'REAL'
      - confidence: float (0.0 to 1.0)
      - frame_scores: list of per-frame predictions
    """
    print(f"\n[*] Analyzing: {os.path.basename(video_path)}")
    frames = extract_frames(video_path)

    if len(frames) == 0:
        return "ERROR", 0.0, []

    print(f"  Extracted {len(frames)} frames for analysis...")
    scores = model.predict(frames, verbose=0).flatten()
    avg_score = float(np.mean(scores))
    verdict = "FAKE" if avg_score >= CONFIDENCE_THRESHOLD else "REAL"

    return verdict, avg_score, scores.tolist()


# ── Report Printer ──────────────────────────────────────────────
def print_report(video_path, verdict, confidence, frame_scores):
    """Print a formatted detection report."""
    fake_frames = sum(1 for s in frame_scores if s >= CONFIDENCE_THRESHOLD)
    real_frames = len(frame_scores) - fake_frames

    print("\n" + "=" * 50)
    print("       DEEPFAKE DETECTION REPORT")
    print("=" * 50)
    print(f"  File       : {os.path.basename(video_path)}")
    print(f"  Verdict    : {'🔴 FAKE (Manipulated)' if verdict == 'FAKE' else '🟢 REAL (Authentic)'}")
    print(f"  Confidence : {confidence * 100:.1f}%")
    print(f"  Frames     : {fake_frames} fake / {real_frames} real out of {len(frame_scores)} sampled")
    print("=" * 50)

    # Visual bar
    bar_len = 30
    filled = int(confidence * bar_len)
    bar = "█" * filled + "░" * (bar_len - filled)
    label = "FAKE" if verdict == "FAKE" else "REAL"
    print(f"\n  [{bar}] {label}")
    print()


# ── Main ─────────────────────────────────────────────────────────
def main():
    print("=" * 50)
    print("   DEEPFAKE VIDEO DETECTION SYSTEM")
    print("   by Shruti Bhatt | B.Tech CSE 2022-26")
    print("=" * 50)

    print("\n[*] Loading model (MobileNetV2 + custom classifier)...")
    model = build_model()
    print("[✓] Model ready.\n")

    print("NOTE: This demo uses an untrained model (random weights).")
    print("To use with real predictions, train the model on a dataset")
    print("like FaceForensics++ or DFDC and save weights with model.save().\n")

    video_path = input("Enter path to video file (or press Enter for demo mode): ").strip()

    if not video_path:
        # Demo mode — simulate a prediction
        print("\n[Demo Mode] Simulating analysis on a fake video...")
        verdict = "FAKE"
        confidence = 0.87
        frame_scores = [0.82, 0.91, 0.88, 0.79, 0.93, 0.85, 0.90, 0.76,
                        0.88, 0.94, 0.83, 0.89, 0.91, 0.77, 0.86, 0.92,
                        0.80, 0.88, 0.95, 0.84]
        print_report("sample_video.mp4", verdict, confidence, frame_scores)
    elif not os.path.exists(video_path):
        print(f"[ERROR] File not found: {video_path}")
    else:
        verdict, confidence, frame_scores = predict_video(model, video_path)
        print_report(video_path, verdict, confidence, frame_scores)


if __name__ == "__main__":
    main()
