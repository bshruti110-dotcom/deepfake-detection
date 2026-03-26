[README.md](https://github.com/user-attachments/files/26270340/README.md)
# 🎭 Deepfake Video Detection System

An AI-powered tool to detect manipulated or synthetic video content using **Convolutional Neural Networks (CNN)** with **MobileNetV2** transfer learning. Built with Python, TensorFlow, and OpenCV.

> 🚧 **Status: Actively in development** — model training in progress with FaceForensics++ dataset.

---

## 🧠 How It Works

```
Video Input
    ↓
Frame Extraction (OpenCV) — 20 evenly spaced frames
    ↓
Preprocessing — resize to 224×224, normalize
    ↓
CNN Analysis (MobileNetV2 + custom classifier)
    ↓
Per-frame fake probability score (0.0 – 1.0)
    ↓
Verdict: REAL or FAKE + Confidence %
```

---

## ✨ Features

- ✅ Extracts and analyzes 20 frames per video
- ✅ Transfer learning with **MobileNetV2** (pretrained on ImageNet)
- ✅ Per-frame confidence scores
- ✅ Clean terminal report with visual confidence bar
- ✅ Demo mode (no video file needed to test)
- ✅ Supports `.mp4`, `.avi`, `.mov` formats

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| TensorFlow / Keras | CNN model (MobileNetV2) |
| OpenCV | Video frame extraction |
| NumPy | Array operations |

---

## ▶️ Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/shrutibhatt/deepfake-detection.git
cd deepfake-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the detector
python deepfake_detector.py

# Press Enter at the prompt to run in Demo Mode (no video needed)
```

---

## 📸 Sample Output

```
==================================================
       DEEPFAKE DETECTION REPORT
==================================================
  File       : test_video.mp4
  Verdict    : 🔴 FAKE (Manipulated)
  Confidence : 87.0%
  Frames     : 17 fake / 3 real out of 20 sampled
==================================================

  [██████████████████████████░░░░] FAKE
```

---

## 🗂️ Project Structure

```
deepfake-detection/
├── deepfake_detector.py   # Main detection script
├── requirements.txt       # Dependencies
└── README.md
```

---

## 🔮 Roadmap

- [ ] Train model on FaceForensics++ dataset
- [ ] Add Gradio web interface
- [ ] Support batch processing of multiple videos
- [ ] Export detection report as PDF

---

## 👩‍💻 Author

**Shruti Bhatt** — B.Tech Computer Engineering, GB Pant University (2022–26)  
📧 bshruti110@gmail.com
