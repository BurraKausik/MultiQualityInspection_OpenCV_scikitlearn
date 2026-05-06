# ML Quality Inspection Dashboard

> **Machine vision + machine learning quality control system for industrial production lines**  
> Detects surface defects, dimensional errors, and missing features in manufactured parts.

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)](https://opencv.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What It Does

This system simulates a camera-based quality inspection station on an industrial production line. It classifies manufactured parts as **PASS** or **FAIL**, and identifies the specific defect type.

### Defect Types Detected

| Defect | Description | Example |
|--------|-------------|---------|
| **Scratch** | Linear surface damage | Handling damage, tooling marks |
| **Dent** | Circular surface depression | Impact damage |
| **Contamination** | Foreign material on surface | Oil, grease, particles |
| **Dimension Error** | Part undersized or oversized | Press tool wear |
| **Missing Hole** | Reference feature absent | Drill failure |
| **OK** | No defect — part passes | — |

---

## Architecture

```
Image (camera / simulator)
        │
        ▼
FeatureExtractor (OpenCV)
  ├── Intensity statistics     (11 features)
  ├── Edge / gradient analysis  (8 features)
  ├── Contour / geometry       (15 features)
  ├── LBP texture histogram    (26 features)
  ├── HOG descriptor           (36 features)
  └── Hough circle detection    (4 features)
        │
        ▼  100 features total
QualityInspector (Random Forest — scikit-learn)
  ├── Trained on 1,500 synthetic images
  ├── 5-fold cross-validation
  └── Inference: ~2–5ms per part
        │
        ▼
InspectionResult → Dashboard GUI + SQLite DB
```

---

## Why Random Forest over Deep Learning?

A deliberate engineering choice for industrial deployment:

- ✅ **No GPU required** — runs on any factory PC or Beckhoff IPC
- ✅ **Fast inference** — 2–5ms per part (vs 20–100ms for CNNs)
- ✅ **Interpretable** — feature importance is inspectable
- ✅ **Small model** — easily versioned and deployed
- ✅ **Works with small datasets** — no need for thousands of labelled images
- ✅ **Predictable behaviour** — critical in safety-regulated environments

---

## Quick Start

```bash
pip install -r requirements.txt
python dashboard.py
```

The model trains automatically on startup (~15 seconds). Then:

1. Click **▶ Start** to run continuous inspection simulation
2. Click **⟳ Single** to inspect one part at a time
3. Switch to **Statistics** tab to see defect distribution
4. Switch to **Model Info** for training metrics and cross-validation scores

---

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| **Live Inspection** | Real-time part image, verdict, confidence, class probabilities |
| **Statistics** | Pass/fail pie chart + defect type breakdown |
| **Model Info** | Training metrics, per-class F1 scores, feature breakdown |
| **Settings** | Inspection speed, confidence threshold, DB management |

---

## Extending to Real Hardware

To connect to a real industrial camera:

```python
# Replace image_generator.py with a camera capture class:
import cv2
cap = cv2.VideoCapture(0)  # or GigE/USB3 camera IP
ret, frame = cap.read()
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray, (256, 256))

# Then inspect normally:
result = inspector.inspect(gray)
```

For Beckhoff TwinCAT Vision integration, the feature extractor can be called from a Python ADS client reading images via OPC UA.

---

## Background

Built to demonstrate applied machine vision and ML skills developed through 5 years of industrial automation work with Beckhoff TwinCAT 3 systems. The defect types and inspection logic are based on real quality control challenges in Bavarian manufacturing environments.

---

## Author

**Kausik Burra** — Automation & SPS Consultant  
[LinkedIn](https://www.linkedin.com/in/kausik-burra) | Ingolstadt, Bavaria  
Available for freelance projects — Remote + up to 50km on-site

---

## License

MIT — free to use in commercial projects with attribution.
