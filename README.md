---
title: AgroVision AI
emoji: 🌾
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 7860
---

# AgroVision AI 🌾
### Intelligent Agricultural Pest Detection, Fertilizer Recommendation & Crop Advisory System

---

## 📋 Overview
**AgroVision AI** is an end-to-end intelligent precision agriculture application featuring:
1. **Pest Image Detector:** Real-time deep learning object detection for **25 agricultural insect pests** with automated healthy foliage filtering.
2. **Fertilizer Recommendation:** Machine learning engine (**XGBoost**) providing optimal fertilizer formulas based on soil NPK, moisture, and crop conditions.
3. **Crop Advisory:** Agro-climatic crop recommendation engine predicting suitability across **22 distinct crop varieties**.

---

## 🚀 Quick Start Guide

### Option 1: 1-Click Launch (Windows)
If Python is already installed on your system:
1. Double-click **`run_app.bat`** in the project folder.
2. Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

---

### Option 2: Command Line (Windows, macOS, Linux)

#### 1. System Requirements
* **Python:** 3.9, 3.10, 3.11, or 3.12
* **RAM:** 4 GB minimum (8 GB recommended)
* **GPU:** Optional (system runs smoothly on standard CPU or with NVIDIA CUDA acceleration)

#### 2. Setup Virtual Environment (Recommended)
Open a terminal / command prompt in the project folder and run:

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 4. Run the Application
```bash
python app.py
```

#### 5. Access the Web Dashboard
Open any modern web browser (Chrome, Edge, Firefox, Safari) and go to:
```
http://127.0.0.1:5000
```

> **Real-Time CMD Telemetry:**
> * When the application launches, the system displays the benchmark **Accuracy**, **Precision**, **Recall**, and **F1-Score** at the top of the terminal.
> * For every image uploaded through the web UI, the terminal immediately prints real-time telemetry including class name, confidence, and specific **Accuracy / Precision / Recall / F1** metrics.

---

## 🧪 Testing with Sample Images

A pre-configured evaluation folder **`test_images/`** is provided with verified test images for all 25 pest categories:

1. In the web interface, click **Browse Files** on the **Pest Detection** tab.
2. Select any sample image from the `test_images/` folder (e.g. `aphid.jpg`, `stem_borer.jpg`, `healthy_foliage.jpg`, etc.).
3. Click **Detect Pest** to view the bounding box, AI verification badge, and agronomic management advice.

### Automated Test Runner
You can also run the automated test suite across all 25 classes from the terminal:
```bash
python test_all_classes.py
```

---

## 📁 Project Structure

```
AgroVision AI/
├── app.py                       # Main Flask web application
├── pest_efficientnet_b0.py       # Dual-stage foliage guard & verification engine
├── train_models.py              # XGBoost training script for fertilizer & crop models
├── verify_client_readiness.py   # Master 56-point automated verification suite
├── run_app.bat                  # 1-Click launcher for Windows
├── requirements.txt             # Python dependency specification
├── README.md                    # Project documentation & run guide
│
├── dataset/                     # Training datasets
│   ├── crop_recommendation.csv
│   └── fertilizer_prediction.csv
│
├── models/                      # Trained weights & metadata
│   ├── crop_model.joblib
│   ├── fertilizer_model.joblib
│   ├── model_metadata.json
│   ├── pest_knowledge_base.json
│   ├── Yashwanth1508.pt
│   ├── pest_yolov8_best.pt
│   ├── mustafa_insect.pt
│   └── efficientnet_b0_pest.pt
│
├── static/                      # Frontend UI assets
│   ├── style.css                # Mobile-first responsive styling
│   └── app.js                   # Interactive dashboard & voice logic
│
├── templates/
│   └── index.html               # Main dashboard template
│
└── test_images/                 # Verified sample images for testing
```

---

## ❓ Troubleshooting & FAQ

* **Port 5000 is already in use:**
  If another process is using port 5000, you can edit the last line of `app.py`:
  ```python
  app.run(host="127.0.0.1", port=5050, debug=False)
  ```
  and access `http://127.0.0.1:5050`.

* **Missing C++ Build Tools during installation:**
  Make sure your `pip` is up to date:
  ```bash
  pip install --upgrade pip
  ```

* **Stopping the Server:**
  Press `Ctrl + C` in the command prompt window where `app.py` is running.
