# AI-Powered Video Analysis 🎥🤖

This project is a **demo portfolio project** to showcase my skills in **Computer Vision** and **Deep Learning**.  
It demonstrates how to build a video analysis system that can track people, analyze behaviors, and generate heatmaps of movement.

---

## ✨ Features

- **Person Detection & Tracking**
  - YOLO for person detection
  - DeepSORT for multi-object tracking
- **Trajectory Analysis**
  - Heatmap generation from tracked trajectories
- **Region of Interest (ROI) Analysis**
  - Automatic grid-based ROIs
  - Person counting per ROI
- **Pose Estimation**
  - Using MediaPipe Pose
- **Basic Behavior Recognition**
  - Standing, sitting, bending, reaching left/right
- **Interactive Web UI**
  - Built with [Streamlit](https://streamlit.io/)

---

## 📂 Project Structure

```
├── app.py                # Streamlit web application
├── AnalyzeClient.py       # Core logic (tracking, pose, behavior analysis, heatmap)
├── models/
│   └── yolo_detector.pt   # YOLO model (must be downloaded separately)
└── README.md
```

---

## ⚙️ Installation

### Requirements
- Python 3.10
- Install dependencies:

```bash
pip install -r requirements.txt
```


### Run the Application
```bash
streamlit run app.py
```

---

## 📊 How It Works

1. Upload a video through the Streamlit interface  
2. Each frame is processed:
   - People detected and tracked  
   - Pose landmarks estimated  
   - ROI counts calculated  
   - Behavior classified  
3. At the end, a **heatmap of person trajectories** is generated  
4. Results and visualizations are displayed interactively  

---

## 📸 Sample Results

| Person Tracking        |
|------------------------|
| ![tracking](image.png) |

---

## ⚠️ Project Status

This project is intended as a **portfolio demo** and is **not optimized** yet:  
- High memory usage (frames currently processed/stored inefficiently)  
- Pose estimation and YOLO detection could be optimized for speed  
- Behavior analysis is implemented at a basic level  

---

## 🛠️ Tech Stack

- **Python**
- **OpenCV**
- **Streamlit**
- **YOLO (Ultralytics)**
- **DeepSORT**
- **MediaPipe Pose**
- **NumPy / Matplotlib**

---

## 📌 Disclaimer

This repository is created for **educational and portfolio purposes**.  
It is not optimized or tested for production use.
