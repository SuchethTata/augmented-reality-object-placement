# Augmented Reality Object Placement Pipeline

This repository implements a **3-stage offline inference pipeline** for augmented reality (AR) applications. It combines cutting-edge computer vision models to detect, segment, and refine objects in a static image for AR object placement.

---

## 🧠 Pipeline Overview

The AR system runs in three stages:

1. **🔍 YOLOv8 (Object Detection)**  
   Detects objects in an image using a lightweight and fast YOLOv8n model.

2. **🎨 MaskFormer (Instance Segmentation)**  
   Segments the top-3 detected objects for finer mask generation using a Swin-Transformer-based MaskFormer.

3. **🛠️ DETR (Detection Refinement)**  
   Refines object detections and confirms class labels using DETR (DEtection TRansformer).

---

## ✅ Features

- Works **completely offline** using locally stored models.
- Integrates **state-of-the-art** models in real-time object detection, instance segmentation, and transformer-based refinement.
- Generates high-quality **visual overlays** with bounding boxes, class labels, and segmentation masks.
- Designed for **research and educational** purposes.

---

## 📁 Directory Structure

📦your_project/
├── yolov8n.pt # YOLOv8n model weights
├── maskformer-swin-base-coco/ # Local MaskFormer model
├── detr-resnet-50/ # Local DETR model
├── gg.jpeg # Sample input image
├── ar_pipeline.py # Main script (inference + visualization)
├── CONTRIBUTORS.md # Model attributions & citations
└── README.md # This file


---

## 🛠️ Requirements

- Python ≥ 3.8  
- PyTorch ≥ 1.13  
- [Ultralytics](https://github.com/ultralytics/ultralytics)  
- [Transformers (Hugging Face)](https://github.com/huggingface/transformers)  
- OpenCV, Pillow, NumPy, Matplotlib

Install all dependencies:
```bash
pip install torch torchvision
pip install ultralytics transformers
pip install opencv-python pillow numpy matplotlib
🚀 Running the Inference
Ensure that all models are downloaded and stored locally.

Update paths in ar_pipeline.py to match your system.

Run:


python ar_pipeline.py
The pipeline will:

Load models

Process gg.jpeg

Display and save a visualization: ar_combined_output.png

🖼️ Output Example
The output contains:

Blue dashed boxes: YOLOv8 detections

Colored semi-transparent masks: MaskFormer segmentations

Red boxes: DETR refined detections

📚 Acknowledgments
All model authors and licenses are documented in CONTRIBUTORS.md.

📌 Notes
The system is designed for offline use—no internet required.

Intended for educational and experimental AR applications.

You can easily extend this to real-time webcam input or AR SDK integration.

