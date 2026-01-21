# CONTRIBUTORS.md

This project integrates multiple state-of-the-art models for object detection, instance segmentation, and refinement as part of an **Augmented Reality Object Placement** pipeline.

The following open-source models and frameworks are used:

---

## 🟦 YOLOv8n (Ultralytics)

* **Model Purpose**: Real-time object detection (Stage 1)
* **Authors**: Glenn Jocher and the Ultralytics team
* **Repository**: [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
* **License**: [GPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)

### Citation

```bibtex
@software{ultralytics2023yolov8,
  author = {Jocher, Glenn and Ultralytics},
  title = {{YOLOv8: Open-Source Object Detection}},
  year = 2023,
  publisher = {Ultralytics},
  url = {https://github.com/ultralytics/ultralytics}
}
```

---

## 🍉 MaskFormer (Swin-Base, COCO)

* **Model Purpose**: Instance segmentation of detected regions (Stage 2)
* **Authors**: Bowen Cheng, Rohit Girdhar, Alexander Kirillov, Chun-Fu Lo, Piotr Dollár, Ross Girshick
* **Institution**: Facebook AI Research (FAIR)
* **Repository**: [https://github.com/facebookresearch/MaskFormer](https://github.com/facebookresearch/MaskFormer)
* **License**: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

### Citation

```bibtex
@inproceedings{cheng2021maskformer,
  title={Per-Pixel Classification is Not All You Need for Semantic Segmentation},
  author={Cheng, Bowen and Girdhar, Rohit and Kirillov, Alexander and Lo, Chun-Fu and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle={NeurIPS},
  year={2021}
}
```

---

## 🔴 DETR (ResNet-50)

* **Model Purpose**: Object detection refinement and label confirmation (Stage 3)
* **Authors**: Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, Serge Belongie
* **Institution**: Facebook AI Research (FAIR)
* **Repository**: [https://github.com/facebookresearch/detr](https://github.com/facebookresearch/detr)
* **License**: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

### Citation

```bibtex
@inproceedings{carion2020end,
  title={End-to-End Object Detection with Transformers},
  author={Carion, Nicolas and Massa, Francisco and Synnaeve, Gabriel and Usunier, Nicolas and Kirillov, Alexander and Belongie, Serge},
  booktitle={European Conference on Computer Vision},
  pages={213--229},
  year={2020},
  organization={Springer}
}
```

---

## ⚙️ Integration & Usage

These models are loaded and executed locally in an offline setting using:

* PyTorch
* Hugging Face Transformers
* PIL, OpenCV, and NumPy for image processing
* Matplotlib for visualization

---

