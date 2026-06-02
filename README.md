# Privacy-First Neuromorphic Gesture Recognition via Simulated Silicon Retina

## 🚀 Project Overview
This project implements a cutting-edge, bio-inspired computer vision pipeline that bypasses traditional frame-based limitations (like high power consumption and privacy issues). By simulating a **Dynamic Vision Sensor (DVS / Silicon Retina)**, standard video feeds are converted into sparse, asynchronous brightness-change events. A custom **3D Convolutional Neural Network (3D CNN)** is then trained to classify human gestures purely based on motion dynamics, completely eliminating identifiable facial or background data to ensure native GDPR compliance.

## 🧠 Key Features & Architecture
1. **Asynchronous Bio-Inspired Preprocessing:** Utilizes localized pixel-intensity thresholding via OpenCV to extract spatial-temporal edge changes (ON/OFF polarities), discarding static backgrounds entirely.
2. **Spatio-Temporal Data Aggregation:** Structures raw asynchronous event vectors into 5-dimensional dense temporal **Voxel Grids** to preserve motion direction across time for deep learning compatibility.
3. **Deep 3D Convolutional Network:** Implemented in **PyTorch**, using 3D filters to simultaneously capture spatial and sequence-based temporal characteristics.
4. **Overfitting & Regularization Control:** Structured using Batch Normalization and 50% Dropout layers to guarantee robust model generalization on sparse inputs.

## 📈 Performance & Metrics
- **Final Training Loss:** 0.7670 reached within a lightweight 5-epoch envelope.
- **Data Footprint Reduction:** Discarding RGB channels and static background pixels significantly reduced computational redundancy compared to classic frame-based CNNs.