# Car Plate Detection & Image Enhancement System

A full-stack computer vision project for image enhancement, license plate detection, and character recognition using **FastAPI**, **OpenCV**, **NumPy**, and **Vanilla JavaScript**.

The project is built from scratch to demonstrate the complete pipeline of:
image preprocessing, plate localization, character segmentation, and recognition using KNN.

---

## Features

### Image Enhancement
- RGB to grayscale conversion
- Gaussian smoothing
- Median filtering
- Sobel edge detection
- Histogram generation

### License Plate Detection
- Binary thresholding
- Morphological operations
- Connected components analysis
- Plate candidate filtering
- Plate cropping

### Character Recognition
- Character segmentation
- Character normalization
- Feature extraction
- KNN classifier implemented from scratch

### Full-Stack Integration
- FastAPI backend
- Interactive frontend with HTML/CSS/JavaScript
- Image upload and processing
- Detection preview
- Histogram visualization

---

## Tech Stack

### Backend
- Python
- FastAPI
- OpenCV
- NumPy

### Frontend
- HTML
- CSS
- JavaScript

### Machine Learning / Computer Vision
- Classical image processing
- KNN from scratch

---

## Project Structure

```bash
project/
├── backend/
│   ├── main.py
│   ├── detection.py
│   ├── filters.py
│   ├── prepareData.py
│   ├── config.py
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── model/
│   │   ├── X_train.npy
│   │   └── y_train.npy
│   ├── uploads/
│   └── processed/
│
├── frontend/
│   ├── index.html
│   ├── js/
│   │   ├── app.js
│   │   └── config.js
│   └── css/
│
├── dataset/
└── README.md