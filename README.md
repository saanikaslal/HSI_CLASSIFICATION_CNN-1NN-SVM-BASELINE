Hyperspectral Image Classification using 1D CNN and 3D CNN
Overview

This project focuses on Hyperspectral Image (HSI) Classification using Deep Learning techniques. The study evaluates spectral and spectral-spatial learning approaches on the Indian Pines dataset by comparing:

Support Vector Machine (SVM)
1D Convolutional Neural Network (1D CNN)
3D Convolutional Neural Network (3D CNN)

The objective is to classify land-cover categories using hyperspectral data and analyze the effectiveness of deep learning models for spectral-spatial feature extraction.

Dataset
Indian Pines Dataset

The Indian Pines dataset is a widely used benchmark dataset in hyperspectral image classification research.

Characteristics:

Spatial Size: 145 × 145 pixels
Spectral Bands: 220
Bands Used After Preprocessing: 200
Number of Classes: 16
Sensor: AVIRIS (Airborne Visible/Infrared Imaging Spectrometer)

Dataset files:

indian_pines_corrected.mat
indian_pines_gt.mat
Project Workflow
1. Data Preprocessing
Load hyperspectral cube and ground truth labels
Remove background pixels
Standardize spectral values
Train-test split
Patch extraction for 3D CNN
2. Baseline Model
Support Vector Machine (SVM)
3. Deep Learning Models
1D CNN

Uses only spectral information from each pixel.

Pipeline:

Spectrum (200 bands)
        ↓
Conv1D
        ↓
ReLU
        ↓
MaxPool1D
        ↓
Conv1D
        ↓
Flatten
        ↓
Fully Connected Layers
        ↓
Classification
3D CNN

Uses both spectral and spatial information through patch-based learning.

Pipeline:

5×5×200 Patch
        ↓
Conv3D
        ↓
ReLU
        ↓
Conv3D
        ↓
ReLU
        ↓
Flatten
        ↓
Fully Connected Layers
        ↓
Classification
Patch Extraction

A spatial neighborhood around each labeled pixel is extracted.

Example:

Patch Size = 5 × 5

      □ □ □ □ □
      □ □ □ □ □
      □ □ X □ □
      □ □ □ □ □
      □ □ □ □ □

The center pixel (X) determines the class label.

Input shape to the 3D CNN:

(Batch Size, 1, 200, 5, 5)
Model Architectures
1D CNN
Input: (200 Bands)

Conv1D(1 → 16)
ReLU
MaxPool1D

Conv1D(16 → 32)
ReLU
MaxPool1D

Flatten

FC(1536 → 128)
ReLU

FC(128 → 16)
3D CNN
Input: (1, 200, 5, 5)

Conv3D(1 → 8, Kernel=(7,3,3))
ReLU

Conv3D(8 → 16, Kernel=(5,3,3))
ReLU

Flatten

FC(3040 → 128)
ReLU

Dropout(0.4)

FC(128 → 16)
Evaluation Metrics

The models are evaluated using:

Overall Accuracy (OA)
Precision
Recall
F1 Score
Confusion Matrix
Cohen's Kappa Score
