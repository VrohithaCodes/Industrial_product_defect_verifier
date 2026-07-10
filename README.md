# 🔍 Industrial Defect Classification using ResNet50 (Transfer Learning)

## 📌 Project Overview

This project performs **industrial magnetic tile defect classification** using **ResNet50 Transfer Learning**. Instead of training a deep CNN from scratch, a pretrained ResNet50 model (trained on ImageNet) is fine-tuned to classify five different types of surface defects.

This demonstrates how transfer learning can significantly reduce training time while achieving good classification performance on a relatively small industrial dataset.

---

# Dataset

The project uses a Magnetic Tile Defect Dataset consisting of five classes:

- MT_Blowhole
- MT_Break
- MT_Crack
- MT_Fray
- MT_Free

Dataset Summary

- Training Images: **651**
- Testing Images: **212**
- Classes: **5**

---

# Model

- ResNet50 (Pretrained on ImageNet)
- Transfer Learning
- Frozen convolutional layers
- Custom Fully Connected Layer
- CrossEntropy Loss
- Adam Optimizer

---

# Data Preprocessing

Training Images

- Resize (224 × 224)
- Random Horizontal Flip
- Random Rotation
- Color Jitter
- ImageNet Normalization

Testing Images

- Resize (224 × 224)
- ImageNet Normalization

---

# Training Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | ResNet50 |
| Epochs | 10 |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |

---

# Results

Training Accuracy

**78.80%**

Test Accuracy

**73.58%**

---

# Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet50
- Transfer Learning
- Apple MPS (GPU Acceleration)
- VS Code

---

# Project Workflow

Dataset

↓

Data Augmentation

↓

Transfer Learning using ResNet50

↓

Model Training

↓

Model Evaluation

↓

Save Trained Model

---

# Files

```
Project-4_Industrial_Defect_Classification/

│── dataset/

│── best_model.pth

│── train.py

│── README.md
```

---

# Skills Learned

- Transfer Learning
- ResNet50 Architecture
- Feature Extraction
- Image Classification
- Image Augmentation
- ImageNet Pretrained Models
- PyTorch Dataset & DataLoader
- GPU Training (Apple MPS)
- Model Evaluation
- Saving Trained Models

---

# Challenges Faced

- Understanding Transfer Learning
- Replacing the ResNet50 classifier
- Freezing pretrained layers
- Correct ImageNet normalization
- Setting up Apple MPS GPU acceleration
- Managing training and testing pipelines
- Saving trained model weights correctly

---

# Future Improvements

- Fine-tune deeper ResNet layers
- Train for more epochs
- Apply advanced augmentation
- Implement prediction on unseen images
- Deploy as a web application

---

# Author

**Veluru Rohitha**

Deep Learning | Computer Vision | PyTorch
