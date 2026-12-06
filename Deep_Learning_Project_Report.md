
# Deep Learning Mini Project Report

---

## 1. Title Page

**Project Title:** Plant Growth Stage Classifier — A Multi-Architecture Deep Learning System

**Student Names & IDs:**
*(To be filled in by the student(s))*

**Institution:** *(To be filled in)*
**Course:** Deep Learning / Machine Learning
**Date:** April 2026

---

## 2. Abstract

Plant growth stage recognition is a critical task in precision agriculture, enabling farmers and agronomists to make data-driven decisions about irrigation, fertilization, and harvest timing. Manual visual inspection is slow, inconsistent, and unscalable across large cultivated areas. This project addresses the problem of automated plant growth stage classification using deep learning.

We propose a web-based classification system that integrates three distinct deep learning architectures — **EfficientNet-B0**, **Vision Transformer (ViT-Base/16)**, and **ResNet50V2** — into a single Flask application, allowing real-time inference via image upload. Users may select any of the three models and receive an instant classification result along with a full probability breakdown across all growth stages.

Datasets from multiple Roboflow repositories (comprising general plant growth stage images, bean plant images, and pomegranate-specific images) were merged, cleaned, and unified under a common class taxonomy. The combined dataset was preprocessed through resizing, normalization, and augmentation, and then split 80/10/10 across training, validation, and test sets.

Key results from the final models are:
- **EfficientNet-B0** achieved **92% accuracy** on the validation set (5-class pomegranate dataset).
- **ViT-Base/16** achieved **89.75% accuracy** on the test set (5-class pomegranate dataset).
- **ResNet50V2** achieved **94% accuracy** on the test set (4-class merged dataset).

This system demonstrates that state-of-the-art deep learning classifiers can be successfully packaged into lightweight, production-ready web applications, with relevance to smart farming, crop monitoring, and agricultural IoT platforms.

---

## 3. Keywords

`Plant Growth Stage Classification`, `Transfer Learning`, `EfficientNet`, `Vision Transformer (ViT)`, `ResNet50V2`, `Flask Web Application`, `Precision Agriculture`, `Deep Learning`

---

## 4. Introduction

### Background

Agriculture is one of the world's largest and most critical industries, yet it remains heavily dependent on manual labor for monitoring crop health and growth. Knowing the precise growth stage of a plant — from germination or seedling through vegetative, flowering, fruiting, and maturity/harvesting — directly influences decisions about resource usage, pesticide application, and harvest timing. Errors in growth stage identification can lead to significant yield loss and increased input costs.

### Importance of the Problem

With the global population projected to exceed 9 billion by 2050, food production must become more efficient. Computer vision and deep learning offer a scalable, automated, and low-cost pathway to achieving continuous plant monitoring. A system that can classify plant growth stages from a single photograph can be deployed on mobile devices at the farm level, integrated into drone-based imaging surveys, or embedded in IoT sensor networks.

### Research Gap

Despite significant progress in image classification, most deployed systems are either:
1. Designed for a single crop species and not generalized to others.
2. Based on a single model architecture without comparison across paradigms (CNN vs. Transformer).
3. Not packaged into deployable, user-accessible applications.

This project addresses all three gaps by building a multi-model, multi-class classification system that is accessible through a web interface.

### Objective of the Project

The primary objectives are:
- To train and fine-tune three deep learning models (EfficientNet-B0, ViT-Base, ResNet50V2) on plant growth stage image data.
- To evaluate and compare the performance of these architectures on the same problem domain.
- To build a production-ready Flask web application that serves all three models via a RESTful API.
- To demonstrate real-world usability via a memory-optimized lazy-loading deployment on Docker.

---

## 5. Problem Statement & Objectives

### 5.1 Problem Statement

**Problem:** Given an input image of a plant, automatically classify its current growth stage into one of the defined categories. The system must be robust to variations in lighting, background, plant species, image resolution, and angle, and must operate in real-time without requiring specialized hardware at inference time.

**Stakeholders:**
- **Farmers and agronomists:** Need quick, accurate growth stage assessments to schedule interventions.
- **Agricultural technology companies:** Need a scalable AI module for integration into farm management platforms.
- **Researchers:** Need a benchmark multi-architecture comparison for plant phenotyping.
- **Regulatory/food safety agencies:** Benefit from automated, reproducible crop monitoring.

### 5.2 Objectives

1. **Develop models:** Train three architecturally diverse deep learning classifiers (CNNs: EfficientNet-B0, ResNet50V2; Attention-based: ViT-Base/16) on a unified plant growth stage dataset.
2. **Build application:** Develop a Flask-based RESTful web application that exposes a `/predict` endpoint, allowing users to upload an image and select a model.
3. **Validate results:** Evaluate each model using accuracy, precision, recall, F1-score, and per-class metrics. Apply early stopping and model checkpointing to capture best-performing weights.
4. **Demonstrate usability:** Deploy the application via Docker with lazy model loading to meet real-world memory constraints (8 GB RAM environment), ensuring only one model is loaded in memory at any given time.

---

## 6. Literature Review / Prior Art

### 6.1 Transfer Learning for Plant Disease and Growth Classification

**Mohanty et al. (2016)** — "Using Deep Learning for Image-Based Plant Disease Detection" (*Frontiers in Plant Science*). Applied a fine-tuned AlexNet on the PlantVillage dataset of ~54,000 images, achieving >99% in laboratory conditions. Demonstrated that transfer learning from ImageNet is highly effective for plant-related vision tasks. **Limitation:** Performance degraded significantly under real-world field conditions due to domain shift.

### 6.2 EfficientNet for Agricultural Imaging

**Tan & Le (2019)** — "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks" (ICML). Introduced compound scaling of depth, width, and resolution. EfficientNet-B0 achieves 77.1% top-1 accuracy on ImageNet with only 5.3M parameters. Widely adopted in agri-vision tasks for its strong accuracy-to-parameter ratio. **Limitation:** Requires careful augmentation tuning to generalize across crop types.

### 6.3 Vision Transformers for Fine-Grained Recognition

**Dosovitskiy et al. (2021)** — "An Image is Worth 16x16 Words" (ICLR). Introduced ViT, applying pure transformer attention to image patches. At 224x224 resolution with 16x16 patches, ViT-Base/16 produces 196 patch tokens. Demonstrated superior performance on fine-grained classification when pre-trained on large datasets (JFT-300M). **Limitation:** Requires significantly more data than CNNs to train from scratch; benefits most from pre-trained weights.

### 6.4 ResNet50V2 and Residual Learning

**He et al. (2016)** — "Identity Mappings in Deep Residual Networks" (ECCV). Pre-activation variant of ResNet (ResNet V2) improves gradient flow and regularization. ResNet50V2 with ImageNet weights has been shown to be an effective backbone for transfer learning in agricultural image classification. **Limitation:** Larger memory footprint at inference compared to EfficientNet-B0.

### 6.5 Multi-Dataset Fusion for Robustness

**Ferentinos (2018)** — "Deep learning models for plant disease detection and diagnosis" (*Computers and Electronics in Agriculture*). Showed that combining multiple plant image datasets from different sources improves model generalization. Fusion requires careful label harmonization (taxonomy unification). **Limitation:** Dataset biases and class imbalances can still degrade performance on rare classes.

---

## 7. Proposed System

### 7.1 System Overview

The proposed system is a **web-based, multi-model plant growth stage classifier** built as a Flask application. It supports three independent deep learning backends and exposes a single unified REST API.

**High-Level Block Diagram:**

```
[User / Client Browser]
        |
        | HTTP POST /predict (image + model_type)
        v
[Flask Web Application (app.py)]
        |
        |---> [Model Router (get_or_load_model)]
        |           |
        |           |---> EfficientNet-B0 (PyTorch / TIMM)  --> 5-class output
        |           |---> ViT-Base/16     (PyTorch / TIMM)  --> 5-class output
        |           |---> ResNet50V2      (TensorFlow/Keras) --> 4-class output
        |
        | JSON Response: {predicted_class, confidence, breakdown}
        v
[Frontend (index.html) displays result]
```

**Workflow:**
1. User opens the web interface served at `/`.
2. User uploads a plant image (JPG/PNG) and selects one of three models.
3. The frontend sends a `multipart/form-data` POST request to `/predict`.
4. The server checks if the selected model is already loaded. If not, it unloads the current model (freeing GPU/CPU memory) and loads the new one (lazy loading strategy).
5. The image is preprocessed according to the selected model's requirements.
6. Inference is performed; probabilities are extracted via softmax.
7. A JSON response containing the predicted class, confidence score, and full probability breakdown is returned.
8. The frontend renders the results.

---

## 8. Methodology

### 8.1 Dataset Description

**Sources:** Four public Roboflow datasets were used:

| Dataset Name | Roboflow Workspace | Format | Notes |
|---|---|---|---|
| plant-growth-stage-detection | mendozajrl | YOLOv8 | General growth stages |
| plant-growth-stage-detection-ver2 | wwwilson | YOLOv8 | Multi-species |
| bean-plant-growth-stage-dataset | mendozajrl | YOLOv8 | Bean-specific |
| general-plant-growth-stage-model | general-plant-growth-stage-detection-model | YOLOv8 | Diverse plant types |

Additionally, a **pomegranate plant growth dataset** was used independently for training the EfficientNet-B0 and ViT-Base models.

**Classes:**
- **ResNet50V2 (Merged Dataset):** 4 classes — `Germination`, `Vegetative`, `Flowering`, `Harvesting`
- **EfficientNet-B0 & ViT-Base (Pomegranate Dataset):** 5 classes — `Flowering`, `Fruiting`, `Mature`, `Seedling`, `Vegetative`

**Dataset Sizes (ResNet50V2 pipeline — test set):** ~9,603 samples
**Dataset Sizes (EfficientNet-B0 — validation set):** 1,762 samples
**Dataset Sizes (ViT-Base — test set):** 8,837 samples

**Train/Val/Test Split:** 80% / 10% / 10% (using `splitfolders`)

**Class Imbalance Handling:** Balanced class weights were computed using `sklearn.utils.class_weight.compute_class_weight` and applied during training for all models.

### 8.2 Data Preprocessing

**For ResNet50V2 (TensorFlow/Keras):**
- Bounding box crops were extracted from YOLOv8 annotations with 5% padding.
- Raw class labels from four datasets were mapped to a unified 4-class taxonomy using a `LABEL_MAP` dictionary.
- Images resized to **224 x 224** pixels.
- ResNet50V2-specific preprocessing (`preprocess_input`) applied (scales pixel values to [-1, +1]).
- **Training augmentation pipeline (Keras Sequential):**
  - `RandomFlip` (horizontal and vertical)
  - `RandomRotation` (factor=0.2)
  - `RandomZoom` (factor=0.2)
  - `RandomContrast` (factor=0.1)
  - `GaussianNoise` (stddev=0.01)

**For EfficientNet-B0 (PyTorch / Albumentations):**
- Images resized to **224 x 224** pixels using `A.Resize()`.
- Normalized with ImageNet statistics: `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`.

**For ViT-Base/16 (PyTorch / torchvision):**
- Training: `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)`.
- Validation/Test: `Resize((224, 224))`.
- Normalized with ImageNet statistics: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- **MixUp / CutMix regularization:** Applied during training using `timm.data.mixup.Mixup` with `mixup_alpha=0.8`, `cutmix_alpha=1.0`, and `label_smoothing=0.1` to reduce overfitting on the background.

### 8.3 Model Design

#### Model 1: EfficientNet-B0

- **Framework:** PyTorch + `timm` library
- **Architecture:** EfficientNet-B0

| Layer Component | Details |
|---|---|
| Backbone | EfficientNet-B0 (compound scaled MBConv blocks) |
| Pre-training | ImageNet-1K (via `timm`, `pretrained=True`) |
| Input shape | (3, 224, 224) |
| Output head | Linear(1280 → 5), Softmax |
| Parameters | ~5.3 million |

#### Model 2: Vision Transformer (ViT-Base/16)

- **Framework:** PyTorch + `timm` library
- **Architecture:** ViT-Base with 16x16 patch size

| Layer Component | Details |
|---|---|
| Patch embedding | 16x16 patches → 196 tokens |
| Transformer depth | 12 encoder blocks |
| Attention heads | 12 heads per block |
| Hidden dimension | 768 |
| MLP expansion | 3072 (4x hidden dim) |
| Pre-training | ImageNet-21K + ImageNet-1K fine-tune (`pretrained=True` via `timm`) |
| Output head | Linear(768 → 5), Softmax |
| Parameters | ~86 million |

#### Model 3: ResNet50V2

- **Framework:** TensorFlow 2.21 + Keras
- **Architecture:** ResNet50V2 with custom classification head

| Layer Component | Details |
|---|---|
| Backbone | ResNet50V2 (pre-activation residual blocks) |
| Pre-training | ImageNet-1K (`weights='imagenet'`) |
| Input shape | (224, 224, 3) |
| Data augmentation | Keras Sequential augmentation layer |
| Backbone output | GlobalAveragePooling2D |
| Additional layers | BatchNormalization, Dropout(0.4) |
| Output head | Dense(4, activation='softmax', dtype='float32') |
| Parameters | ~23.5 million (backbone) + classification head |

### 8.4 Training Setup

#### EfficientNet-B0 Training

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Base Learning Rate | 1e-4 |
| Max LR (OneCycleLR) | 3e-4 |
| LR Scheduler | OneCycleLR |
| Weight Decay | 1e-5 |
| Batch Size | 32 |
| Max Epochs | 30 |
| Early Stopping | Patience = 5 (on validation loss) |
| Loss Function | CrossEntropyLoss (with class weights) |
| Mixed Precision | Yes (PyTorch AMP — GradScaler) |
| Actual Epochs Run | 16 (early stopping triggered) |

#### ViT-Base/16 Training

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Batch Size | 32 (drop_last=True) |
| Max Epochs | 25 |
| Early Stopping | Patience = 5 (on validation accuracy) |
| Loss Function (train) | SoftTargetCrossEntropy (for MixUp) |
| Loss Function (val) | CrossEntropyLoss |
| Regularization | MixUp (alpha=0.8) + CutMix (alpha=1.0) + Label Smoothing (0.1) |
| Mixed Precision | Yes (PyTorch AMP) |
| Actual Epochs Run | 6 (early stopping triggered) |

#### ResNet50V2 Two-Phase Training

| Hyperparameter | Phase 1 (Head Training) | Phase 2 (Fine-Tuning) |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning Rate | 1e-3 | 1e-5 |
| Batch Size | 32 | 32 |
| Max Epochs | 15 | 30 |
| Layers Frozen | All (base frozen) | All except last 50 |
| Early Stopping | — | Patience = 5 |
| Loss Function | Categorical Crossentropy | Categorical Crossentropy |
| Metrics | Accuracy | Accuracy |
| Mixed Precision | Yes (Keras mixed_float16) | Yes |
| Class Weights | Yes (balanced) | Yes (balanced) |

---

## 9. Implementation

**Compute Platform:** Google Colab (NVIDIA T4 GPU for training all three models)

**Inference / Deployment Platform:** Local machine and Cloud (Docker container via Hugging Face Spaces / GCP Cloud Run)

**Tools and Frameworks:**

| Category | Tool / Library |
|---|---|
| Deep Learning — PyTorch | `torch`, `torchvision`, `timm` |
| Deep Learning — TensorFlow | `tensorflow-cpu==2.21.0`, `keras` |
| Data Augmentation (PyTorch) | `albumentations`, `timm.data.mixup` |
| Data Augmentation (Keras) | Keras built-in layers (`RandomFlip`, `RandomRotation`, etc.) |
| Dataset Download | `roboflow` |
| Dataset Splitting | `split-folders` |
| Metrics | `sklearn.metrics` (classification_report, confusion_matrix) |
| Visualization | `matplotlib`, `seaborn` |
| Web Framework | `Flask==3.1.0`, `flask-cors==5.0.1` |
| WSGI Server | `gunicorn==23.0.0` |
| Containerization | Docker |
| Image Processing | `Pillow`, `numpy` |
| Notebook Environment | Google Colab (Jupyter) |

**Key Implementation Highlights:**

1. **Lazy Model Loading:** Only one model is held in memory at a time. When a new model type is requested, the current model is deleted and garbage-collected (including `torch.cuda.empty_cache()` for PyTorch or `tf.keras.backend.clear_session()` for TensorFlow) before loading the new one.

2. **TensorFlow Lazy Import:** TensorFlow is imported only when the ResNet50V2 model is first requested, with a runtime compatibility patch applied to `keras.layers.Dense.__init__` to handle `quantization_config` kwargs from newer Keras versions.

3. **Unified REST API:** The `/predict` endpoint accepts any model type via a `model_type` form field, returning a consistent JSON schema regardless of which backend was used.

4. **Bounding Box Crop Pipeline (ResNet50V2):** A custom pipeline extracts bounding box crops from YOLOv8-format annotations, maps raw class labels to a unified taxonomy, and saves them into a structured directory for classification training.

---

## 10. Results & Evaluation

### 10.1 Metrics

All models were evaluated using:
- **Accuracy** — overall fraction of correctly classified samples
- **Precision** — per-class true positives / (true positives + false positives)
- **Recall** — per-class true positives / (true positives + false negatives)
- **F1-Score** — harmonic mean of precision and recall
- **Confusion Matrix** — generated for qualitative error analysis
- **Per-Class Accuracy Bar Chart** — visual breakdown of accuracy per class

### 10.2 Results Table

**EfficientNet-B0** (Validation Set, 1,762 samples, 5 classes — Pomegranate Dataset):

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Flowering | 0.92 | 0.92 | 0.92 | 462 |
| Fruiting | 0.82 | 0.95 | 0.88 | 175 |
| Mature | 0.95 | 0.95 | 0.95 | 340 |
| Seedling | 0.91 | 0.89 | 0.90 | 416 |
| Vegetative | 0.97 | 0.92 | 0.95 | 369 |
| **Overall Accuracy** | | | **0.92** | 1,762 |
| Macro Avg | 0.91 | 0.93 | 0.92 | — |
| Weighted Avg | 0.92 | 0.92 | 0.92 | — |

**Training History (EfficientNet-B0):**
- Best validation loss: 0.2517 at Epoch 11
- Early stopping triggered at Epoch 16 (patience=5)

**ViT-Base/16** (Test Set, 8,837 samples, 5 classes — Pomegranate Dataset):

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Flowering | 0.9523 | 0.7100 | 0.8135 | 1,238 |
| Fruiting | 0.8776 | 0.9836 | 0.9276 | 4,941 |
| Mature | 0.9885 | 0.6247 | 0.7656 | 413 |
| Seedling | 0.9131 | 0.8588 | 0.8851 | 2,203 |
| Vegetative | 0.9767 | 1.0000 | 0.9882 | 42 |
| **Overall Accuracy** | | | **0.8975** | 8,837 |
| Macro Avg | 0.9417 | 0.8354 | 0.8760 | — |
| Weighted Avg | 0.9026 | 0.8975 | 0.8937 | — |

**Training History (ViT-Base/16):**
- Best validation accuracy: 90.24% at Epoch 1
- Early stopping triggered at Epoch 6 (patience=5)

**ResNet50V2** (Test Set, 9,603 samples, 4 classes — Merged Multi-Dataset):

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Germination | 0.83 | 0.89 | 0.86 | 1,533 |
| Vegetative | 0.94 | 0.98 | 0.96 | 1,479 |
| Flowering | 0.98 | 0.94 | 0.96 | 4,963 |
| Harvesting | 0.91 | 0.94 | 0.92 | 1,628 |
| **Overall Accuracy** | | | **0.94** | 9,603 |
| Macro Avg | 0.92 | 0.94 | 0.93 | — |
| Weighted Avg | 0.94 | 0.94 | 0.94 | — |

**Training History (ResNet50V2):**
- Phase 1: Best val accuracy 84.45% at Epoch 12 (LR=1e-3, frozen backbone)
- Phase 2: Val accuracy improved to 94.10%+ over ~13 epochs of fine-tuning (LR=1e-5, top 50 layers unfrozen)

**Summary Comparison Table:**

| Model | Architecture | Parameters | Dataset Classes | Test/Val Accuracy | Stopped At Epoch |
|---|---|---|---|---|---|
| EfficientNet-B0 | CNN (MBConv) | ~5.3M | 5 | **92.0%** | 16/30 |
| ViT-Base/16 | Transformer | ~86M | 5 | **89.75%** | 6/25 |
| ResNet50V2 | CNN (Residual) | ~23.5M | 4 | **94.0%** | Phase 2, Epoch ~13 |

### 10.3 Output Screenshots

The application provides a web interface at `http://localhost:7860`. Users upload a plant image, select a model from the dropdown, and receive:
- A predicted growth stage label (e.g., `FRUITING`)
- A confidence percentage (e.g., `96.74%`)
- A full probability breakdown for all classes

**Sample JSON API Response:**
```json
{
  "model_used": "EfficientNet",
  "predicted_class": "fruiting",
  "confidence": 0.9674,
  "breakdown": {
    "flowering": 0.0121,
    "fruiting": 0.9674,
    "mature": 0.0089,
    "seedling": 0.0063,
    "vegetative": 0.0053
  }
}
```

---

## 11. Novelty & Innovation

### What is New in This Work?

1. **Multi-Architecture Benchmark in a Single Application:** Three fundamentally different architectures (compact CNN, deep residual CNN, and pure attention-based Transformer) are trained and deployed within the same application, enabling direct runtime model switching for comparison.

2. **Lazy Model Loading Architecture:** A memory management strategy where only the requested model occupies RAM at any given time. All three models (including a 343 MB ViT and a 357 MB ResNet50V2) are accessible without a GPU, making the system practical for deployment on low-cost cloud instances.

3. **Heterogeneous Framework Integration:** The application bridges PyTorch (EfficientNet, ViT) and TensorFlow/Keras (ResNet50V2) within a single Flask server, with TensorFlow imported lazily. A runtime compatibility patch for `keras.layers.Dense` handles API differences between Keras versions programmatically.

4. **Multi-Dataset Taxonomy Unification Pipeline:** A reusable pipeline downloads YOLOv8-format datasets from four Roboflow sources, crops annotated bounding boxes, and maps heterogeneous class labels to a unified taxonomy using a configurable `LABEL_MAP` dictionary.

5. **MixUp/CutMix Regularization for ViT:** The ViT model was trained with `timm`'s advanced MixUp + CutMix augmentation and Soft Target Cross-Entropy loss, preventing overfitting to background textures — a known problem when training ViT on small agricultural datasets.

---

## 12. Potential Applications

### Industry Applications

- **Smart Agriculture Platforms:** Integration into farm management systems as an automated growth stage monitoring module via mobile or drone image feed.
- **Precision Irrigation & Fertilization:** Growth stage detection can trigger automated resource schedules tailored to each developmental phase.
- **Retail & Supply Chain:** Harvest timing prediction tools for distributors to plan logistics based on predicted field maturity.
- **Controlled Environment Agriculture (CEA):** Indoor/greenhouse facilities using overhead cameras for continuous seedling-to-vegetative monitoring.

### Societal Impact

- **Food Security:** Improved yield predictions and resource optimization contribute to reducing food waste and increasing output.
- **Smallholder Farmer Empowerment:** A web-accessible tool allows farmers in developing countries to access AI-powered monitoring without expensive hardware.
- **Reduced Chemical Overuse:** Timely growth stage detection prevents premature pesticide or fertilizer application, reducing environmental contamination.

### Scalability

- Docker containerization enables horizontal scaling via Kubernetes or Google Cloud Run.
- The REST API design permits integration with mobile apps, IoT sensors, drone pipelines, and other web services.
- The modular model-loading system allows new architectures to be added without structural changes.

---

## 13. Limitations

### Dataset Limitations

- **Class Imbalance:** The merged ResNet50V2 dataset showed significant imbalance, particularly for the `Germination` class. Balanced class weights mitigate but do not fully eliminate the bias.
- **Domain Shift:** EfficientNet-B0 and ViT models were trained on pomegranate images; ResNet50V2 on generalized multi-plant data. Cross-plant predictions may be unreliable.
- **Background Bias:** Cluttered backgrounds (soil, leaves) can confuse classifiers at early stages (Seedling, Germination).
- **Dataset Source Noise:** Community Roboflow datasets may contain mislabeled or ambiguous images.

### Model Limitations

- **ViT Data Hunger:** ViT-Base/16 showed rapid early stopping (6 epochs) and poor recall on minority classes (Mature: 62.47%), suggesting the pomegranate dataset was too small for full convergence.
- **No Ensemble:** The three models operate independently. A soft-voting or stacking ensemble could yield better generalization.
- **Fixed Input Resolution:** All models require 224x224 input; high-resolution images are resized, potentially losing fine-grain detail.

### Deployment Constraints

- **Sequential Model Loading:** Switching models introduces a few seconds of latency while the new model loads.
- **CPU-Only Inference:** The deployment requirements use `torch (CPU)` and `tensorflow-cpu`, increasing prediction latency.
- **Single-Server Architecture:** No support for distributed inference or model parallelism in the current design.

---

## 14. Future Work

### Improvements

1. **Ensemble Prediction:** Soft-vote or learn a meta-classifier over the three model outputs to improve accuracy and robustness.
2. **Explainability (XAI):** Integrate Grad-CAM (for CNNs) and attention map visualization (for ViT) to provide visual explanations of predictions.
3. **Model Distillation:** Distill the large ViT (86M parameters) into a smaller student model for faster CPU inference.

### Larger Datasets

4. **Cross-Crop Dataset Expansion:** Extend training to wheat, rice, corn, and soybean growth stages using iNaturalist and PlantCLEF datasets.
5. **Field Condition Robustness:** Augment with images captured under rain, fog, and nighttime artificial lighting for real-world deployability.
6. **Temporal Sequence Modeling:** Use time-series plant images to model growth trajectories, enabling predictive rather than reactive classification.

### Real-Time Deployment

7. **GPU-Accelerated Cloud Inference:** Migrate to GPU instances with ONNX Runtime or TensorRT optimization for sub-100ms inference latency.
8. **Mobile Application:** Convert models to ONNX or TensorFlow Lite for on-device inference on Android/iOS.
9. **IoT Integration:** Deploy lightweight model variants onto edge devices (Raspberry Pi, NVIDIA Jetson Nano) for real-time, continuous field monitoring.

---

## 15. Conclusion

This project successfully demonstrates that multiple deep learning architectures can be trained, evaluated, and served simultaneously within a single, production-ready web application for plant growth stage classification.

**Summary of Work:**
- Three models were trained with transfer learning from ImageNet: EfficientNet-B0 (PyTorch), ViT-Base/16 (PyTorch), and ResNet50V2 (TensorFlow/Keras).
- A custom data pipeline downloads, crops, relabels, and merges four Roboflow object detection datasets into a unified classification dataset.
- All three models are integrated into a Flask application with a RESTful `/predict` API and a memory-efficient lazy-loading system.
- The application is containerized using Docker and deployable to cloud platforms.

**Key Contributions:**
- A multi-architecture, multi-framework web application for plant growth classification with real-time model switching.
- A reusable data unification pipeline for multi-source agricultural image datasets.
- A lazy model loading strategy enabling three large models to coexist on memory-limited hardware.
- Competitive classification accuracy: **92% (EfficientNet-B0)**, **89.75% (ViT-Base/16)**, **94% (ResNet50V2)**.

**Real-World Significance:**
The system demonstrates a practical, deployable AI solution for precision agriculture. By making state-of-the-art deep learning accessible through a simple web interface — without requiring specialized hardware — this project bridges the gap between research and real-world agricultural application. With further expansion of training data and edge deployment capabilities, this system has genuine potential to improve agricultural efficiency, reduce input waste, and support global food security goals.

---

## 16. References

1. Mohanty, S. P., Hughes, D. P., & Salathe, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419

2. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *Proceedings of the 36th International Conference on Machine Learning (ICML)*. arXiv:1905.11946.

3. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*. arXiv:2010.11929.

4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity mappings in deep residual networks. *ECCV 2016*. arXiv:1603.05027.

5. Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*, 145, 311-318. https://doi.org/10.1016/j.compag.2018.01.009

6. Wightman, R. (2019-2024). PyTorch Image Models (TIMM). GitHub. https://github.com/huggingface/pytorch-image-models

7. Abadi, M., et al. (2016). TensorFlow: Large-scale machine learning on heterogeneous systems. *OSDI 2016*. https://www.tensorflow.org

8. Buslaev, A., Iglovikov, V. I., Khvedchenya, E., Parinov, A., Druzhinin, M., & Kalinin, A. A. (2020). Albumentations: Fast and flexible image augmentations. *Information*, 11(2), 125.

9. Roboflow. (2024). Plant Growth Stage Detection Datasets. https://roboflow.com

10. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
