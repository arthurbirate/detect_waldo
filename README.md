# Waldo Detection — Deep Learning and Computer Vision

**Custom Object Detection Using YOLOv5, YOLOv8 and Slicing Aided Hyper Inference (SAHI)**

Python | PyTorch | Computer Vision | Deep Learning | Streamlit

## Project Overview

This project develops a computer vision system capable of automatically detecting and locating Waldo within complex, densely populated illustrations.

The primary challenge involves identifying a small target object surrounded by numerous visually similar objects, overlapping elements, and distracting backgrounds.

The project implements and evaluates two deep learning object detection architectures, YOLOv5 and YOLOv8, while exploring Slicing Aided Hyper Inference (SAHI) as a technique for detecting small objects within high-resolution images.

The trained YOLOv8 model is integrated into an interactive Streamlit application that allows users to upload images and compare standard object detection with sliced inference.

**Application:** [Launch Find Waldo](https://detectwaldo-8q93e9frdqjdgukvgg4h5y.streamlit.app)

**Technical documentation:** [Model Training and Evaluation](yolov8_yolov5_detectWaldo.ipynb) | [PDF Report](yolov8_yolov5_detectWaldo.pdf)

## Detection Results

![Waldo Object Detection Results](demo_data/prediction_visual.png)

The system generates an annotated image containing bounding boxes around detected instances of Waldo, allowing users to visually identify the model's predictions.

## Problem Statement

Conventional object detection becomes increasingly challenging when target objects occupy a small proportion of an image.

Waldo detection presents several computer vision challenges:

- Small objects relative to overall image dimensions.
- Densely populated and visually complex backgrounds.
- Partial occlusion by surrounding objects and characters.
- Similar visual characteristics between target and non-target objects.
- Potential loss of spatial information during image resizing.

Standard object detection models may struggle to retain sufficient visual information when processing large images at a fixed input resolution.

This project investigates how transfer learning, model architecture selection, and sliced inference can address these challenges.

## Project Objectives

- Prepare a custom annotated dataset for single-class object detection.
- Fine-tune pretrained YOLOv5 and YOLOv8 models.
- Evaluate and compare both architectures using standard object detection metrics.
- Investigate small-object detection using SAHI.
- Develop an interactive application for image-based inference.
- Demonstrate the complete workflow from model training to application integration.

## Dataset Preparation

The dataset was prepared and managed using Roboflow, which provides tools for image annotation, dataset organization, versioning, and export.

The detection task consists of a single target class: `waldo`.

Images are annotated using bounding boxes that identify the spatial location of the target object. The dataset is exported in YOLO-compatible formats for training both model architectures.

### Dataset Distribution

| Dataset Split | Number of Images | Proportion |
|---|---:|---:|
| Training | 175 | 79.9% |
| Validation | 44 | 20.1% |
| Total | 219 | 100% |

The validation dataset contains 45 annotated object instances across 44 images.

The training dataset is used to optimize model parameters, while the validation dataset is used to monitor detection performance during and after training.

A separate collection of example images is available in the `images_waldo/` directory for qualitative inference experiments.

### Dataset Configuration

The Roboflow dataset is exported with a `data.yaml` configuration file that defines the dataset paths, class count, and class names.

Separate YOLOv5 and YOLOv8 exports are used to ensure compatibility with the respective training environments.

## Technical Architecture

The project follows an end-to-end machine learning pipeline:

```text
Image Collection and Annotation
              |
              v
    Dataset Preparation
          Roboflow
              |
              v
   Training and Validation Split
              |
       +------+------+
       |             |
       v             v
     YOLOv5        YOLOv8
       |             |
       +------+------+
              |
              v
      Model Evaluation
              |
              v
       YOLOv8 Inference
              |
       +------+------+
       |             |
       v             v
    Standard       Sliced
    Inference      Inference
                   (SAHI)
       |             |
       +------+------+
              |
              v
    Streamlit Application
              |
              v
    Annotated Predictions
```

## Model Development

### YOLOv5

YOLOv5 is a single-stage object detection architecture designed to predict object categories and bounding box coordinates within a unified inference pipeline.

The project uses the pretrained YOLOv5s variant as a starting point for transfer learning.

Rather than training a model from scratch, pretrained weights are fine-tuned on the custom Waldo dataset. This approach enables the model to adapt previously learned visual features to the specific detection task while limiting computational requirements.

### YOLOv8

YOLOv8 is an object detection architecture that incorporates an anchor-free detection head and architectural improvements over previous YOLO generations.

The YOLOv8s variant is fine-tuned on the same custom dataset to evaluate whether its architecture provides stronger detection and localization performance.

Both models are trained using comparable configurations to support a meaningful performance comparison.

## Training Configuration

| Parameter | YOLOv5s | YOLOv8s |
|---|---|---|
| Initial Weights | yolov5s.pt | yolov8s.pt |
| Training Epochs | 80 | 80 |
| Image Resolution | 640 × 640 | 640 × 640 |
| Batch Size | 16 | 16 |
| Optimizer | SGD | SGD |
| Object Classes | 1 | 1 |
| Training Images | 175 | 175 |
| Validation Images | 44 | 44 |
| Training Hardware | NVIDIA Tesla T4 | NVIDIA Tesla T4 |

Model training was performed in a GPU-enabled Google Colab environment using PyTorch and CUDA acceleration.

Stochastic Gradient Descent (SGD) was used to optimize model parameters by progressively minimizing the training loss.

### YOLOv8 Training

```bash
yolo task=detect mode=train \
    model=yolov8s.pt \
    data=path/to/data.yaml \
    epochs=80 \
    imgsz=640 \
    batch=16 \
    optimizer=SGD \
    plots=True
```

### YOLOv5 Training

```bash
python train.py \
    --img 640 \
    --batch 16 \
    --epochs 80 \
    --data path/to/data.yaml \
    --weights yolov5s.pt \
    --optimizer SGD \
    --cache
```

The YOLOv5 command is intended to be executed from the official Ultralytics YOLOv5 training repository, rather than the local experimental `train.py` script.

The dataset paths must be adjusted to match the local dataset configuration.

## Model Evaluation

Both architectures were evaluated using standard object detection metrics, including precision, recall, mean average precision, and bounding box localization performance.

### Performance Comparison

| Evaluation Metric | YOLOv5s | YOLOv8s |
|---|---:|---:|
| Precision | 94.0% | 93.6% |
| Recall | 75.6% | **91.1%** |
| mAP@50 | 88.3% | **95.3%** |
| mAP@50:95 | 49.8% | **58.1%** |
| Fused Model Parameters | 7.01M | 11.13M |
| Best Checkpoint Size | 14.4 MB | 22.5 MB |
| Training Duration | Approximately 5.
