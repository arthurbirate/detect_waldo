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
| Training Duration | Approximately 5.8 min | Approximately 7.1 min |

The results are taken from the best-checkpoint validation outputs recorded in the training notebook.

### Understanding the Evaluation Metrics

| Metric | Description |
|---|---|
| Precision | Measures the proportion of predicted detections that are correct. |
| Recall | Measures the proportion of ground-truth objects successfully detected. |
| Intersection over Union (IoU) | Measures the overlap between predicted and ground-truth bounding boxes. |
| mAP@50 | Measures average precision using an IoU threshold of 0.50. |
| mAP@50:95 | Measures average precision across IoU thresholds ranging from 0.50 to 0.95. |
| F1 Score | Measures the balance between precision and recall. |

### Performance Analysis

#### Precision

YOLOv5 achieved a precision of 94.0%, compared with 93.6% for YOLOv8.

Both architectures demonstrate similar precision, with YOLOv5 achieving a marginally higher proportion of correct predicted detections.

#### Recall

YOLOv8 achieved a recall of 91.1%, compared with 75.6% for YOLOv5.

This represents an improvement of **15.5 percentage points**.

Recall is particularly important for this application because failing to locate the target object is a central problem in densely populated images.

#### Mean Average Precision

YOLOv8 achieved an mAP@50 of 95.3%, outperforming YOLOv5 by 7 percentage points.

At the stricter mAP@50:95 evaluation standard, YOLOv8 achieved 58.1%, compared with 49.8% for YOLOv5.

These results indicate that YOLOv8 provides stronger overall detection performance and bounding box localization on the validation dataset.

### Model Selection

YOLOv8 was selected for integration into the Streamlit application because it achieved higher recall and mean average precision while maintaining precision comparable to YOLOv5.

Although YOLOv5 has a smaller model size and shorter recorded training duration, YOLOv8 offers a more favorable detection performance trade-off for this particular application.

The results are specific to the dataset and experimental configuration used in this project and do not establish universal superiority across all object detection tasks.

## Training Performance Visualizations

The model training notebook includes several analytical visualizations used to evaluate model behavior:

| Visualization | Purpose |
|---|---|
| Confusion Matrix | Examines correct detections, false positives, and missed objects. |
| Normalized Confusion Matrix | Provides a proportional representation of detection outcomes. |
| F1-Confidence Curve | Evaluates the balance between precision and recall across confidence thresholds. |
| Training and Validation Loss Curves | Helps monitor model convergence and identify potential overfitting. |
| Validation Predictions | Provides a qualitative assessment of predicted bounding boxes. |

The complete training logs, performance charts, and experimental outputs are available in the [training notebook](yolov8_yolov5_detectWaldo.ipynb) and the [PDF report](yolov8_yolov5_detectWaldo.pdf).

## Small-Object Detection Using SAHI

### Overview

Slicing Aided Hyper Inference (SAHI) is an inference technique designed to address challenges associated with detecting small objects in large or densely populated images.

When a high-resolution image is resized to match a detector's input dimensions, small objects may lose important visual details.

SAHI addresses this limitation by dividing the original image into smaller regions and applying the object detection model independently to each region.

### SAHI Workflow

1. **Image slicing:** Divide the original image into smaller, overlapping tiles.

2. **Independent inference:** Apply the trained YOLOv8 model to each tile.

3. **Coordinate transformation:** Map predicted bounding box coordinates back to the original image.

4. **Prediction merging:** Combine overlapping detections to produce a unified prediction output.

5. **Result visualization:** Display the detected objects on the original image.

### Inference Configuration

| Parameter | Value |
|---|---:|
| Slice Height | 256 pixels |
| Slice Width | 256 pixels |
| Vertical Overlap | 20% |
| Horizontal Overlap | 20% |
| Application Confidence Threshold | 0.55 |
| Detection Model | YOLOv8 |

Overlapping slices help reduce the risk of missing objects located near tile boundaries.

### Standard YOLO Inference vs. SAHI

| Characteristic | Standard YOLO | YOLO + SAHI |
|---|---|---|
| Image Processing | Entire image | Smaller overlapping image regions |
| Small-Object Detection | Sensitive to image resizing | Designed to preserve more local detail |
| Inference Workload | Lower | Higher |
| High-Resolution Images | May lose fine details | Focuses on localized regions |
| Prediction Processing | Full-image detections | Merged detections across slices |

SAHI is particularly relevant to this project because Waldo often occupies a small region within a much larger illustration.

The repository implements both inference methods for visual comparison. However, separate quantitative validation metrics for SAHI are not reported, so its performance improvement has not been statistically established.

## Streamlit Web Application

The trained YOLOv8 model is integrated into an interactive web application developed using Streamlit.

[Open the Streamlit Application](https://detectwaldo-8q93e9frdqjdgukvgg4h5y.streamlit.app)

The application provides a user-friendly interface for performing object detection without requiring users to interact directly with the model code.

### Application Features

- Upload images in PNG, JPG, JPEG, and WebP formats.
- Preview uploaded images.
- Perform standard YOLOv8 object detection.
- Perform YOLOv8 detection using SAHI.
- Display annotated detection results.
- Automatically select GPU acceleration when CUDA is available, with CPU fallback.

### Application Workflow

```text
Upload Image
     |
     v
Image Loading and Conversion
     |
     v
Load Trained YOLOv8 Weights
     |
     v
Select Inference Method
     |
     v
Object Detection
     |
     v
Bounding Box Visualization
     |
     v
Display Prediction
```

The application uses Pillow to load uploaded images, NumPy to represent image data, PyTorch to manage computation, and SAHI to perform standard and sliced predictions.

Although both YOLOv5 and YOLOv8 were evaluated during model development, the current Streamlit application uses YOLOv8 for both inference modes.

The generated prediction visualization is exported to the `demo_data/` directory.

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning and hardware-accelerated computation |
| Ultralytics YOLOv5 | Baseline object detection model |
| Ultralytics YOLOv8 | Primary object detection model |
| Roboflow | Dataset annotation, management, and export |
| SAHI | Small-object detection through sliced inference |
| Streamlit | Interactive web application development |
| Pillow | Image loading and image format conversion |
| NumPy | Image array manipulation |
| OpenCV | Computer vision dependencies |
| Pandas | Data analysis |
| Matplotlib | Dataset and training visualization |
| Google Colab | GPU-enabled model training |
| Jupyter Notebook | Experimental development and documentation |

## Repository Structure

```text
detect_waldo/
│
├── demo_data/
│   └── prediction_visual.png
│
├── images_waldo/
│   └── Sample detection images
│
├── model/
│   ├── bestModelx5.pt
│   └── bestModelx8.pt
│
├── streamlit/
│   └── app.py
│
├── env/
├── train.py
├── train.ipynb
├── yolov8_yolov5_detectWaldo.ipynb
├── yolov8_yolov5_detectWaldo.pdf
├── yolov5s.pt
├── requirements.txt
├── packages.txt
├── streamlit_link.rtf
└── README.md
```

### File Description

| File or Directory | Description |
|---|---|
| `demo_data/` | Stores generated prediction visualizations. |
| `images_waldo/` | Contains example images for inference experiments. |
| `model/bestModelx5.pt` | Saved YOLOv5 model checkpoint. |
| `model/bestModelx8.pt` | Saved YOLOv8 model checkpoint used by the application. |
| `streamlit/app.py` | Streamlit application and inference logic. |
| `train.py` | Experimental standard and sliced inference script exported from a notebook. |
| `train.ipynb` | Supplementary YOLOv8 and SAHI inference experiments. |
| `yolov8_yolov5_detectWaldo.ipynb` | Main dataset preparation, training, evaluation, and model comparison notebook. |
| `yolov8_yolov5_detectWaldo.pdf` | PDF version of the technical documentation. |
| `yolov5s.pt` | Initial pretrained YOLOv5 weights. |
| `requirements.txt` | Python application dependencies. |
| `packages.txt` | Linux system dependencies for deployment. |
| `streamlit_link.rtf` | Recorded Streamlit deployment URL. |
| `env/` | Existing environment directory. |

## Installation and Local Execution

### 1. Clone the Repository

```bash
git clone https://github.com/arthurbirate/detect_waldo.git
cd detect_waldo
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
pip install ultralytics
```

On Linux, additional system dependencies may be required as specified in `packages.txt`.

### 4. Verify Model Weights

Ensure the trained YOLOv8 checkpoint is available at:

```text
model/bestModelx8.pt
```

The custom checkpoint is necessary for task-specific Waldo detection.

### 5. Launch the Application

Execute the following command from the repository root:

```bash
streamlit run streamlit/app.py
```

Open the application in your browser using the local URL displayed by Streamlit.

### 6. Perform Object Detection

- Upload an image containing Waldo.
- Select **Detect with YOLO** for standard inference.
- Select **Detect with YOLO + SAHI** for sliced inference.
- Examine the annotated prediction results.

## Key Findings

The experimental results demonstrate several important findings:

- YOLOv8 achieved stronger overall detection performance than YOLOv5 on the custom validation dataset.
- YOLOv8 improved recall by 15.5 percentage points, highlighting its suitability for applications where missed detections are particularly undesirable.
- YOLOv5 remains a comparatively lightweight alternative with a smaller model checkpoint.
- Transfer learning enabled both architectures to be adapted to a specialized object detection task using a relatively small dataset.
- SAHI provides a practical approach for addressing small-object detection challenges in high-resolution images.
- Streamlit enables trained computer vision models to be integrated into accessible, interactive applications.

## Limitations

Despite the promising validation results, several limitations should be considered:

- The dataset contains a relatively limited number of annotated images.
- Generalization to substantially different illustration styles has not been independently validated.
- No separate held-out test set performance is reported.
- SAHI introduces additional computational requirements compared with standard inference.
- Quantitative performance comparisons between standard and sliced inference are not reported.
- Inference speed depends on image size, hardware capabilities, and slicing configuration.
- The experimental inference scripts require updates to their checkpoint and example-image paths before standalone execution.

## Future Improvements

Future development could focus on:

- Expanding the dataset to include more diverse images and difficult negative examples.
- Introducing an independent test dataset.
- Applying more extensive data augmentation techniques.
- Benchmarking YOLOv8 with and without SAHI using the same evaluation dataset.
- Optimizing slice dimensions, overlap ratios, and confidence thresholds.
- Measuring inference latency and computational resource consumption.
- Adding YOLOv5 as an alternative model within the application.
- Improving model caching and handling concurrent inference requests.
- Exporting models to optimized formats such as ONNX or TensorRT.
- Improving dependency management and reproducibility.

## Real-World Applications

Although developed around a visual puzzle detection task, the methodologies explored in this project are relevant to broader computer vision applications involving small-object identification.

Potential applications include:

| Application | Relevance |
|---|---|
| Medical Image Analysis | Identifying small regions of interest within high-resolution scans. |
| Satellite Imagery | Detecting small structures and objects across large geographic areas. |
| Industrial Quality Inspection | Identifying small defects on manufactured products. |
| Agricultural Monitoring | Detecting pests or localized crop anomalies. |
| Wildlife Monitoring | Locating small or partially obscured animals within complex environments. |

These represent potential applications of the underlying techniques rather than domains in which the models developed for this project have been validated.

## Skills Demonstrated

- Python Programming
- Computer Vision
- Deep Learning
- Transfer Learning
- Custom Object Detection
- Dataset Preparation and Annotation
- GPU-Accelerated Model Training
- Model Evaluation and Comparative Analysis
- Small-Object Detection
- Image Processing
- Machine Learning Application Development
- Technical Documentation

## Conclusion

This project demonstrates the complete development lifecycle of a custom object detection system, from dataset preparation and deep learning model training to performance evaluation and interactive application development.

The comparative analysis establishes YOLOv8 as the stronger-performing architecture for the experimental Waldo detection dataset, achieving an mAP@50 of 95.3% and a recall of 91.1%.

The integration of SAHI extends the inference workflow to address the challenges associated with detecting small objects within complex, high-resolution images.

Through the combination of computer vision, transfer learning, performance benchmarking, and application development, this project demonstrates how deep learning techniques can be transformed into practical and accessible software solutions.

## References

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [SAHI — Slicing Aided Hyper Inference](https://github.com/obss/sahi)
- [Roboflow](https://roboflow.com/)
- [PyTorch](https://pytorch.org/)
- [Streamlit](https://streamlit.io/)

## Author

**Arthur Birate**

[GitHub Profile](https://github.com/arthurbirate)
