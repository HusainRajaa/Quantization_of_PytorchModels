# Quantization of PyTorch Models

## 📌 Project Overview
This repository provides a complete pipeline and collection of models for converting standard PyTorch models (`.pt`) into optimized formats suitable for edge deployment. The primary focus is on **Quantization**, enabling high-accuracy models to run efficiently on mobile devices, IoT hardware, and microcontrollers using TensorFlow Lite (TFLite).

The repository includes scripts for:
1.  **Exporting**: converting `pt` -> `onnx` -> `tf saved_model` -> `tflite`.
2.  **Quantization**: applying optimizations like Int8 and Float16.

---

## 🧠 Theoretical Background

### What is Quantization?
Quantization is the process of reducing the precision of the numbers used to represent a model's parameters (weights) and computations (activations). Deep learning models are typically trained in **Float32** (32-bit floating-point numbers). Quantization maps these values to lower-bit representations, such as **Int8** (8-bit integers).

**Why Quantize?**
*   **Reduced Model Size**: An Int8 model is approximately **4x smaller** than a Float32 model.
*   **Faster Inference**: Integer arithmetic is computationally cheaper and faster on modern CPUs, DSPs (Digital Signal Processors), and NPUs (Neural Processing Units).
*   **Lower Power Consumption**: Moving less data and doing simpler math consumes less battery.

### TFLite Model Types

| Model Type | Precision | Size Reduction | Use Case | Accuracy Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Float32** | 32-bit Float | None (1x) | Baseline for accuracy. Runs on CPU/GPU. | None (Reference) |
| **Float16** | 16-bit Float | ~2x | GPU acceleration on mobile. Good balance if Int8 fails. | Negligible |
| **Int8 (Full Integer)** | 8-bit Integer | ~4x | **Edge TPUs, DSPs, Microcontrollers**. Best performance. | Minor to Moderate |
| **Dynamic Range** | Int8 weights, Float32 activations | ~4x | CPU speedup without needing a representative dataset. | Low |

### Understanding Data Types
*   **Int8**: Uses values from -128 to 127. Used for weights and activations in fully quantized models.
*   **Int16**: Uses values from -32,768 to 32,767. Sometimes used for activation layers that are sensitive to quantization noise (e.g., in audio models or certain RNNs) to preserve accuracy better than Int8, at the cost of slightly lower performance than Int8.
*   **Int32**: Often used for "accumulators" (intermediate summation results) during matrix multiplication to prevent overflow before scaling back down to Int8.

---

## 🔄 Conversion & Quantization Pipeline

The typical workflow implemented in this repository follows these steps:

```mermaid
graph TD
    A[PyTorch Model (.pt)] -->|torch.onnx.export| B[ONNX Model (.onnx)]
    B -->|onnx2tf| C[TensorFlow SavedModel]
    C -->|TFLiteConverter| D{Quantization Strategy}
    D -->|Basic| E[Float32 TFLite]
    D -->|Representative Dataset| F[Int8 Full Integer TFLite]
    D -->|Weight Only| G[Dynamic Range TFLite]
    
    style A fill:#eeac4a,stroke:#333,stroke-width:2px,color:black
    style B fill:#4a90e2,stroke:#333,stroke-width:2px,color:white
    style C fill:#ff6f00,stroke:#333,stroke-width:2px,color:white
    style E fill:#66bb6a,stroke:#333,stroke-width:2px,color:white
    style F fill:#66bb6a,stroke:#333,stroke-width:2px,color:white
    style G fill:#66bb6a,stroke:#333,stroke-width:2px,color:white
```

---

## 📂 Repository Structure

The `Models/` directory serves as the main organized storage for all model artifacts, grouped by their base model name.

```text
.
├── Models/
│   ├── Buffalo_model1/     # Specific generation of Buffalo detection model (.pt, .onnx, .tflite)
│   ├── Det-Type/           # Detection Type classifier (.pt, .onnx, .tflite, Det-Type_saved_model/)
│   ├── best/               # Best SavedModel export (best_saved_model/)
│   ├── best_1/             # Best checkpoint variant 1 (.pt, .onnx, best (1)_saved_model/)
│   ├── best_7/             # Best checkpoint variant 7 (.pt, best (7)_saved_model/)
│   ├── buffalo/            # General buffalo model (.pt, .onnx, *_int8.tflite)
│   ├── cattle_model/       # Cattle breed classification model (.pt, .onnx, saved models, *_int8.tflite)
│   ├── classifier/         # General classifier (classifier_saved_model/)
│   ├── multi/              # Multi-class detection model (.onnx, multi_saved_model/)
│   └── yolo11s-DET-v1/     # YOLOv11 small detection model (.pt, .onnx, yolo11s-DET-v1_saved_model/)
├── scripts/                # Python scripts for conversion and inference
│   ├── detect_cow.py
│   ├── export_tflite.py
│   ├── manual_convert.py
│   ├── predict.py
│   └── run_tflite.py
└── large file/             # Local-only directory (gitignored) for files exceeding GitHub's 100 MB limit
```

---

## 🚀 Usage

### 1. Environment Setup
Construct the python environment:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Converting a Model
To convert a PyTorch model to TFLite (Int8):
```bash
python scripts/export_tflite.py
```

*(Note: Ensure you update paths in the script if they are hardcoded, or pass arguments as supported by the specific script implementation.)*

### 3. Running Inference
To test a `.tflite` model:
```bash
python scripts/run_tflite.py <image_path>
```
