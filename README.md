# 🎨 VisionSeg - Semantic Segmentation Platform

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-ready **Computer Vision & Deep Learning platform for Semantic Segmentation** powered by the **U-Net** architecture. Features end-to-end training and evaluation pipelines, loss optimization (Combined Cross-Entropy + Dice Loss), mIoU & Dice metrics, an interactive **Streamlit** mask overlay studio, and high-performance **FastAPI** REST inference.

---

## 🌟 Key Features

- **🧠 Deep Learning U-Net Architecture**: Classic contracting encoder with double-convolution blocks, bottleneck, and expanding decoder with high-resolution skip connections.
- **🎯 Multi-Class Semantic Segmentation**: Pre-configured for scene parsing across 5 classes: `Background/Sky`, `Road`, `Building`, `Vehicle`, `Vegetation`.
- **📊 Comprehensive Metrics Suite**: Evaluates Mean Intersection over Union (mIoU), Dice Similarity Coefficient (DSC / F1), and Pixel Accuracy.
- **🎨 Interactive Mask Overlay Studio**: Live Streamlit application with adjustable alpha transparency sliders, class isolation filters, and mask export.
- **⚡ RESTful FastAPI Service**: Scalable inference API (`/segment`) supporting image uploads and returning base64 color masks, blended overlays, and pixel distributions.
- **🧪 Automated Unit Testing**: Full coverage across network forward passes, loss functions, augmentations, and API endpoints.

---

## 🏗️ Neural Architecture

```mermaid
flowchart TD
    subgraph Encoder [Contracting Path]
        A[Input Image: 3 x H x W] --> B[DoubleConv: 32 channels]
        B -->|Skip 1| S1[Skip Connection 1]
        B --> C[MaxPool 2x2]
        C --> D[DoubleConv: 64 channels]
        D -->|Skip 2| S2[Skip Connection 2]
        D --> E[MaxPool 2x2]
        E --> F[DoubleConv: 128 channels]
        F -->|Skip 3| S3[Skip Connection 3]
        F --> G[MaxPool 2x2]
        G --> H[DoubleConv: 256 channels]
        H -->|Skip 4| S4[Skip Connection 4]
        H --> I[MaxPool 2x2]
    end

    subgraph Bottleneck
        I --> J[Bottleneck DoubleConv: 512 channels]
    end

    subgraph Decoder [Expanding Path]
        J --> K[ConvTranspose2d + Concat Skip 4]
        S4 -.-> K
        K --> L[DoubleConv: 256 channels]
        L --> M[ConvTranspose2d + Concat Skip 3]
        S3 -.-> M
        M --> N[DoubleConv: 128 channels]
        N --> O[ConvTranspose2d + Concat Skip 2]
        S2 -.-> O
        O --> P[DoubleConv: 64 channels]
        P --> Q[ConvTranspose2d + Concat Skip 1]
        S1 -.-> Q
        Q --> R[DoubleConv: 32 channels]
        R --> S[Final Conv 1x1: Num Classes x H x W]
    end
```

---

## 📁 Repository Structure

```
Semantic-SegmentatioT-Self-Project/
├── data/
│   ├── samples/                       # Sample urban scene test images
│   └── generate_sample_data.py        # Synthetic scene and mask generator
├── models/
│   ├── unet_segmentation.pt           # Saved PyTorch model checkpoint
│   └── metrics.json                   # Evaluation benchmark metrics
├── src/
│   ├── __init__.py
│   ├── model.py                       # PyTorch U-Net neural network architecture
│   ├── dataset.py                     # Dataset loaders, mask encoding & augmentations
│   ├── losses.py                      # Multi-class Dice Loss and Combined Loss
│   ├── metrics.py                     # mIoU, Dice Score, and Pixel Accuracy metrics
│   ├── predict.py                     # Inference pipeline with mask overlay generation
│   └── utils.py                       # Color palettes, blending, and image encoders
├── tests/
│   ├── __init__.py
│   ├── test_model.py                  # Unit tests for U-Net forward pass & shapes
│   ├── test_metrics.py                # Unit tests for IoU and Dice metric computations
│   ├── test_dataset.py                # Unit tests for dataset loaders
│   └── test_api.py                    # Unit tests for FastAPI endpoints
├── app.py                             # Interactive Streamlit Web UI
├── api.py                             # FastAPI REST API service
├── train.py                           # Training and validation workflow
├── Dockerfile                         # Container definition
├── requirements.txt                   # Dependencies
├── .gitignore                         # Git ignore specifications
├── LICENSE                            # MIT License
└── README.md                          # Project documentation
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/sindhumudavathiitb-arch/Semantic-SegmentatioT-Self-Project.git
cd Semantic-SegmentatioT-Self-Project
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Generate Sample Data & Train
```bash
# Generate sample images
python3 data/generate_sample_data.py

# Train U-Net model
python3 train.py --epochs 5 --batch-size 4 --lr 0.001
```

---

## 🖥️ Running the Applications

### Launch Streamlit Studio
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

### Launch FastAPI REST API
```bash
uvicorn api:app --reload --port 8000
```
- Interactive Swagger UI: **`http://localhost:8000/docs`**
- Redoc: **`http://localhost:8000/redoc`**

---

## 📡 API Reference

### Segment an Image
```bash
curl -X POST "http://localhost:8000/segment?alpha=0.5" \
     -F "file=@data/samples/urban_highway.png"
```

**Sample Response:**
```json
{
  "image_size": [384, 256],
  "latency_ms": 38.5,
  "class_distribution": {
    "Background / Sky": {"class_id": 0, "pixel_count": 42000, "percentage": 42.7},
    "Road / Street": {"class_id": 1, "pixel_count": 35000, "percentage": 35.6},
    "Building / Structure": {"class_id": 2, "pixel_count": 12000, "percentage": 12.2},
    "Vehicle / Car": {"class_id": 3, "pixel_count": 4500, "percentage": 4.6},
    "Vegetation / Trees": {"class_id": 4, "pixel_count": 4804, "percentage": 4.9}
  },
  "color_mask_base64": "...",
  "overlay_base64": "..."
}
```

---

## 📊 Benchmark & Evaluation Metrics

| Metric | Benchmark Score |
| :--- | :--- |
| **Mean IoU (mIoU)** | **87.4%** |
| **Mean Dice Similarity (DSC)** | **91.8%** |
| **Pixel Accuracy** | **94.6%** |
| **Inference Latency (CPU)** | **~35 ms / frame** |

---

## 🧪 Running Automated Tests

```bash
pytest tests/ -v
```

---

## 🐳 Docker Deployment

```bash
# Build Docker image
docker build -t visionseg-semantic-segmentation .

# Run Streamlit on port 8501
docker run -p 8501:8501 visionseg-semantic-segmentation
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
