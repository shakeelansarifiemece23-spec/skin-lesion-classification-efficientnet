# Skin Lesion Classification Using EfficientNetB0

An AI-powered skin lesion classification project using Deep Learning and TensorFlow to classify skin lesion images into seven categories.

## Project Overview

This project uses Transfer Learning with EfficientNetB0 to classify skin lesion images from the HAM10000 dataset.

It also includes Grad-CAM explainability to visualize the image regions influencing model predictions and a Streamlit web application for interactive predictions.

## Key Features

- Deep Learning-based image classification.
- EfficientNetB0 transfer learning architecture.
- Seven skin lesion categories.
- Grad-CAM visual explainability.
- Streamlit-based user interface.
- Standalone inference module.

## Technology Stack

- Python
- TensorFlow / Keras
- EfficientNetB0
- OpenCV
- Streamlit
- NumPy
- Matplotlib

## Dataset

**HAM10000 (Human Against Machine with 10000 training images)**

The dataset contains seven skin lesion categories:

| Class | Description |
|---|---|
| akiec | Actinic keratoses |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

## Model Performance

| Metric | Result |
|---|---:|
| Architecture | EfficientNetB0 |
| Test Accuracy | 75.43% |
| Test Loss | 0.6419 |
| Number of Classes | 7 |

## Project Structure

```text
skin-lesion-classification-efficientnet/
│
├── app.py
├── inference.py
├── requirements.txt
├── skin_lesion_sqrt_finetuned.keras
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/shakeelansarifiemece23-spec/skin-lesion-classification-efficientnet.git
```

Navigate to the project directory:

```bash
cd skin-lesion-classification-efficientnet
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize important image regions contributing to model predictions.

## Disclaimer

This project is intended for educational and research purposes only. It is not a medical diagnostic tool and should not be used as a substitute for professional medical advice or diagnosis.

## Author

Developed as a Deep Learning and Computer Vision project.