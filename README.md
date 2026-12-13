# Skin Lesion Classification Using EfficientNetB0

An AI-powered skin lesion classification project using Deep Learning, TensorFlow and EfficientNetB0 to classify dermoscopic images into seven skin lesion categories.

The project includes transfer learning, class imbalance handling, Grad-CAM explainability and an interactive Streamlit web application.

## Project Overview

This project uses the HAM10000 dataset to develop a seven-class skin lesion image classification model.

EfficientNetB0 is used as the feature extraction backbone through transfer learning. The model is fine-tuned to improve classification performance.

Grad-CAM is integrated to visualize image regions contributing to model predictions.

## Key Features

- Deep learning-based image classification.
- EfficientNetB0 transfer learning.
- Seven skin lesion categories.
- Class imbalance handling using square-root class weights.
- Fine-tuning of pretrained model layers.
- Grad-CAM visual explainability.
- Interactive Streamlit web application.
- Single-image and batch-image prediction.
- Confidence scores for predicted classes.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep learning framework |
| EfficientNetB0 | Image classification backbone |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Scikit-learn | Model evaluation |
| Matplotlib | Visualization |
| Streamlit | Web application |
| Grad-CAM | Model explainability |

## Dataset

**HAM10000 – Human Against Machine with 10000 training images**

The dataset contains dermoscopic images belonging to seven categories:

| Class | Description |
|---|---|
| akiec | Actinic keratoses |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

The dataset has an imbalanced class distribution. Class weighting was used during training to help address this imbalance.

## Model Architecture

The project uses EfficientNetB0 with transfer learning.

Main workflow:

1. Load and preprocess dermoscopic images.
2. Use pretrained EfficientNetB0 for feature extraction.
3. Add classification layers for seven output classes.
4. Apply square-root class weighting to address class imbalance.
5. Fine-tune selected EfficientNetB0 layers.
6. Evaluate the trained model on a held-out test dataset.

## Model Performance

**Latest verified held-out test accuracy: 74.88%**

| Metric | Result |
|---|---:|
| Architecture | EfficientNetB0 |
| Test Accuracy | 74.88% |
| Test Images | 1,441 |
| Number of Classes | 7 |
| Weighted F1-score | 75.93% |
| Macro F1-score | 56.12% |

### Per-class performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| AKIEC | 31.11% | 41.18% | 35.44% |
| BCC | 60.82% | 66.29% | 63.44% |
| BKL | 54.76% | 54.76% | 54.76% |
| DF | 30.00% | 33.33% | 31.58% |
| MEL | 35.08% | 45.89% | 39.76% |
| NV | 91.17% | 84.80% | 87.87% |
| VASC | 75.00% | 85.71% | 80.00% |

The model performs better on some classes than others. In particular, minority classes remain challenging.

## Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize image regions that contribute to the model's predictions.

The implementation uses EfficientNetB0's `top_activation` layer to generate the activation heatmap.

The application displays:

- Original input image.
- Grad-CAM heatmap.
- Grad-CAM overlay.

These visualizations provide an approximate explanation of model behavior and do not establish clinical reliability.

## Streamlit Application

The project includes an interactive Streamlit application.

Features:

- Upload a skin lesion image.
- View the predicted class.
- View class-wise prediction probabilities.
- Generate Grad-CAM visualizations.
- Perform batch image predictions.
- Download batch prediction results as CSV.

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

Navigate to the project:

```bash
cd skin-lesion-classification-efficientnet
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Limitations

- The model supports only the seven classes included in HAM10000.
- It is not designed to identify normal skin or unknown categories.
- Class imbalance affects performance, particularly for minority classes.
- Prediction confidence does not guarantee prediction correctness.
- Grad-CAM visualizations are approximate and should not be interpreted as clinical evidence.
- The model has not undergone clinical validation or external clinical testing.

## Disclaimer

This project is developed for educational and research purposes only.

It is not a medical diagnostic tool and must not be used to diagnose skin cancer or make treatment decisions. Consult a qualified healthcare professional for medical assessment.

## Author

Developed as a Deep Learning and Computer Vision project using Python, TensorFlow and Streamlit.
