
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os

from inference import (
    load_skin_model,
    build_gradcam_model,
    predict_with_gradcam
)

st.set_page_config(
    page_title="Skin Lesion Classification",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Skin Lesion Classification")
st.write(
    "Experimental skin lesion classification using EfficientNetB0 "
    "and Grad-CAM explainability."
)

st.warning(
    "Research prototype only. This application is not a medical "
    "diagnostic tool. Consult a qualified dermatologist for medical advice."
)

@st.cache_resource
def load_models():
    model = load_skin_model()
    grad_model = build_gradcam_model(model)
    return model, grad_model

with st.spinner("Loading trained model..."):
    model, grad_model = load_models()

st.success("Model loaded successfully.")

# Model-level evaluation metrics
st.subheader("Model Performance")
col1, col2 = st.columns(2)

col1.metric("Test Accuracy", "75.43%")
col2.metric("Test Loss", "0.6419")

st.caption("Previously verified evaluation on the held-out test dataset.")

st.divider()

st.subheader("Upload a Skin Lesion Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", width=350)

    if st.button("Analyze Image", type="primary"):
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded_file.name)[1]
            ) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            with st.spinner("Analyzing image..."):
                result = predict_with_gradcam(
                    temp_path,
                    model,
                    grad_model
                )

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)
            col1.metric(
                "Predicted Class",
                result["predicted_class"]
            )
            col2.metric(
                "Prediction Confidence",
                f'{result["confidence"]:.2%}'
            )

            st.subheader("Class Probabilities")

            probabilities = result["probabilities"]

            for class_name, probability in probabilities.items():
                st.write(f"**{class_name.upper()}** — {probability:.2%}")
                st.progress(float(probability))

            st.subheader("Grad-CAM Explainability")

            image = np.asarray(result["image"])
            if image.ndim == 4:
                image = image[0]

            image = np.clip(image, 0, 255).astype("uint8")
            heatmap = np.asarray(result["heatmap"]).squeeze()

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(image)
            axes[0].set_title("Original Image")

            axes[1].imshow(heatmap, cmap="jet")
            axes[1].set_title("Grad-CAM Heatmap")

            axes[2].imshow(image)
            axes[2].imshow(
                heatmap,
                cmap="jet",
                alpha=0.4
            )
            axes[2].set_title("Grad-CAM Overlay")

            for ax in axes:
                ax.axis("off")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        except Exception as error:
            st.error(f"Analysis failed: {error}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
