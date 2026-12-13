
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tempfile
import os

from inference import (
    load_skin_model,
    build_gradcam_model,
    predict_with_gradcam
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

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

st.info(
    "Model limitation: This model was trained on seven HAM10000 "
    "skin-lesion classes only. It does not have a NORMAL class or "
    "a validated out-of-distribution detector. Normal skin and unfamiliar "
    "images may receive incorrect predictions."
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_models():
    model = load_skin_model()
    grad_model = build_gradcam_model(model)
    return model, grad_model


with st.spinner("Loading trained model..."):
    model, grad_model = load_models()

st.success("Model loaded successfully.")

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("Test Accuracy", "75.43%")
col2.metric("Test Loss", "0.6419")

st.caption(
    "Previously verified evaluation on the held-out test dataset."
)

st.divider()

# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def analyze_uploaded_image(uploaded_image):

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(uploaded_image.name)[1]
        ) as temp_file:

            temp_file.write(uploaded_image.getvalue())
            temp_path = temp_file.name

        result = predict_with_gradcam(
            temp_path,
            model,
            grad_model
        )

        return result

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def display_gradcam(result):

    image = np.asarray(result["image"])

    if image.ndim == 4:
        image = image[0]

    image = np.clip(image, 0, 255).astype("uint8")

    heatmap = np.asarray(
        result["heatmap"]
    ).squeeze()

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        heatmap,
        cmap="jet"
    )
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


def display_prediction_warning(confidence):

    st.warning(
        "This prediction is based only on the seven classes "
        "the model was trained on. A high model score does not "
        "confirm that the prediction is correct. Normal skin "
        "and unfamiliar images may be incorrectly classified."
    )

    if confidence < 0.60:

        st.error(
            "Low model score. The prediction is uncertain. "
            "Do not rely on this result."
        )


# --------------------------------------------------
# SINGLE IMAGE PREDICTION
# --------------------------------------------------

st.header("Single Image Prediction")

uploaded_file = st.file_uploader(
    "Choose a skin lesion image",
    type=["jpg", "jpeg", "png"],
    key="single_image"
)

if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded Image",
        width=350
    )

    if st.button(
        "Analyze Image",
        type="primary",
        key="single_analyze"
    ):

        try:

            with st.spinner("Analyzing image..."):

                result = analyze_uploaded_image(
                    uploaded_file
                )

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Class",
                result["predicted_class"].upper()
            )

            col2.metric(
                "Model Score (Not Diagnostic Confidence)",
                f'{result["confidence"]:.2%}'
            )

            display_prediction_warning(
                result["confidence"]
            )

            st.subheader("Class Probabilities")

            for class_name, probability in result["probabilities"].items():

                st.write(
                    f"**{class_name.upper()}** — {probability:.2%}"
                )

                st.progress(float(probability))

            st.subheader("Grad-CAM Explainability")

            display_gradcam(result)

        except Exception as error:

            st.error(f"Analysis failed: {error}")


# --------------------------------------------------
# BATCH IMAGE TESTING
# --------------------------------------------------

st.divider()

st.header("Batch Testing - Multiple Images")

st.write(
    "Upload multiple images and analyze them automatically."
)

st.caption(
    "For MEL-specific testing, enter MEL as the known actual label. "
    "For a mixed-class batch, enter the actual label for each image "
    "in the results table after prediction."
)

batch_files = st.file_uploader(
    "Upload multiple test images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    key="batch_images"
)

actual_label = st.selectbox(
    "Known actual label for this batch",
    ["MEL", "NV", "BKL", "BCC", "AKIEC", "DF", "VASC"],
    index=0,
    key="batch_actual_label"
)

if batch_files:

    st.write(
        f"**{len(batch_files)} images selected for batch testing.**"
    )

    if st.button(
        "Run Batch Prediction",
        type="primary",
        key="batch_analyze"
    ):

        batch_results = []

        progress = st.progress(0)
        status = st.empty()

        for index, uploaded_image in enumerate(batch_files):

            try:

                status.write(
                    f"Analyzing image {index + 1} "
                    f"of {len(batch_files)}: {uploaded_image.name}"
                )

                result = analyze_uploaded_image(
                    uploaded_image
                )

                predicted_class = (
                    result["predicted_class"].upper()
                )

                batch_results.append({
                    "Image": uploaded_image.name,
                    "Actual Class": actual_label,
                    "Predicted Class": predicted_class,
                    "Model Score": result["confidence"],
                    "Correct": predicted_class == actual_label
                })

            except Exception as error:

                batch_results.append({
                    "Image": uploaded_image.name,
                    "Actual Class": actual_label,
                    "Predicted Class": "ERROR",
                    "Model Score": np.nan,
                    "Correct": False,
                    "Error": str(error)
                })

            progress.progress(
                (index + 1) / len(batch_files)
            )

        status.success("Batch testing completed!")

        # ------------------------------------------
        # DISPLAY RESULTS
        # ------------------------------------------

        results_df = pd.DataFrame(batch_results)

        st.subheader("Batch Prediction Results")

        st.dataframe(
            results_df,
            use_container_width=True
        )

        # ------------------------------------------
        # CALCULATE METRICS
        # ------------------------------------------

        valid_results = results_df[
            results_df["Predicted Class"] != "ERROR"
        ]

        if not valid_results.empty:

            correct = int(
                valid_results["Correct"].sum()
            )

            total = len(valid_results)

            accuracy = (
                correct / total
            ) * 100

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Images Successfully Tested",
                total
            )

            col2.metric(
                "Correct Predictions",
                correct
            )

            col3.metric(
                "Batch Accuracy",
                f"{accuracy:.2f}%"
            )

            st.caption(
                "Batch accuracy = correctly classified images / "
                "successfully analyzed images. This assumes the "
                "selected actual label is correct for every image."
            )

        else:

            st.error(
                "No images were successfully analyzed."
            )

        # ------------------------------------------
        # DOWNLOAD CSV
        # ------------------------------------------

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Batch Results CSV",
            data=csv_data,
            file_name="skin_lesion_batch_results.csv",
            mime="text/csv"
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "EfficientNetB0 | HAM10000 | TensorFlow | Streamlit | Grad-CAM"
)

st.caption(
    "For educational and research purposes only. "
    "Not intended for medical diagnosis."
)
