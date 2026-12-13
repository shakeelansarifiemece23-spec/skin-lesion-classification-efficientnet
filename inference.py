from pathlib import Path

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Model configuration
MODEL_PATH = str(Path(__file__).resolve().parent / "skin_lesion_sqrt_finetuned.keras")
IMG_SIZE = 224

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]


# Load trained model
def load_skin_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    return model


# Build Grad-CAM model
def build_gradcam_model(model):
    base_model = model.get_layer("efficientnetb0")

    grad_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer("top_activation").output,
            base_model.output
        ]
    )

    return grad_model


# Image preprocessing
def preprocess_image(image_path):

    image_bytes = tf.io.read_file(image_path)

    image = tf.image.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))

    image = tf.cast(image, tf.float32)

    return tf.expand_dims(image, axis=0)


# Prediction and Grad-CAM
def predict_with_gradcam(image_path, model, grad_model):

    image = preprocess_image(image_path)

    with tf.GradientTape() as tape:

        conv_outputs, features = grad_model(
            image, training=False
        )

        x = features

        for layer in model.layers[1:]:
            x = layer(x)

        predictions = x

        predicted_index = tf.argmax(
            predictions[0],
            output_type=tf.int32
        )

        class_score = tf.gather(
            predictions[0], predicted_index
        )

    # Calculate gradients
    grads = tape.gradient(class_score, conv_outputs)

    pooled_grads = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    # Generate heatmap
    heatmap = tf.reduce_sum(
        conv_outputs[0] * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (IMG_SIZE, IMG_SIZE)
    ).numpy().squeeze()

    # Prediction results
    probabilities = predictions.numpy()[0]

    predicted_index = int(predicted_index.numpy())

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(probabilities[predicted_index])

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": dict(
            zip(CLASS_NAMES, probabilities.tolist())
        ),
        "heatmap": heatmap,
        "image": image[0].numpy().astype("uint8")
    }


# Visualization
def display_results(result):

    original = result["image"]
    heatmap = result["heatmap"]

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap="jet")
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(original)
    plt.imshow(heatmap, cmap="jet", alpha=0.4)
    plt.title("Grad-CAM Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
