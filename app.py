"""Stand-alone Gradio web application for the Flower Identifier project."""

import json
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)
THRESHOLD = 0.70  # Updated after Milestone 5 threshold evaluation

model = tf.keras.models.load_model(BASE_DIR / "flower_model.keras")
with open(BASE_DIR / "class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)


def classify(img):
    """Classify a single uploaded RGB image and apply a confidence threshold."""
    if img is None:
        return {}, "Please upload a photo of a flower."

    # Keep pixel values in 0-255 float32 because the saved model applies MobileNetV2 preprocess_input.
    arr = tf.image.resize(np.array(img, dtype="float32"), IMG_SIZE)[None, ...]
    probs = model.predict(arr, verbose=0)[0]
    scores = {name: float(prob) for name, prob in zip(class_names, probs)}
    best = max(scores, key=scores.get)

    if scores[best] >= THRESHOLD:
        msg = f"Best match: **{best}** ({scores[best]:.0%} confident)."
    else:
        msg = (
            "**Not sure.** This may not be one of the 5 flowers I know "
            "(daisy, dandelion, rose, sunflower, tulip). Try a clear close-up."
        )
    return scores, msg


DESCRIPTION = (
    "Proof-of-concept flower classifier recognising 5 common garden flowers: "
    "**daisy, dandelion, roses, sunflowers, and tulips**.\n\n"
    "**Responsible AI note:** Predictions below the confidence threshold return *Not sure*. "
    "Do **not** use this app to identify other plant species or make health, pet-safety, or edibility decisions."
)

demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", image_mode="RGB", label="Upload a flower photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Top predictions"),
        gr.Markdown(label="Result"),
    ],
    title="Flower Identifier",
    description=DESCRIPTION,
)

if __name__ == "__main__":
    demo.launch()
