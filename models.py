"""Model loading: primary ResNet50 pickle and HF second-opinion ONNX."""

import os
import pickle
import tempfile

import numpy as np
import requests
import streamlit as st
from PIL import Image


@st.cache_resource
def load_disease_model():
    try:
        with open('resnet_plant_disease_model.pkl', 'rb') as f:
            data = pickle.load(f)
            
        # Agar dictionary format mein save hua hai
        if isinstance(data, dict):
            return data.get('model'), data.get('class_indices', {})
        # Agar direct keras model object saved hai
        else:
            return data, {}
    except Exception:
        return None, None

HF_ONNX_MODEL_URL = (
    "https://huggingface.co/onnx-community/"
    "mobilenet_v2_1.0_224-plant-disease-identification-ONNX/resolve/main/onnx/model.onnx"
)

HF_ONNX_CONFIG_URL = (
    "https://huggingface.co/onnx-community/"
    "mobilenet_v2_1.0_224-plant-disease-identification-ONNX/resolve/main/config.json"
)

@st.cache_resource(show_spinner=False)
def load_second_opinion_model():
    """Download (once) and load the Hugging Face MobileNetV2 ONNX model.

    38 PlantVillage classes across 14 crops, ~9 MB, runs locally on CPU,
    so no API token or per-request limits are involved.
    """
    import json
    import os
    import tempfile

    import onnxruntime as ort

    cache_dir = os.path.join(tempfile.gettempdir(), "agrismart_hf_model")
    os.makedirs(cache_dir, exist_ok=True)
    model_path = os.path.join(cache_dir, "model.onnx")
    config_path = os.path.join(cache_dir, "config.json")
    for url, path in ((HF_ONNX_MODEL_URL, model_path), (HF_ONNX_CONFIG_URL, config_path)):
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            with open(path, "wb") as handle:
                handle.write(response.content)
    with open(config_path, encoding="utf-8") as handle:
        labels = json.load(handle)["id2label"]
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return session, labels

def second_opinion_prediction(image: Image.Image):
    """Top-3 predictions from the Hugging Face second-opinion model."""
    session, labels = load_second_opinion_model()
    resized = image.convert("RGB").resize((224, 224))
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    array = array.transpose(2, 0, 1)[None, :, :, :]
    logits = session.run(None, {session.get_inputs()[0].name: array})[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities = probabilities / probabilities.sum()
    top_indices = np.argsort(probabilities)[::-1][:3]
    return [(labels[str(index)], float(probabilities[index]) * 100) for index in top_indices]


# Specialized Pakistan-crop models (Hugging Face ONNX, run locally).
SPECIALIZED_CROPS = {
    "Wheat": {
        "url": "https://huggingface.co/RaiyanKhaan/KrishokTech-Models/resolve/main/04_wheat_disease/wheat_disease.onnx",
        "labels": [
            "Wheat - Black Point", "Wheat - Blast", "Wheat - Fusarium Foot Rot",
            "Wheat - Healthy", "Wheat - Healthy Leaf", "Wheat - Leaf Rust",
            "Wheat - Leaf Blight", "Wheat - Powdery Mildew", "Wheat - Stem Rust",
            "Wheat - Stripe Rust", "Wheat - Wheat Blast",
        ],
    },
    "Cotton": {
        "url": "https://raw.githubusercontent.com/Amna-Aziz/Smart-Agriculture-App/main/models/cotton-upload.onnx",
        "labels": [
            "Cotton - Bacterial Blight", "Cotton - Curl Virus",
            "Cotton - Fusarium Wilt", "Cotton - Healthy",
        ],
        "imagenet_norm": True,
        "softmax": True,
    },
    "Rice": {
        "url": "https://huggingface.co/RaiyanKhaan/KrishokTech-Models/resolve/main/03_rice_disease/rice_disease.onnx",
        "labels": [
            "Rice - Other / Unknown", "Rice - Bacterial Leaf Blight", "Rice - Brown Spot",
            "Rice - Healthy Leaf", "Rice - Leaf Blast", "Rice - Leaf Scald",
            "Rice - Narrow Brown Leaf Spot", "Rice - Rice Hispa", "Rice - Sheath Blight",
            "Rice - Tungro",
        ],
    },
}


@st.cache_resource(show_spinner=False)
def load_specialized_model(crop: str):
    """Download (once) and load the wheat/rice ONNX classifier."""
    import onnxruntime as ort

    config = SPECIALIZED_CROPS[crop]
    cache_path = os.path.join(tempfile.gettempdir(), f"agrismart_{crop.lower()}_v2.onnx")
    if not os.path.exists(cache_path):
        response = requests.get(config["url"], timeout=180)
        response.raise_for_status()
        with open(cache_path, "wb") as handle:
            handle.write(response.content)
    return ort.InferenceSession(cache_path, providers=["CPUExecutionProvider"])


def specialized_prediction(crop: str, image) -> list[tuple[str, float]] | None:
    """Top predictions [(label, probability)] from the wheat/rice model."""
    try:
        session = load_specialized_model(crop)
        resized = image.convert("RGB").resize((224, 224))
        array = np.asarray(resized, dtype=np.float32) / 255.0
        if SPECIALIZED_CROPS[crop].get("imagenet_norm"):
            array = (array - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        array = array.transpose(2, 0, 1)[None].astype(np.float32)
        input_name = session.get_inputs()[0].name
        probabilities = session.run(None, {input_name: array})[0][0]
        if SPECIALIZED_CROPS[crop].get("softmax"):
            exp = np.exp(probabilities - probabilities.max())
            probabilities = exp / exp.sum()
        labels = SPECIALIZED_CROPS[crop]["labels"]
        order = np.argsort(probabilities)[::-1]
        return [(labels[i], float(probabilities[i])) for i in order]
    except Exception:
        return None
