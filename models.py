"""Model loading: primary ResNet50 pickle and HF second-opinion ONNX."""

import pickle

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
