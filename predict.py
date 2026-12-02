from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

import config


def load_model():
    try:
        from tensorflow import keras
    except Exception as exc:
        raise RuntimeError("TensorFlow is not installed. Run: pip install -r requirements.txt") from exc

    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {config.MODEL_PATH}. Run: python train_model.py"
        )
    return keras.models.load_model(config.MODEL_PATH, compile=False)


def predict(model: Any, model_input: np.ndarray) -> dict:
    started = perf_counter()
    probabilities = model.predict(model_input, verbose=0)[0]
    elapsed_ms = (perf_counter() - started) * 1000
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])
    top_indices = np.argsort(probabilities)[::-1][:3]
    top_predictions = [
        {"digit": int(index), "probability": float(probabilities[index])}
        for index in top_indices
    ]
    return {
        "digit": predicted_digit,
        "confidence": confidence,
        "probabilities": probabilities.tolist(),
        "top_predictions": top_predictions,
        "prediction_time_ms": elapsed_ms,
    }
