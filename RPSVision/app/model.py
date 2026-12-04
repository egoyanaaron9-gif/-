"""Model loading and inference helpers. TensorFlow is imported lazily."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings


def load_model_bundle(settings: Settings) -> tuple[Any, list[str]]:
    model_path = Path(settings.model_path)
    names_path = Path(settings.class_names_path)

    if not model_path.is_file():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    if not names_path.is_file():
        raise FileNotFoundError(f"Файл классов не найден: {names_path}")

    with names_path.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    if not isinstance(class_names, list) or len(class_names) != 3:
        raise ValueError("В class_names.json должны быть ровно три класса.")
    if not all(isinstance(name, str) and name for name in class_names):
        raise ValueError("Названия классов должны быть непустыми строками.")

    # TensorFlow is only needed when the real model is loaded.
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)

    input_shape = model.input_shape
    output_shape = model.output_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if isinstance(output_shape, list):
        output_shape = output_shape[0]

    if tuple(input_shape[1:]) != (128, 128, 3):
        raise ValueError(f"Ожидался вход модели (128, 128, 3), получен {input_shape}.")
    if int(output_shape[-1]) != len(class_names):
        raise ValueError("Число выходов модели не совпадает с количеством классов.")

    return model, class_names


def predict_probabilities(model: Any, image: np.ndarray) -> np.ndarray:
    batch = np.expand_dims(image, axis=0)
    output = model.predict(batch, verbose=0)
    probabilities = np.asarray(output, dtype=np.float32)

    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise ValueError("Модель вернула результат неожиданной формы.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Модель вернула некорректные вероятности.")

    return probabilities[0]
