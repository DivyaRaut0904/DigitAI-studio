from PIL import Image
import numpy as np

from preprocessing import pil_to_model_input


def prepare_pil_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    return pil_to_model_input(image)
