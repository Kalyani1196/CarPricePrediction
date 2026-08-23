# ================================================================
# IMAGE FEATURE EXTRACTION MODULE
# ================================================================
# Provides:
#   predict_car_type(uploaded_file): detects car type using MobileNetV2
# ================================================================

import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import (MobileNetV2,preprocess_input,decode_predictions,)  # type: ignore
from tensorflow.keras.preprocessing import image  # type: ignore
from PIL import Image

# ------------------------------------------------
# Load MobileNetV2 model globally (lightweight + fast)
# ------------------------------------------------
model = MobileNetV2(weights="imagenet")


def predict_car_type(uploaded_file):
    """
    Predicts the general car type (e.g., Sports Car, SUV, Sedan)
    using MobileNetV2 pretrained on ImageNet.
    """
    try:
        uploaded_file.seek(0)
        img = Image.open(uploaded_file).convert("RGB")
        img = img.resize((224, 224))

        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        preds = model.predict(x)
        decoded = decode_predictions(preds, top=3)[0]

        # Look for keywords related to cars
        for _, label, prob in decoded:
            if any(k in label.lower() for k in ["car", "truck", "van", "jeep", "wagon"]):
                return label.replace("_", " ").title()

        # fallback to top prediction
        return decoded[0][1].replace("_", " ").title()
    except Exception as e:
        return f"Error analyzing image: {e}"
