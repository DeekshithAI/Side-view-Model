import tensorflow as tf
import numpy as np
import json
import os
import random
import config
from ood_detection import OODDetector


# -------------------------------------------
# FIXED: STRICT RANDOM RECOMMENDATIONS
# -------------------------------------------

HEALTHY_RECOMMENDATIONS = [
    "Maintain regular watering schedule",
    "Ensure proper sunlight exposure",
    "Continue standard nutrient management",
    "Monitor for pests weekly",
    "Remove weeds near the tree base"
]

UNHEALTHY_RECOMMENDATIONS = [
    "Remove affected leaves to prevent spread",
    "Improve irrigation and drainage conditions",
    "Apply recommended organic pesticides",
    "Avoid overwatering until recovery",
    "Trim infected parts immediately"
]

HEALTHY_FERTILIZERS = [
    "NPK 17-17-17 (balanced)",
    "Organic compost",
    "Neem-based soil conditioner",
    "Seaweed extract foliar spray",
    "Vermicompost powder"
]

UNHEALTHY_FERTILIZERS = [
    "Potassium-rich fertilizer",
    "Copper-based fungicide",
    "Boron micronutrient spray",
    "Sulphur-based fungicide",
    "Bio-potash"
]


# -------------------------------------------------
# STRICT COCONUT TREE VALIDATION (STRONGEST)
# -------------------------------------------------
VALID_PARTS = ["bud", "stem", "leaves"]

def is_valid_coconut_part(label: str, conf: float):
    """
    Reject ANY image where:
    - predicted part is NOT coconut related
    - confidence < 0.70
    - label unknown
    """
    if not label:
        return False

    if label.lower() not in VALID_PARTS:
        return False

    if conf < 0.70:   # strong validation
        return False

    return True


# -------------------------------------------------
# MODEL PREDICTOR (FINAL VERSION)
# -------------------------------------------------

class MultiTaskPredictor:
    def __init__(self, model_path):
        print(f"Loading model: {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        self.ood = OODDetector()

        with open(config.CLASS_MAPPINGS_JSON, "r") as f:
            mappings = json.load(f)

        self.part_classes = mappings["part_classes"]
        self.status_classes = mappings["status_classes"]

    def preprocess(self, image_path):
        img = tf.io.read_file(image_path)
        img = tf.image.decode_image(img, channels=3)
        img = tf.image.resize(img, config.IMAGE_SIZE)
        img = img / 255.0
        return tf.expand_dims(img, 0)

    def predict(self, image_path):
        img = self.preprocess(image_path)
        part_pred, status_pred = self.model.predict(img, verbose=0)

        part_idx = int(np.argmax(part_pred[0]))
        status_idx = int(np.argmax(status_pred[0]))

        part_conf = float(part_pred[0][part_idx])
        status_conf = float(status_pred[0][status_idx])

        part_label = self.part_classes[part_idx]
        status_label = self.status_classes[status_idx]

        # -------------------------
        # OOD CHECK (low confidence)
        # -------------------------
        is_ood, ood_reason = self.ood.check(part_conf, status_conf)

        # -------------------------
        # STRICT COCONUT VALIDATION
        # -------------------------
        if is_ood or not is_valid_coconut_part(part_label, part_conf):
            return {
                "error": "Enter a valid coconut tree image",
                "is_out_of_distribution": True,
                "reason": "Image is not a coconut tree or has very low confidence"
            }

        # -------------------------
        # HEALTHY CHECK
        # -------------------------
        is_healthy = status_label.lower() == "healthy"

        # -------------------------
        # RANDOM PICKS (3 items always)
        # -------------------------
        recommendations = random.sample(
            HEALTHY_RECOMMENDATIONS if is_healthy else UNHEALTHY_RECOMMENDATIONS,
            3
        )

        fertilizers = random.sample(
            HEALTHY_FERTILIZERS if is_healthy else UNHEALTHY_FERTILIZERS,
            3
        )

        # -------------------------
        # FINAL JSON (used by Flutter)
        # -------------------------
        result = {
            "image_path": image_path,

            "part": {
                "prediction": part_label,
                "confidence": round(part_conf, 3)
            },

            "status": {
                "prediction": status_label,
                "confidence": round(status_conf, 3)
            },

            "recommendations": recommendations,
            "fertilizers": fertilizers,

            "is_out_of_distribution": False,
            "reason": "OK"
        }

        return result
