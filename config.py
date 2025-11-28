import os

IMAGE_SIZE = (224, 224)

# paths
MODEL_SAVE_DIR = "checkpoints"
MODEL_NAME = "phase2_best.h5"
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, MODEL_NAME)

CLASS_MAPPINGS_JSON = "class_mappings.json"
