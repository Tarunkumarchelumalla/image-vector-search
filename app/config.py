import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_DIR = os.path.join(BASE_DIR, "data", "local_images")
INDEX_PATH = os.path.join(BASE_DIR, "data", "image.index")
FILENAMES_PATH = os.path.join(BASE_DIR, "data", "filenames.pkl")

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
