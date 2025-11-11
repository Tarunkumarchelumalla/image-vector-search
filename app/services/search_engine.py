import faiss
import pickle
import numpy as np
import io
import base64
from app.models.clip_model import get_embedding
from app.config import INDEX_PATH, FILENAMES_PATH
from PIL import Image


def search_image(base64_image: str, top_k=5):
    img_bytes = base64.b64decode(base64_image.split(",")[1])
    query_img = Image.open(io.BytesIO(img_bytes))

    query_emb = get_embedding(query_img)
    query_emb = np.array(query_emb, dtype="float32")

    index = faiss.read_index(INDEX_PATH)
    with open(FILENAMES_PATH, "rb") as f:
        filenames = pickle.load(f)

    scores, ids = index.search(query_emb, top_k)
    results = [(filenames[i], float(scores[0][n])) for n, i in enumerate(ids[0])]
    return results
