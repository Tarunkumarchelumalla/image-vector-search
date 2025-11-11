import os, pickle, numpy as np, faiss
from PIL import Image
from app.models.clip_model import get_embedding
from app.config import IMAGE_DIR, INDEX_PATH, FILENAMES_PATH

def build_index():
    embeddings, filenames = [], []

    for fname in os.listdir(IMAGE_DIR):
        path = os.path.join(IMAGE_DIR, fname)
        try:
            emb = get_embedding(Image.open(path))
            embeddings.append(emb[0])
            filenames.append(path)
        except Exception as e:
            print("❌ Error:", fname, e)

    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(FILENAMES_PATH, "wb") as f:
        pickle.dump(filenames, f)

    print(f"✅ Indexed {len(filenames)} images")
