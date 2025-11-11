import torch
import open_clip
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")

def get_embedding(image: Image.Image):
    image = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        emb = model.encode_image(image)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy().astype("float32")
