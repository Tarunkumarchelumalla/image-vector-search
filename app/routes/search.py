from fastapi import APIRouter, Form
from app.services.search_engine import search_image

router = APIRouter()

@router.post("/search")
def search_endpoint(image_base64: str = Form(...)):
    results = search_image(image_base64)
    return {"results": results}
