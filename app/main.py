from fastapi import FastAPI
from app.routes import search

app = FastAPI(title="Local Image Search API")

app.include_router(search.router, prefix="/api", tags=["search"])

@app.get("/")
def root():
    return {"message": "Image search server is running 🚀"}
