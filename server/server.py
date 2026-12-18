from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

import utils

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_DATA_CHARS = 28 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    utils.load_saved_artifacts()
    yield


app = FastAPI(title="Image Classifier API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": utils.model_is_loaded()}


@app.post("/classify_image")
async def classify_image(request: Request):
    form = await request.form(max_files=1, max_fields=1, max_part_size=MAX_IMAGE_DATA_CHARS)
    image = form.get("image")
    image_data = form.get("image_data")

    if image is not None:
        if not isinstance(image, UploadFile):
            raise HTTPException(status_code=422, detail="The image field must be an uploaded file.")
        image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The uploaded image is empty.")
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="The uploaded image must be 20 MB or smaller.")
        image_input = image_bytes
    elif image_data:
        if not isinstance(image_data, str):
            raise HTTPException(status_code=422, detail="The image_data field must be text.")
        if len(image_data) > MAX_IMAGE_DATA_CHARS:
            raise HTTPException(status_code=413, detail="The encoded image must be 20 MB or smaller.")
        image_input = image_data
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide an image file or an image_data form field.",
        )

    try:
        results = utils.classify_image(image_input)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not results:
        raise HTTPException(
            status_code=422,
            detail="No face with two visible eyes was detected in the image.",
        )
    return results


UI_DIR = Path(__file__).resolve().parent.parent / "ui" / "web"
app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")


if __name__ == "__main__":
    print("Starting FastAPI image classification server")
    uvicorn.run(app, host="127.0.0.1", port=5000)
