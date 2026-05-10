from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import numpy as np
import cv2
import shutil
import os

from backend.detection import detect_plate
from backend.filters import convertRGBToGrayscale, gaussian, median, sobel, histogram


app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Folders
UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "processed"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)


def clear_folders():
    shutil.rmtree(UPLOAD_FOLDER, ignore_errors=True)
    shutil.rmtree(PROCESSED_FOLDER, ignore_errors=True)

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(PROCESSED_FOLDER, exist_ok=True)


# Static files
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/processed", StaticFiles(directory="processed"), name="processed")


# Startup clear
@app.on_event("startup")
def startup_event():
    clear_folders()


# Home
@app.get("/")
def home():
    return {"message": "Welcome"}


# Upload
@app.post("/upload")
async def upload_image(image: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_FOLDER, image.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    return {
        "message": "successful",
        "filename": image.filename
    }


# Models
class ImagePath(BaseModel):
    path: str


class FilterRequest(BaseModel):
    path: str
    filter_type: str


class DetectRequest(BaseModel):
    path: str


# Filters
@app.post("/filter/")
async def applyFilter(data: FilterRequest):

    img = cv2.imread(data.path)

    if img is None:
        return {"message": "error", "detail": "image not found"}

    if data.filter_type == "grayscale":
        image = convertRGBToGrayscale(img)

    elif data.filter_type == "gaussian":
        img = cv2.imread(data.path, cv2.IMREAD_GRAYSCALE)
        image = gaussian(img, 3)

    elif data.filter_type == "median":
        img = cv2.imread(data.path, cv2.IMREAD_GRAYSCALE)
        image = median(img, 3)

    elif data.filter_type == "sobel":
        image = sobel(img)

    else:
        image = img

    filename = os.path.basename(data.path)
    output_path = os.path.join(PROCESSED_FOLDER, f"{data.filter_type}_{filename}")

    cv2.imwrite(output_path, image)

    return {
        "message": "done",
        "path": output_path,
        "filter_type": data.filter_type
    }


# Histogram
@app.post("/histogram")
async def get_histogram(data: ImagePath):

    img = cv2.imread(data.path)

    if img is None:
        return {"message": "error", "detail": "image not found"}

    filename = os.path.basename(data.path)

    path = histogram(img, filename)

    return {
        "message": "done",
        "path": path
    }


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_features = np.load(os.path.join(BASE_DIR, "model", "X_train.npy"))
train_labels = np.load(os.path.join(BASE_DIR, "model", "y_train.npy"))

@app.post("/detect/")
async def detect(data: DetectRequest):

    if not os.path.exists(data.path):
        return {"message": "error", "detail": "file not found"}

    try:
        result = detect_plate(data.path, train_features, train_labels)

        output_path = None
        plate_path = ""

        # ======================
        # Save detected image
        # ======================
        if result.get("image") is not None:
            output_path = os.path.join(
                "processed",
                f"detect_{os.path.basename(data.path)}"
            )

            save_img = cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, save_img)

        # ======================
        # Save plate crop
        # ======================
        if result.get("plate_crop") is not None and result["plate_crop"] is not None:
            plate_path = os.path.join(
                "processed",
                f"plate_{os.path.basename(data.path)}"
            )

            cv2.imwrite(
                plate_path,
                cv2.cvtColor(result["plate_crop"], cv2.COLOR_RGB2BGR)
            )

        return {
            "message": "done",
            "plate_number": result.get("plate_number", ""),
            "path": output_path,
            "plate_path": plate_path
        }

    except Exception as e:
        return {
            "message": "error",
            "detail": str(e)
        }# Clear API
@app.post("/clear")
def clear():
    clear_folders()
    return {"message": "cleared"}