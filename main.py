from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import io

from model import ECGModel, LABELS
from utils import preprocess_image

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = ECGModel()

@app.get("/")
def home():
    return {"message": "ECG Analyzer API Running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image_tensor = preprocess_image(io.BytesIO(image_bytes))

    pred, conf = model.predict(image_tensor)

    return {
        "prediction": LABELS[pred],
        "confidence": round(conf * 100, 2)
    }