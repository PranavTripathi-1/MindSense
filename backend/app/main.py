from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil, os
from .inference import MindSensePredictor

app = FastAPI(title="MindSense API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = MindSensePredictor()

@app.post("/predict")
async def predict(
    text: str = Form(None),
    audio: UploadFile = None,
):
    audio_path = None
    if audio:
        audio_path = f"temp_{audio.filename}"
        with open(audio_path, "wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)

    result = predictor.predict(text=text, audio_path=audio_path)

    if audio_path and os.path.exists(audio_path):
        os.remove(audio_path)

    return {"prediction": result}
