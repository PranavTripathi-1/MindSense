import requests

API_URL = "http://localhost:8000/predict"

def predict_mindsense(text=None, audio_path=None):
    files = {}
    data = {}
    if text:
        data["text"] = text
    if audio_path:
        files["audio"] = open(audio_path, "rb")

    res = requests.post(API_URL, data=data, files=files)
    return res.json()
