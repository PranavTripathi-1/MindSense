import torch
from transformers import AutoTokenizer
from .models import TextModel, AudioModel, FusionModel
from .utils import load_audio_mfcc


class MindSensePredictor:
    def __init__(self, model_dir="./backend/models"):
        self.text_model = TextModel()
        self.audio_model = AudioModel()
        self.fusion_model = FusionModel()
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

        # Load saved weights if available
        try:
            self.text_model.load_state_dict(torch.load(f"{model_dir}/text_model.pt", map_location="cpu"))
        except:
            print("Warning: text_model.pt not found.")
        try:
            self.audio_model.load_state_dict(torch.load(f"{model_dir}/audio_model.pt", map_location="cpu"))
        except:
            print("Warning: audio_model.pt not found.")
        try:
            self.fusion_model.load_state_dict(torch.load(f"{model_dir}/fusion_model.pt", map_location="cpu"))
        except:
            print("Warning: fusion_model.pt not found.")

        self.text_model.eval()
        self.audio_model.eval()
        self.fusion_model.eval()

    def predict(self, text=None, audio_path=None):
        text_emb, audio_emb = None, None

        if text:
            inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
            with torch.no_grad():
                text_emb = self.text_model(**inputs)

        if audio_path:
            audio_tensor = load_audio_mfcc(audio_path)
            with torch.no_grad():
                audio_emb = self.audio_model(audio_tensor)

        if text_emb is None and audio_emb is None:
            return {"error": "No valid input provided."}

        with torch.no_grad():
            preds = self.fusion_model(text_emb, audio_emb)

        classes = ["Stress", "Anxiety", "Depression"]
        result = {cls: float(preds[0][i]) for i, cls in enumerate(classes)}
        return result
