import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


# ---------- TEXT MODEL ----------
class TextModel(nn.Module):
    def __init__(self, base_model="bert-base-uncased"):
        super(TextModel, self).__init__()
        self.encoder = AutoModel.from_pretrained(base_model)
        self.fc = nn.Linear(self.encoder.config.hidden_size, 128)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return self.fc(cls_embedding)


# ---------- AUDIO MODEL ----------
class AudioModel(nn.Module):
    def __init__(self, input_dim=40, hidden_dim=128):
        super(AudioModel, self).__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, hidden_dim)

    def forward(self, x):
        # x shape: (batch, features, time)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


# ---------- FUSION CLASSIFIER ----------
class FusionClassifier(nn.Module):
    def __init__(self, input_dim=128, num_classes=3):
        super(FusionClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ---------- COMPLETE MODEL WRAPPER ----------
class MindSenseModel(nn.Module):
    """
    Handles both text and audio inputs.
    If one modality is missing, it uses only the available one.
    """
    def __init__(self, num_classes=3):
        super(MindSenseModel, self).__init__()
        self.text_model = TextModel()
        self.audio_model = AudioModel()
        self.fusion = FusionClassifier(input_dim=128, num_classes=num_classes)

    def forward(self, text_inputs=None, audio_inputs=None):
        embeddings = []

        if text_inputs is not None:
            text_emb = self.text_model(**text_inputs)
            embeddings.append(text_emb)

        if audio_inputs is not None:
            audio_emb = self.audio_model(audio_inputs)
            embeddings.append(audio_emb)

        if len(embeddings) == 0:
            raise ValueError("No input provided! Either text or audio is required.")

        # If only one modality is available
        fused = torch.mean(torch.stack(embeddings), dim=0) if len(embeddings) > 1 else embeddings[0]
        return self.fusion(fused)


# ---------- FALLBACK LOADER ----------
def load_mindsense_model(model_path=None, device="cpu"):
    """
    Loads the model if available; otherwise returns a random predictor (for demo use).
    """
    model = MindSenseModel(num_classes=3)

    if model_path:
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"✅ Model loaded from {model_path}")
        except Exception as e:
            print(f"⚠️ Could not load model from {model_path}: {e}")
            print("Using untrained model for demo/testing.")
