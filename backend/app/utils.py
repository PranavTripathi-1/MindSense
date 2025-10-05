import librosa
import numpy as np
import torch

def load_audio_mfcc(path, sr=16000, n_mfcc=13):
    y, sr = librosa.load(path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return torch.tensor(mfcc.T).unsqueeze(0).float()
