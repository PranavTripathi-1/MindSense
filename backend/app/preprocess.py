import os, re, numpy as np, pandas as pd
import librosa
from sklearn.model_selection import train_test_split

RAW_TEXT_DIR = "dataset_raw/text"
RAW_AUDIO_DIR = "dataset_raw/audio"
PROCESSED_DIR = "dataset_processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(os.path.join(PROCESSED_DIR, "audio_features"), exist_ok=True)

LABELS = ["stress", "anxiety", "depression"]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\\s]", "", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text

texts, labels_list, ids = [], [], []
id_counter = 0
for label in LABELS:
    file_path = os.path.join(RAW_TEXT_DIR, f"{label}.txt")
    if not os.path.exists(file_path):
        continue
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(clean_text(line))
                labels_list.append(label)
                ids.append(id_counter)
                id_counter +=1

text_df = pd.DataFrame({"id": ids, "text": texts, "label": labels_list})
text_df.to_csv(os.path.join(PROCESSED_DIR, "text_cleaned.csv"), index=False)

# Audio processing
audio_records = []
for label in LABELS:
    dir_path = os.path.join(RAW_AUDIO_DIR, label)
    if not os.path.exists(dir_path):
        continue
    for file in os.listdir(dir_path):
        if file.endswith('.wav'):
            file_path = os.path.join(dir_path, file)
            y, sr = librosa.load(file_path, sr=16000)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_path = os.path.join(PROCESSED_DIR, "audio_features", f"{file.replace('.wav','.npy')}")
            np.save(mfcc_path, mfcc.T)
            audio_records.append({"id": id_counter, "audio_path": mfcc_path, "label": label})
            id_counter +=1

audio_df = pd.DataFrame(audio_records)
labels_df = pd.concat([text_df[['id','label']], audio_df[['id','label']]], ignore_index=True)
labels_df.to_csv(os.path.join(PROCESSED_DIR, "labels.csv"), index=False)

train_df, test_df = train_test_split(labels_df, test_size=0.2, random_state=42, stratify=labels_df['label'])
train_df, val_df = train_test_split(train_df, test_size=0.25, random_state=42, stratify=train_df['label'])
train_df.to_csv(os.path.join(PROCESSED_DIR,'train.csv'), index=False)
val_df.to_csv(os.path.join(PROCESSED_DIR,'val.csv'), index=False)
test_df.to_csv(os.path.join(PROCESSED_DIR,'test.csv'), index=False)

print("✅ Preprocessing complete!")
