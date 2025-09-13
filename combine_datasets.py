import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder

# === SET PATHS ===
URBAN_PATH = "datasets/UrbanSound8K"
ESC_PATH = "datasets/ESC-50"

# === HELPER FUNCTION TO EXTRACT MEL SPECTROGRAM ===
def extract_mel(file_path, duration=4):
    try:
        y, sr = librosa.load(file_path, duration=duration)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        return mel_db.T  # shape: (time, mel-bands)
    except Exception as e:
        print(f"Error: {file_path}", e)
        return None

# === LOAD UrbanSound8K ===
print("🔊 Loading UrbanSound8K...")
us8k_meta = pd.read_csv(os.path.join(URBAN_PATH, "metadata", "UrbanSound8K.csv"))
us8k_features = []
us8k_labels = []

for _, row in tqdm(us8k_meta.iterrows(), total=len(us8k_meta)):
    file_path = os.path.join(URBAN_PATH, "audio", f"fold{row['fold']}", row['slice_file_name'])
    mel = extract_mel(file_path)
    if mel is not None and mel.shape[0] >= 173:
        mel = mel[:173, :] if mel.shape[0] > 173 else np.pad(mel, ((0, 173 - mel.shape[0]), (0, 0)), mode='constant')
        us8k_features.append(mel)
        us8k_labels.append(f"us8k_{row['class']}")  # prefix to ensure uniqueness

# === LOAD ESC-50 ===
print("🎧 Loading ESC-50...")
esc_meta = pd.read_csv(os.path.join(ESC_PATH, "meta", "esc50.csv"))
esc_features = []
esc_labels = []

for _, row in tqdm(esc_meta.iterrows(), total=len(esc_meta)):
    file_path = os.path.join(ESC_PATH, "audio", row['filename'])
    mel = extract_mel(file_path)
    if mel is not None and mel.shape[0] >= 173:
        mel = mel[:173, :] if mel.shape[0] > 173 else np.pad(mel, ((0, 173 - mel.shape[0]), (0, 0)), mode='constant')
        esc_features.append(mel)
        esc_labels.append(f"esc_{row['category']}")  # prefix ensures uniqueness

# === COMBINE AND ENCODE ===
print("🧩 Combining datasets...")
X = np.array(us8k_features + esc_features)
y = np.array(us8k_labels + esc_labels)

print("✅ Total samples:", len(X))
print("✅ Unique classes:", len(set(y)))

# Debug: Check unique label types
print("🔍 Sample US8K labels:", us8k_labels[:5])
print("🔍 Sample ESC-50 labels:", esc_labels[:5])
print("🔍 All unique label types:", sorted(list(set(y))))

# === LABEL ENCODING ===
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# === SAVE TO DISK ===
np.save("X_mel_cnn.npy", X)
np.save("y_labels_mel_cnn.npy", y_encoded)

print("✅ Saved: X_mel_cnn.npy and y_labels_mel_cnn.npy")
