# predict_audio.py
import os
import sys
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

# ----- CONFIG -----
MODEL_PATH = "best_resnet_audio.keras"   # or "final_resnet_audio.keras" (your saved model)
INPUT_H, INPUT_W = 224, 224
CLASS_LABELS = [
    # Must match your training labels order (60 total)
    "esc_airplane", "esc_breathing", "esc_brushing_teeth", "esc_can_opening",
    "esc_car_horn", "esc_cat", "esc_chainsaw", "esc_chirping_birds", "esc_church_bells",
    "esc_clapping", "esc_clock_alarm", "esc_clock_tick", "esc_coughing", "esc_cow",
    "esc_crackling_fire", "esc_crickets", "esc_crow", "esc_crying_baby", "esc_dog",
    "esc_door_wood_creaks", "esc_door_wood_knock", "esc_drinking_sipping", "esc_engine",
    "esc_fireworks", "esc_footsteps", "esc_frog", "esc_glass_breaking", "esc_hand_saw",
    "esc_helicopter", "esc_hen", "esc_insects", "esc_keyboard_typing", "esc_laughing",
    "esc_mouse_click", "esc_pig", "esc_pouring_water", "esc_rain", "esc_rooster",
    "esc_sea_waves", "esc_sheep", "esc_siren", "esc_sneezing", "esc_snoring",
    "esc_thunderstorm", "esc_toilet_flush", "esc_train", "esc_vacuum_cleaner",
    "esc_washing_machine", "esc_water_drops", "esc_wind",
    "us8k_air_conditioner", "us8k_car_horn", "us8k_children_playing", "us8k_dog_bark",
    "us8k_drilling", "us8k_engine_idling", "us8k_gun_shot", "us8k_jackhammer",
    "us8k_siren", "us8k_street_music"
]
# ------------------

def extract_mel(file_path, duration=4):
    """Extract mel spectrogram and prepare for ResNet model."""
    y, sr = librosa.load(file_path, duration=duration)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # pad/truncate to 173 frames
    if mel_db.shape[1] < 173:
        mel_db = np.pad(mel_db, ((0, 0), (0, 173 - mel_db.shape[1])), mode="constant")
    else:
        mel_db = mel_db[:, :173]
    mel_db = mel_db.T[..., np.newaxis]  # (173, 128, 1)
    # resize & preprocess
    mel_db = tf.image.resize(mel_db, (INPUT_H, INPUT_W))
    mel_db = tf.repeat(mel_db, 3, axis=-1)
    mel_db = preprocess_input(mel_db)
    return np.expand_dims(mel_db, axis=0)  # add batch dim

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_audio.py path_to_file.wav")
        sys.exit(1)

    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        sys.exit(1)

    print(f"🎵 Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print(f"🔍 Extracting features from {file_path}...")
    X = extract_mel(file_path)

    preds = model.predict(X, verbose=0)[0]
    class_idx = np.argmax(preds)
    confidence = preds[class_idx]

    print(f"\n✅ Predicted class: {CLASS_LABELS[class_idx]} (confidence: {confidence:.2f})")
