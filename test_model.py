# test_model.py
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# ---------------- CONFIG ----------------
INPUT_H, INPUT_W = 224, 224
MODEL_PATH = "best_resnet_audio.keras"   # or "final_resnet_audio.keras"
TEST_SPLIT = 0.15                        # 15% of data as test
RANDOM_STATE = 42
# ----------------------------------------

print("📥 Loading mel-spectrogram dataset...")
X = np.load("X_mel_cnn.npy")      # shape: (N, T, M)
y = np.load("y_labels_mel_cnn.npy")

num_classes = int(np.max(y)) + 1
print(f"X shape: {X.shape}, y shape: {y.shape}, classes: {num_classes}")

# Expand channel dim: (N, T, M, 1)
X = X[..., np.newaxis]

# ---------------- SPLIT -----------------
# train+val vs test
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=TEST_SPLIT, random_state=RANDOM_STATE, stratify=y
)
print(f"Test set size: {X_test.shape[0]} samples")

# ---------------- PIPELINE ----------------
def to_rgb_and_resize(spec):
    spec = tf.image.resize(spec, (INPUT_H, INPUT_W), method='bilinear')
    spec = tf.repeat(spec, repeats=3, axis=-1)   # (224,224,3)
    return preprocess_input(spec)

def make_dataset(X, y, batch_size=32):
    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.int32)))
    ds = ds.map(lambda spec, label: (to_rgb_and_resize(spec), label),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

test_ds = make_dataset(X_test, y_test, batch_size=16)

# ---------------- LOAD MODEL ----------------
print(f"🧠 Loading model from {MODEL_PATH} ...")
model = load_model(MODEL_PATH)

# ---------------- EVALUATE ----------------
print("🔎 Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"\n✅ Test Accuracy: {test_acc*100:.2f}%")

# Predictions
y_pred_probs = model.predict(test_ds, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)

# ---------------- REPORT ----------------
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, digits=3))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
