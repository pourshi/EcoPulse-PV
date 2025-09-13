import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ------------- CONFIG -------------
INPUT_H, INPUT_W = 224, 224       # resize target for ResNet
BATCH_SIZE = 16                   # tweak based on your RAM/CPU
EPOCHS = 50
VAL_SPLIT = 0.2
RANDOM_STATE = 42
AUGMENT_PROB = 0.8                # probability to apply SpecAugment on a batch
# ----------------------------------

print("📥 Loading mel-spectrogram dataset...")
X = np.load("X_mel_cnn.npy")      # shape: (N, T, Mels) e.g., (9334, 173, 128)
y = np.load("y_labels_mel_cnn.npy")  # integer labels

num_classes = int(np.max(y)) + 1
print(f"X shape: {X.shape}, y shape: {y.shape}, classes: {num_classes}")

# Expand channel dimension: (H, W, 1)
# NOTE: Our spectrograms are (Time, Mel). We'll treat Time as H, Mel as W.
X = X[..., np.newaxis]            # (N, T, M, 1)

# Train/Val split (stratified)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=VAL_SPLIT, random_state=RANDOM_STATE, stratify=y
)

# Compute class weights to help rare classes
classes_array = np.arange(num_classes)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=classes_array,
    y=y_train
)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}
print("Class weights computed.")

# ---------- TF DATA PIPELINE HELPERS ----------

def to_rgb_and_resize(spec):
    """Convert (T, M, 1) -> (224, 224, 3) and apply ResNet preprocessing."""
    # Resize to (224, 224)
    spec = tf.image.resize(spec, (INPUT_H, INPUT_W), method='bilinear')
    # Repeat channel to 3
    spec = tf.repeat(spec, repeats=3, axis=-1)
    # ResNet preprocess (expects pixel-like input; safe for spectrograms)
    spec = preprocess_input(spec)
    return spec

def random_time_shift(spec, max_shift=10):
    """Randomly roll along time axis (axis=0)."""
    shift = tf.random.uniform((), minval=-max_shift, maxval=max_shift, dtype=tf.int32)
    return tf.roll(spec, shift=shift, axis=0)

def add_gaussian_noise(spec, std=0.02):
    noise = tf.random.normal(tf.shape(spec), mean=0.0, stddev=std, dtype=spec.dtype)
    return spec + noise

def spec_augment(spec, num_time_masks=2, time_mask_size=16,
                 num_freq_masks=2, freq_mask_size=16):
    """
    Apply SpecAugment: time & freq masking on (T, M, C).
    We operate on the (T, M) plane; C should be 1 at this stage.
    """
    T = tf.shape(spec)[0]
    F = tf.shape(spec)[1]

    def mask_time(s):
        t = tf.random.uniform((), 0, tf.maximum(1, T - time_mask_size), dtype=tf.int32)
        s = tf.tensor_scatter_nd_update(
            s,
            indices=tf.reshape(tf.range(t, t + time_mask_size), (-1, 1)),
            updates=tf.zeros((time_mask_size, F, tf.shape(s)[-1]), dtype=s.dtype)
        )
        return s

    def mask_freq(s):
        f = tf.random.uniform((), 0, tf.maximum(1, F - freq_mask_size), dtype=tf.int32)
        zero_patch = tf.zeros((T, freq_mask_size, tf.shape(s)[-1]), dtype=s.dtype)
        left = s[:, :f, :]
        right = s[:, f + freq_mask_size:, :]
        return tf.concat([left, zero_patch, right], axis=1)

    for _ in range(num_time_masks):
        spec = mask_time(spec)
    for _ in range(num_freq_masks):
        spec = mask_freq(spec)
    return spec

@tf.function
def augment_pipeline(spec, label):
    # spec: (T, M, 1) float32
    # Randomly apply augmentations
    if tf.random.uniform(()) < 0.5:
        spec = random_time_shift(spec, max_shift=12)
    if tf.random.uniform(()) < 0.5:
        spec = add_gaussian_noise(spec, std=0.02)
    if tf.random.uniform(()) < AUGMENT_PROB:
        spec = spec_augment(spec, num_time_masks=1, time_mask_size=18,
                            num_freq_masks=1, freq_mask_size=16)
    spec = to_rgb_and_resize(spec)
    return spec, label

@tf.function
def val_pipeline(spec, label):
    spec = to_rgb_and_resize(spec)
    return spec, label

def make_dataset(X, y, train=True, batch_size=32, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.int32)))
    if train and shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 2000), seed=RANDOM_STATE, reshuffle_each_iteration=True)
    ds = ds.map(augment_pipeline if train else val_pipeline, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(X_train, y_train, train=True, batch_size=BATCH_SIZE, shuffle=True)
val_ds   = make_dataset(X_val,   y_val,   train=False, batch_size=BATCH_SIZE, shuffle=False)

# ---------- MODEL: ResNet50 BACKBONE + HEAD ----------
print("🧠 Building ResNet50-based model...")

# Use ImageNet-pretrained backbone
base = ResNet50(
    include_top=False,
    weights='imagenet',           # transfer learning helps a lot
    input_shape=(INPUT_H, INPUT_W, 3)
)

# Freeze most layers first (fine-tune later)
for layer in base.layers[:140]:
    layer.trainable = False
for layer in base.layers[140:]:
    layer.trainable = True

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dense(512, activation='relu')(x)
x = layers.Dropout(0.5)(x)
out = layers.Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base.input, outputs=out)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ---------- TRAIN ----------
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    ModelCheckpoint("best_resnet_audio.keras", monitor='val_accuracy', save_best_only=True)
]

print("🚀 Training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# ---------- EVALUATE ----------
print("🔎 Evaluating on validation set...")
val_preds = model.predict(val_ds, verbose=0)
val_pred_labels = np.argmax(val_preds, axis=1)

print("\n✅ Final Validation Accuracy:",
      (val_pred_labels == y_val).mean() * 100, "%")

print("\n📋 Classification Report:")
print(classification_report(y_val, val_pred_labels, digits=3))

# ---------- SAVE FINAL ----------
model.save("final_resnet_audio.keras")
print("💾 Saved: final_resnet_audio.keras (and best checkpoint as best_resnet_audio.keras)")
