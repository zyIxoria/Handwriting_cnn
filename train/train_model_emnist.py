import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.utils import to_categorical
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
# Reproducibility 
tf.random.set_seed(42)
np.random.seed(42)

# Load EMNIST dataset from Google Servers
print("📦 Downloading & Loading EMNIST 'ByClass' dataset...")
print("⏳ (Lần đầu tiên sẽ mất khoảng 1-3 phút để tải ~500MB từ server Google)")

dataset, info = tfds.load('emnist/byclass', 
                          split=['train', 'test'], 
                          batch_size=-1, # Tải toàn bộ vào RAM
                          as_supervised=True, 
                          with_info=True)

train_images, train_labels = tfds.as_numpy(dataset[0])
test_images, test_labels   = tfds.as_numpy(dataset[1])

print(f"✅ Đã tải xong! Training: {len(train_images)} ảnh | Testing: {len(test_images)} ảnh")



# Normalize & Fix Rotation 
def fix_emnist(images):
    images = images.reshape(-1, 28, 28)
    images = np.transpose(images, (0, 2, 1)) # Lật dọc và ngang
    return images.reshape(-1, 28, 28, 1).astype("float32") / 255.0

train_images = fix_emnist(train_images)
test_images  = fix_emnist(test_images)

# One-hot encoding cho 62 classes (0-9, A-Z, a-z)
train_labels = to_categorical(train_labels, 62)
test_labels  = to_categorical(test_labels,  62)

# Data Augmentation
augment = keras.Sequential([
    layers.RandomRotation(factor=0.08),
    layers.RandomZoom(height_factor=0.10, width_factor=0.10),
    layers.RandomTranslation(height_factor=0.10, width_factor=0.10),
], name="augmentation")

# CNN Architecture
def build_model():
    inp = layers.Input(shape=(28, 28, 1))
    x = augment(inp)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Classifier head
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    # ĐẦU RA 62 CLASSES
    out = layers.Dense(62, activation="softmax")(x)

    return models.Model(inp, out)

if os.path.exists("../models/emnist_cnn.h5"):
    print("Loading existing model...")
    model = tf.keras.models.load_model("../models/emnist_cnn.h5")
else:
    print("Creating new model...")
model = build_model()
model.summary()

# Compile 
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

#  Callbacks 
os.makedirs("../models", exist_ok=True)
MODEL_SAVE_PATH = "../models/emnist.h5"

cb_list = [
    callbacks.ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True, verbose=1),
]

# Train
print("\n🚀 Training started (This will take a bit of time)...")
history = model.fit(
    train_images, train_labels,
    batch_size=128, epochs=4,
    validation_data=(test_images, test_labels),
    callbacks=cb_list,
)

# Evaluate 
loss, accuracy = model.evaluate(test_images, test_labels, verbose=0)
print(f"\n✅ Test Accuracy : {accuracy*100:.2f}%")
print(f"💾 Best model saved → {MODEL_SAVE_PATH}")


# =========================
# Accuracy Graph
# =========================

plt.figure(figsize=(10,5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title('EMNIST CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend()

plt.savefig("../models/emnist_accuracy.png")

plt.show()


# =========================
# Loss Graph
# =========================

plt.figure(figsize=(10,5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title('EMNIST CNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend()

plt.savefig("../models/emnist_loss.png")

plt.show()