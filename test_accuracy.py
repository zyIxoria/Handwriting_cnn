import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("../models/emnist_cnn.h5")

# Test thử với class "3" (index 3 trong CLASSES)
# In ra top-5 prediction của model với 1 ảnh test bất kỳ
import tensorflow_datasets as tfds
dataset = tfds.load('emnist/byclass', split='test', batch_size=-1, as_supervised=True)
images, labels = tfds.as_numpy(dataset)

# Lọc ra các ảnh có label = 3
idx_3 = np.where(labels == 3)[0][:5]
imgs = images[idx_3].reshape(-1, 28, 28)
imgs = np.transpose(imgs, (0, 2, 1)).reshape(-1, 28, 28, 1).astype("float32") / 255.0

preds = model.predict(imgs)
print("Predictions cho số 3:")
for i, p in enumerate(preds):
    top3 = np.argsort(p)[::-1][:3]
    CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    print(f"  Ảnh {i}: {[CLASSES[t] for t in top3]} | conf: {[f'{p[t]*100:.1f}%' for t in top3]}")