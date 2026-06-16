import os

import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# Load dataset MNIST
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

# Normalize
train_images = train_images / 255.0
test_images = test_images / 255.0

# Reshape
train_images = train_images.reshape((60000, 28, 28, 1))
test_images = test_images.reshape((10000, 28, 28, 1))

# One-hot encoding
train_labels = to_categorical(train_labels)
test_labels = to_categorical(test_labels)

if os.path.exists("../models/mnist_cnn.h5"):
    print("Loading existing model...")
    model = tf.keras.models.load_model("../models/mnist_cnn.h5")
else:
    print("Creating new model...")
    

    model = models.Sequential([

        layers.Conv2D(
            32,
            (3,3),
            activation='relu',
            input_shape=(28,28,1)
        ),

        layers.MaxPooling2D((2,2)),

        layers.Conv2D(
            64,
            (3,3),
            activation='relu'
        ),

        layers.MaxPooling2D((2,2)),

        layers.Flatten(),

        layers.Dense(
            128,
            activation='relu'
        ),

        layers.Dropout(0.3),

        layers.Dense(
            10,
            activation='softmax'
        )
    ])

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
history = model.fit(
    train_images,
    train_labels,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)

# Evaluate
loss, accuracy = model.evaluate(
    test_images,
    test_labels
)

print("Accuracy:", accuracy)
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

plt.title('MNIST CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend()

plt.savefig("../models/mnist_accuracy.png")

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

plt.title('MNIST CNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend()

plt.savefig("../models/mnist_loss.png")

plt.show()

# Save model
model.save("../models/mnist_cnn.h5")