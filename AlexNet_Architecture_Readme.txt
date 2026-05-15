# BONUS PROGRAM
## Implementation of AlexNet Architecture

# 1. AIM

To implement the AlexNet Convolutional Neural Network architecture for image classification using the CIFAR-10 dataset.

# 2. OBJECTIVE

- Understand AlexNet architecture
- Learn deep CNN concepts
- Perform image classification
- Train AlexNet using CIFAR-10 dataset
- Evaluate model performance

# 3. REQUIREMENTS

## Software Required

- Python 3.10+
- Jupyter Notebook / VS Code / Google Colab

## Python Libraries

- tensorflow
- keras
- matplotlib
- numpy

# 4. INSTALLATION STEPS

## STEP 1 — Create Project Folder

Create folder:

DLRL_BONUS_ALEXNET

## STEP 2 — Open Terminal Inside Folder

cd DLRL_BONUS_ALEXNET

## STEP 3 — Create Virtual Environment

python -m venv venv

Activate environment.

## STEP 4 — Install Required Libraries

pip install tensorflow matplotlib numpy

# 5. CREATE PROGRAM FILE

Create file:

alexnet_architecture.py

# 6. COMPLETE CODE

```python
# =========================================================
# AlexNet Architecture Implementation
# =========================================================

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt

# =========================================================
# Step 1: Build AlexNet Model
# =========================================================

def build_alexnet():

    model = models.Sequential()

    # Input Layer
    model.add(
        layers.Input(shape=(64, 64, 3))
    )

    # Conv Layer 1
    model.add(
        layers.Conv2D(
            96,
            (11,11),
            strides=2,
            activation='relu'
        )
    )

    model.add(
        layers.MaxPooling2D(
            pool_size=(3,3),
            strides=2
        )
    )

    # Conv Layer 2
    model.add(
        layers.Conv2D(
            256,
            (5,5),
            padding='same',
            activation='relu'
        )
    )

    model.add(
        layers.MaxPooling2D(
            pool_size=(3,3),
            strides=2
        )
    )

    # Conv Layer 3
    model.add(
        layers.Conv2D(
            384,
            (3,3),
            padding='same',
            activation='relu'
        )
    )

    # Conv Layer 4
    model.add(
        layers.Conv2D(
            384,
            (3,3),
            padding='same',
            activation='relu'
        )
    )

    # Conv Layer 5
    model.add(
        layers.Conv2D(
            256,
            (3,3),
            padding='same',
            activation='relu'
        )
    )

    model.add(
        layers.MaxPooling2D(
            pool_size=(3,3),
            strides=2
        )
    )

    # Flatten
    model.add(layers.Flatten())

    # Dense Layers
    model.add(
        layers.Dense(
            1024,
            activation='relu'
        )
    )

    model.add(layers.Dropout(0.5))

    model.add(
        layers.Dense(
            512,
            activation='relu'
        )
    )

    model.add(layers.Dropout(0.5))

    # Output Layer
    model.add(
        layers.Dense(
            10,
            activation='softmax'
        )
    )

    return model

# =========================================================
# Step 2: Load CIFAR-10 Dataset
# =========================================================

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# =========================================================
# Step 3: Data Preprocessing
# =========================================================

def preprocess(image, label):

    image = tf.image.resize(
        image,
        (64, 64)
    )

    image = image / 255.0

    return image, label

train_ds = tf.data.Dataset.from_tensor_slices(
    (x_train, y_train)
)

train_ds = train_ds.map(preprocess).shuffle(10000).batch(32)

test_ds = tf.data.Dataset.from_tensor_slices(
    (x_test, y_test)
)

test_ds = test_ds.map(preprocess).batch(32)

# =========================================================
# Step 4: Build and Compile Model
# =========================================================

model = build_alexnet()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================================
# Step 5: Display Model Summary
# =========================================================

model.summary()

# =========================================================
# Step 6: Train Model
# =========================================================

history = model.fit(
    train_ds,
    epochs=5,
    validation_data=test_ds
)

# =========================================================
# Step 7: Evaluate Model
# =========================================================

loss, acc = model.evaluate(test_ds)

print("\n==============================")
print("Test Accuracy:", acc)
print("==============================")

# =========================================================
# Step 8: Plot Accuracy Graph
# =========================================================

plt.figure(figsize=(8,5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title("AlexNet Accuracy")

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. EXPECTED OUTPUT

Epoch 1/5
accuracy: 0.40
val_accuracy: 0.50

Epoch 5/5
accuracy: 0.72
val_accuracy: 0.68

Test Accuracy: 0.68

# 8. IMPORTANT CONCEPTS

## What is AlexNet?

AlexNet is a deep CNN architecture that won ImageNet 2012 competition.

## What dataset is used?

CIFAR-10 image dataset.

## What is Dropout?

A regularization technique used to reduce overfitting.

# 9. VIVA QUESTIONS

Q1. What is AlexNet?
A deep CNN architecture.

Q2. Why is dropout used?
To reduce overfitting.

Q3. What dataset is used?
CIFAR-10.

# 10. CONCLUSION

Thus, the AlexNet architecture was successfully implemented for image classification using CIFAR-10 dataset.
