# PROGRAM 6
## Pre-trained Model for Image Classification using MobileNetV2

# 1. AIM

To enable pre-trained models for classification of image datasets using MobileNetV2 and transfer learning.

# 2. OBJECTIVE

- Understand transfer learning
- Use pre-trained deep learning models
- Perform image classification
- Train MobileNetV2 on image dataset
- Evaluate classification accuracy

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

DLRL_LAB_PROGRAM_6

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_6

### Linux/Mac

cd DLRL_LAB_PROGRAM_6

## STEP 3 — Create Virtual Environment

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Install Required Libraries

pip install tensorflow matplotlib numpy

## STEP 5 — Verify Installation

pip list

# 5. DATASET FOLDER STRUCTURE

Create dataset folder like this:

flowers_data/
│
└── flowers/
    │
    ├── daisy/
    ├── dandelion/
    ├── roses/
    ├── sunflowers/
    └── tulips/

Each folder should contain flower images.

# 6. CREATE PROGRAM FILE

Create file:

program6_transfer_learning.py

# 7. COMPLETE CODE

```python
# =========================================================
# PROGRAM 6
# Transfer Learning using MobileNetV2
# =========================================================

# Import Libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# Step 1: Dataset Parameters
# =========================================================

img_size = (224, 224)
batch_size = 32

# =========================================================
# Step 2: Load Dataset using ImageDataGenerator
# =========================================================

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    'flowers_data/flowers/',
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    'flowers_data/flowers/',
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# =========================================================
# Step 3: Display Class Names
# =========================================================

print("Classes:")

print(train_generator.class_indices)

# =========================================================
# Step 4: Load Pre-trained MobileNetV2
# =========================================================

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model
base_model.trainable = False

# =========================================================
# Step 5: Add Custom Classification Layers
# =========================================================

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(
    128,
    activation='relu'
)(x)

x = Dropout(0.3)(x)

predictions = Dense(
    train_generator.num_classes,
    activation='softmax'
)(x)

# =========================================================
# Step 6: Create Final Model
# =========================================================

model = Model(
    inputs=base_model.input,
    outputs=predictions
)

# =========================================================
# Step 7: Compile Model
# =========================================================

model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================================
# Step 8: Display Model Summary
# =========================================================

model.summary()

# =========================================================
# Step 9: Train Model
# =========================================================

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=5
)

# =========================================================
# Step 10: Evaluate Model
# =========================================================

loss, acc = model.evaluate(
    val_generator
)

print("\n==============================")
print(f"Validation Accuracy: {acc * 100:.2f}%")
print("==============================")

# =========================================================
# Step 11: Plot Accuracy Graph
# =========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.title('Training and Validation Accuracy')

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# Step 12: Plot Loss Graph
# =========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.title('Training and Validation Loss')

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# Step 13: Predict Single Image (Optional)
# =========================================================

from tensorflow.keras.preprocessing import image

img_path = 'sample.jpg'

try:

    img = image.load_img(
        img_path,
        target_size=img_size
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)

    prediction = model.predict(img_array)

    predicted_class = np.argmax(prediction)

    class_names = list(train_generator.class_indices.keys())

    print("\nPredicted Class:")

    print(class_names[predicted_class])

except:
    print("\nOptional sample image not found.")

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 8. HOW TO RUN THE PROGRAM

## METHOD 1 — Using Terminal

python program6_transfer_learning.py

## METHOD 2 — Using Jupyter Notebook

jupyter notebook

Run cells using:

Shift + Enter

# 9. EXPECTED OUTPUT

Found 2939 images belonging to 5 classes.
Found 734 images belonging to 5 classes.

Classes:
{'daisy': 0, 'dandelion': 1, 'roses': 2, 'sunflowers': 3, 'tulips': 4}

Epoch 1/5
accuracy: 0.82
val_accuracy: 0.89

Epoch 5/5
accuracy: 0.95
val_accuracy: 0.93

Validation Accuracy: 93.21%

Graphs for:
- Accuracy
- Loss

Predicted class output may also appear.

# 10. IMPORTANT CONCEPTS

## What is Transfer Learning?

Using knowledge from a pre-trained model for a new task.

## What is MobileNetV2?

A lightweight deep learning model optimized for image classification.

## What is Pre-trained Model?

A model already trained on a large dataset like ImageNet.

## Why Freeze Layers?

To preserve learned features from the pre-trained model.

## What is ImageNet?

A large image dataset containing millions of labeled images.

# 11. COMMON ERRORS + FIXES

## ERROR 1

Directory not found:
flowers_data/flowers/

### Fix

Check dataset folder structure properly.

## ERROR 2

ModuleNotFoundError: tensorflow

### Fix

pip install tensorflow

## ERROR 3

No images found in directory

### Fix

Place images inside class folders.

## ERROR 4

CUDA/GPU errors

### Fix

Use CPU mode or Google Colab.

# 12. VIVA QUESTIONS WITH ANSWERS

Q1. What is transfer learning?

Using a pre-trained model for solving new tasks.

Q2. What is MobileNetV2?

A lightweight CNN architecture.

Q3. What is ImageNet?

A large image classification dataset.

Q4. Why are layers frozen?

To retain pre-trained features.

Q5. What is softmax activation?

Converts outputs into probabilities.

Q6. What is data augmentation?

Generating modified images to improve training.

Q7. What is feature extraction?

Extracting important image patterns using CNN layers.

# 13. CONCLUSION

Thus, the pre-trained MobileNetV2 model was successfully implemented using transfer learning for image classification on a flower dataset.
