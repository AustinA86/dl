# PROGRAM 5
## Text Classification using LSTM and Transformer Models

# 1. AIM

To design and implement deep learning networks for classification of textual documents using LSTM and Transformer-based models.

# 2. OBJECTIVE

- Understand text classification
- Learn sequence modeling using LSTM
- Learn Transformer architecture
- Train models on IMDB dataset
- Evaluate classification accuracy

# 3. REQUIREMENTS

## Software Required

- Python 3.10+
- Jupyter Notebook / VS Code / Google Colab

## Python Libraries

- tensorflow
- keras
- numpy

# 4. INSTALLATION STEPS

## STEP 1 — Create Project Folder

Create folder:

DLRL_LAB_PROGRAM_5

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_5

### Linux/Mac

cd DLRL_LAB_PROGRAM_5

## STEP 3 — Create Virtual Environment

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Install Required Libraries

pip install tensorflow numpy

## STEP 5 — Verify Installation

pip list

# 5. CREATE PROGRAM FILES

Create files:

1. program5_lstm_text_classification.py
2. program5_transformer_text_classification.py

# =========================================================
# PART A — LSTM MODEL
# =========================================================

# 6. COMPLETE LSTM CODE

```python
# =========================================================
# PROGRAM 5A
# Text Classification using LSTM
# =========================================================

# Import Libraries
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence

# =========================================================
# Step 1: Parameters
# =========================================================

max_features = 10000
maxlen = 500
embedding_dim = 64

# =========================================================
# Step 2: Load IMDB Dataset
# =========================================================

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=max_features
)

# =========================================================
# Step 3: Pad Sequences
# =========================================================

x_train = sequence.pad_sequences(
    x_train,
    maxlen=maxlen
)

x_test = sequence.pad_sequences(
    x_test,
    maxlen=maxlen
)

print("Training Shape:", x_train.shape)
print("Testing Shape:", x_test.shape)

# =========================================================
# Step 4: Build LSTM Model
# =========================================================

model = Sequential([

    Embedding(
        max_features,
        embedding_dim,
        input_length=maxlen
    ),

    LSTM(64),

    Dropout(0.5),

    Dense(
        1,
        activation='sigmoid'
    )
])

# =========================================================
# Step 5: Compile Model
# =========================================================

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================================================
# Step 6: Display Model Summary
# =========================================================

model.summary()

# =========================================================
# Step 7: Train Model
# =========================================================

history = model.fit(
    x_train,
    y_train,
    epochs=3,
    batch_size=64,
    validation_split=0.2
)

# =========================================================
# Step 8: Evaluate Model
# =========================================================

loss, acc = model.evaluate(
    x_test,
    y_test
)

print("\n==============================")
print("LSTM Test Accuracy:", acc)
print("==============================")

# =========================================================
# END OF LSTM PROGRAM
# =========================================================
```

# =========================================================
# PART B — TRANSFORMER MODEL
# =========================================================

# 7. COMPLETE TRANSFORMER CODE

```python
# =========================================================
# PROGRAM 5B
# Text Classification using Transformer
# =========================================================

# Import Libraries
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
import numpy as np

# =========================================================
# Step 1: Parameters
# =========================================================

max_features = 10000
maxlen = 500
embed_dim = 64
num_heads = 2
ff_dim = 128

# =========================================================
# Step 2: Load Dataset
# =========================================================

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=max_features
)

# =========================================================
# Step 3: Pad Sequences
# =========================================================

x_train = sequence.pad_sequences(
    x_train,
    maxlen=maxlen
)

x_test = sequence.pad_sequences(
    x_test,
    maxlen=maxlen
)

print("Training Shape:", x_train.shape)
print("Testing Shape:", x_test.shape)

# =========================================================
# Step 4: Positional Embedding Layer
# =========================================================

class PositionalEmbedding(layers.Layer):

    def __init__(self, maxlen, vocab_size, embed_dim):

        super().__init__()

        self.token_emb = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim
        )

        self.pos_emb = layers.Embedding(
            input_dim=maxlen,
            output_dim=embed_dim
        )

    def call(self, x):

        maxlen = tf.shape(x)[-1]

        positions = tf.range(
            start=0,
            limit=maxlen,
            delta=1
        )

        positions = self.pos_emb(positions)

        x = self.token_emb(x)

        return x + positions

# =========================================================
# Step 5: Transformer Block
# =========================================================

class TransformerBlock(layers.Layer):

    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):

        super().__init__()

        self.att = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])

        self.layernorm1 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.layernorm2 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False):

        attn_output = self.att(inputs, inputs)

        attn_output = self.dropout1(
            attn_output,
            training=training
        )

        out1 = self.layernorm1(
            inputs + attn_output
        )

        ffn_output = self.ffn(out1)

        ffn_output = self.dropout2(
            ffn_output,
            training=training
        )

        return self.layernorm2(
            out1 + ffn_output
        )

# =========================================================
# Step 6: Build Transformer Model
# =========================================================

inputs = layers.Input(shape=(maxlen,))

embedding_layer = PositionalEmbedding(
    maxlen,
    max_features,
    embed_dim
)

x = embedding_layer(inputs)

transformer_block = TransformerBlock(
    embed_dim,
    num_heads,
    ff_dim
)

x = transformer_block(x)

x = layers.GlobalAveragePooling1D()(x)

x = layers.Dropout(0.1)(x)

x = layers.Dense(
    20,
    activation="relu"
)(x)

x = layers.Dropout(0.1)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs
)

# =========================================================
# Step 7: Compile Model
# =========================================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =========================================================
# Step 8: Display Model Summary
# =========================================================

model.summary()

# =========================================================
# Step 9: Train Model
# =========================================================

history = model.fit(
    x_train,
    y_train,
    batch_size=64,
    epochs=3,
    validation_split=0.2
)

# =========================================================
# Step 10: Evaluate Model
# =========================================================

loss, acc = model.evaluate(
    x_test,
    y_test
)

print("\n==============================")
print("Transformer Test Accuracy:", acc)
print("==============================")

# =========================================================
# END OF TRANSFORMER PROGRAM
# =========================================================
```

# 8. HOW TO RUN THE PROGRAM

## LSTM Program

python program5_lstm_text_classification.py

## Transformer Program

python program5_transformer_text_classification.py

## Jupyter Notebook

Run cells using:

Shift + Enter

# 9. EXPECTED OUTPUT

Training Shape: (25000, 500)

Epoch 1/3
accuracy: 0.82
val_accuracy: 0.86

Epoch 3/3
accuracy: 0.91
val_accuracy: 0.88

LSTM Test Accuracy: 0.87

Transformer Test Accuracy: 0.89

# 10. IMPORTANT CONCEPTS

## What is Text Classification?

Assigning categories to text documents.

Example:
- Positive Review
- Negative Review

## What is LSTM?

LSTM (Long Short-Term Memory) is a type of RNN used for sequential data.

## Why LSTM is used?

To remember long-term dependencies in text.

## What is Transformer?

Transformer is a deep learning architecture using self-attention mechanism.

## What is Attention Mechanism?

It helps the model focus on important words in a sentence.

## What is Embedding Layer?

Converts words into dense vectors.

# 11. COMMON ERRORS + FIXES

## ERROR 1

ModuleNotFoundError: No module named tensorflow

### Fix

pip install tensorflow

## ERROR 2

Out of Memory Error

### Fix

Reduce:
- batch_size
- maxlen

## ERROR 3

Slow Training

### Fix

Use:
- GPU
- Google Colab

# 12. VIVA QUESTIONS WITH ANSWERS

Q1. What is LSTM?

LSTM is a special type of recurrent neural network.

Q2. What is Transformer?

Transformer is a deep learning model based on attention mechanism.

Q3. What dataset is used?

IMDB movie review dataset.

Q4. What is text classification?

Classifying text into categories.

Q5. What is embedding layer?

It converts words into vectors.

Q6. Why are sequences padded?

To make all input sequences equal length.

Q7. What is sigmoid activation used for?

Binary classification.

Q8. Difference between LSTM and Transformer?

LSTM processes sequentially.
Transformer processes all words in parallel.

# 13. CONCLUSION

Thus, the deep learning models using LSTM and Transformer architectures were successfully implemented for textual document classification using the IMDB dataset.
