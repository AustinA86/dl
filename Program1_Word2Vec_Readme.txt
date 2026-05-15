# PROGRAM 1
## Neural Network-Based Word Embedding using Word2Vec

# 1. AIM

To design and implement a neural network-based Word2Vec model for generating word embeddings from a document corpus using the Skip-gram architecture.

# 2. OBJECTIVE

- Learn vector representation of words
- Understand Word2Vec Skip-gram model
- Find semantic similarity between words
- Generate embeddings using neural networks

# 3. REQUIREMENTS

## Software Required

- Python 3.10+
- Jupyter Notebook / VS Code / Google Colab

## Python Libraries

- gensim
- nltk
- numpy
- scikit-learn

# 4. INSTALLATION STEPS

## STEP 1 — Create Project Folder

Create a folder:

DLRL_LAB_PROGRAM_1

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_1

### Linux/Mac

cd DLRL_LAB_PROGRAM_1

## STEP 3 — Create Virtual Environment (Recommended)

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Install Required Libraries

pip install gensim nltk numpy scikit-learn

## STEP 5 — Verify Installation

pip list

# 5. CREATE PROGRAM FILE

Create file:

program1_word2vec.py

# 6. COMPLETE CODE

```python
# =========================================================
# PROGRAM 1
# Word Embedding using Word2Vec (Skip-Gram Model)
# =========================================================

# Import Libraries
import nltk
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# =========================================================
# Step 1: Sample Document Corpus
# =========================================================

documents = [
    "Natural Language Processing is a subfield of Artificial Intelligence.",
    "Word embeddings capture semantic meaning of words.",
    "Neural networks are used to learn these embeddings.",
    "Python and Gensim make building Word2Vec easy.",
    "Deep learning improves natural language understanding.",
    "Machine learning models can process text efficiently."
]

# =========================================================
# Step 2: Preprocessing
# =========================================================

stop_words = set(stopwords.words('english'))

tokenized_corpus = []

for doc in documents:

    # Convert to lowercase
    doc = doc.lower()

    # Tokenize sentence into words
    tokens = word_tokenize(doc)

    # Remove stopwords and punctuation
    filtered_tokens = [
        word for word in tokens
        if word.isalpha() and word not in stop_words
    ]

    tokenized_corpus.append(filtered_tokens)

print("\n==============================")
print("TOKENIZED CORPUS")
print("==============================")

for sentence in tokenized_corpus:
    print(sentence)

# =========================================================
# Step 3: Train Word2Vec Model
# =========================================================

model = Word2Vec(
    sentences=tokenized_corpus,
    vector_size=50,
    window=3,
    min_count=1,
    workers=4,
    sg=1
)

# Save model
model.save("word2vec_model.model")

print("\n==============================")
print("MODEL TRAINED SUCCESSFULLY")
print("==============================")

# =========================================================
# Step 4: Word Embedding Vector
# =========================================================

word = "neural"

print(f"\nWord Vector for '{word}':\n")

print(model.wv[word])

# =========================================================
# Step 5: Most Similar Words
# =========================================================

target_word = "language"

print(f"\nMost Similar Words to '{target_word}':\n")

similar_words = model.wv.most_similar(target_word)

for word, score in similar_words:
    print(f"{word} --> Similarity Score = {score:.4f}")

# =========================================================
# Step 6: Vocabulary
# =========================================================

print("\n==============================")
print("VOCABULARY")
print("==============================")

print(list(model.wv.index_to_key))

# =========================================================
# Step 7: Cosine Similarity Between Words
# =========================================================

word1 = "learning"
word2 = "language"

vector1 = model.wv[word1].reshape(1, -1)
vector2 = model.wv[word2].reshape(1, -1)

similarity = cosine_similarity(vector1, vector2)

print(f"\nCosine Similarity between '{word1}' and '{word2}':")

print(similarity[0][0])

# =========================================================
# Step 8: Display Vector Shape
# =========================================================

print("\nEmbedding Dimension:")

print(model.wv['learning'].shape)

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. HOW TO RUN THE PROGRAM

## METHOD 1 — Using Terminal

python program1_word2vec.py

## METHOD 2 — Using Jupyter Notebook

jupyter notebook

Run using:

Shift + Enter

# 8. EXPECTED OUTPUT

TOKENIZED CORPUS
['natural', 'language', 'processing', 'subfield', 'artificial', 'intelligence']

MODEL TRAINED SUCCESSFULLY

Word Vector for 'neural':
[ 0.0012  -0.0034  0.0281 ...]

# 9. COMMON ERRORS + FIXES

## ERROR 1

ModuleNotFoundError: No module named gensim

### Fix

pip install gensim

## ERROR 2

LookupError: punkt not found

### Fix

import nltk
nltk.download('punkt')

# 10. VIVA QUESTIONS WITH ANSWERS

Q1. What is Word2Vec?
Word2Vec is a neural-network-based technique used to generate word embeddings.

Q2. What is word embedding?
Word embedding is a dense vector representation of words.

Q3. What are the two Word2Vec architectures?
1. CBOW
2. Skip-Gram

# 11. CONCLUSION

Thus, the neural network-based Word2Vec model was successfully implemented to generate word embeddings and compute semantic similarity between words.
