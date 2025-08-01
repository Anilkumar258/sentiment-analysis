'''import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense

# Hardcoded stopwords (optional: use nltk.corpus.stopwords if available)
stop_words = set([
    "i", "me", "my", "myself", "we", "our", "you", "your", "yours", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "what", "which", "who", "whom",
    "this", "that", "am", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "can", "will", "just"
])

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = ''.join([c for c in text if c not in string.punctuation])
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# Load and clean dataset
df = pd.read_csv("data/tweets.csv")
df["clean"] = df["text"].apply(clean_text)

# Encode labels
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["sentiment"])

# Tokenize
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(df["clean"])
sequences = tokenizer.texts_to_sequences(df["clean"])

# Pad sequences
max_len = 100
X = pad_sequences(sequences, maxlen=max_len)
y = df["label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build CNN model
model = Sequential([
    Embedding(input_dim=5000, output_dim=128, input_length=max_len),
    Conv1D(128, 5, activation='relu'),
    GlobalMaxPooling1D(),
    Dense(3, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, batch_size=32, epochs=3, validation_split=0.1)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"✅ CNN Test Accuracy: {acc:.4f}")
model.save("models/cnn_model.h5")
print("✅ CNN model saved to models/cnn_model.h5")'''
'''import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.models import Sequential
from keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from utils import clean_text
import os

# Load and clean dataset
df = pd.read_csv("data/tweets.csv")
df['clean'] = df['text'].apply(clean_text)

# Tokenization
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(df['clean'])
sequences = tokenizer.texts_to_sequences(df['clean'])
X = pad_sequences(sequences, maxlen=100)

# Encode labels
le = LabelEncoder()
y = le.fit_transform(df['sentiment'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Build CNN model
model = Sequential([
    Embedding(5000, 128, input_length=100),
    Conv1D(128, 5, activation='relu'),
    GlobalMaxPooling1D(),
    Dense(3, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train model
print("📊 Training CNN Model...")
model.fit(X_train, y_train, batch_size=32, epochs=3, validation_split=0.1)

# Evaluate model
loss, acc = model.evaluate(X_test, y_test)
print(f"✅ CNN Accuracy: {acc:.4f}")

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/cnn_model.h5")
print("💾 CNN model saved to models/cnn_model.h5")'''
'''import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.models import Sequential
from keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from utils import clean_text
import os

# Load and clean dataset
df = pd.read_csv("data/tweets.csv")
df['clean'] = df['text'].apply(clean_text)

# Tokenization
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(df['clean'])
sequences = tokenizer.texts_to_sequences(df['clean'])
X = pad_sequences(sequences, maxlen=100)

# Encode labels
le = LabelEncoder()
y = le.fit_transform(df['sentiment'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Build CNN model
model = Sequential([
    Embedding(5000, 128, input_length=100),
    Conv1D(128, 5, activation='relu'),
    GlobalMaxPooling1D(),
    Dense(3, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# ✅ Print before training
print("📊 Training CNN Model...")

# Train model
model.fit(X_train, y_train, batch_size=32, epochs=3, validation_split=0.1)

# Evaluate model
loss, acc = model.evaluate(X_test, y_test)
print(f"✅ CNN Accuracy: {acc:.4f}")

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/cnn_model.h5")
print("💾 CNN model saved to models/cnn_model.h5")'''
import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dropout, Conv1D, GlobalMaxPooling1D, Dense
import os

# ✅ Hardcoded stopwords
stop_words = set([
    "i", "me", "my", "myself", "we", "our", "you", "your", "yours", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "what", "which", "who", "whom",
    "this", "that", "am", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "can", "will", "just"
])

# ✅ Cleaning function
def clean_text(text):
    text = text.lower()
    # -*- coding: utf-8 -*-
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = ''.join([c for c in text if c not in string.punctuation])
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# ✅ Load and clean dataset
df = pd.read_csv("data/tweets.csv")
df["clean"] = df["text"].apply(clean_text)

# ✅ Label encoding
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["sentiment"])

# ✅ Tokenization
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(df["clean"])
sequences = tokenizer.texts_to_sequences(df["clean"])

# ✅ Padding
max_len = 100
X = pad_sequences(sequences, maxlen=max_len)
y = df["label"]

# ✅ Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ CNN Model
model = Sequential([
    Embedding(input_dim=5000, output_dim=128, input_length=max_len),
    Conv1D(128, 5, activation='relu'),
    GlobalMaxPooling1D(),
    Dense(3, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# ✅ Train
model.fit(X_train, y_train, batch_size=32, epochs=3, validation_split=0.1)

# ✅ Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"✅ CNN Test Accuracy: {acc:.4f}")

# ✅ Save the model
os.makedirs("models", exist_ok=True)
model.save("models/cnn_model.h5")
print("✅ CNN model saved to models/cnn_model.h5")
