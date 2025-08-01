import pandas as pd
import numpy as np
import re
import string
'''from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dense, Dropout
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences'''
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os

# --- Optional: Use custom clean_text if utils.py isn't available ---
def clean_text(text):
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
    text = text.lower()
    # -*- coding: utf-8 -*-
    text = re.sub(r"http\\S+|www\\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = ''.join([c for c in text if c not in string.punctuation])
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# --- Load and clean dataset ---
df = pd.read_csv("data/tweets.csv")
df['clean'] = df['text'].apply(clean_text)

# --- Tokenize and pad ---
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(df['clean'])
sequences = tokenizer.texts_to_sequences(df['clean'])
X = pad_sequences(sequences, maxlen=100)

# --- Encode sentiment labels ---
le = LabelEncoder()
y = le.fit_transform(df['sentiment'])

# --- Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Define LSTM Model ---
model = Sequential([
    Embedding(input_dim=5000, output_dim=128, input_length=100),
    LSTM(64),
    Dropout(0.5),
    Dense(3, activation='softmax')  # 3 classes: positive, neutral, negative
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# --- Train Model ---
model.fit(X_train, y_train, batch_size=32, epochs=3, validation_split=0.1)

# --- Evaluate Model ---
loss, acc = model.evaluate(X_test, y_test)
print(f"✅ LSTM Test Accuracy: {acc:.4f}")

# Optional: Save model
os.makedirs("models", exist_ok=True)
model.save("models/lstm_model.h5")
print("📦 LSTM model saved to models/lstm_model.h5")
