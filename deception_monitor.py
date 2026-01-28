import time
import pyperclip
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

# --- 1. TRAIN THE MODEL (Happens once when script starts) ---
print("⏳ Training Deception Model... please wait.")

# We use the SMS Spam Collection (Best proxy for "Digital Deception")
url = "https://raw.githubusercontent.com/mohitgupta-1O1/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
df = pd.read_csv(url, encoding='latin-1')
df = df.iloc[:, [0, 1]]
df.columns = ['label', 'message']
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Create the AI Pipeline
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(df['message'], df['label_num'])

print("✅ Model Trained! Waiting for you to copy text...")
print("   (Highlight text on any site and press Ctrl+C)")

# --- 2. THE REAL-TIME CLIPBOARD MONITOR ---
last_text = ""

try:
    while True:
        # Get current clipboard content
        current_text = pyperclip.paste()

        # If text has changed and it's not empty
        if current_text != last_text and len(current_text) > 5:
            last_text = current_text
            
            # Clear screen (optional, for clean terminal)
            print("\n" * 50) 
            print("--- 🔍 NEW MESSAGE DETECTED ---")
            print(f"Analyzing: '{current_text[:50]}...'")
            
            # PREDICT
            prediction = model.predict([current_text])[0]
            probs = model.predict_proba([current_text])[0]
            deception_prob = probs[1] * 100 # Percentage

            # OUTPUT RESULT
            print("-" * 30)
            if prediction == 1:
                print(f"🚨 POTENTIAL DECEPTION DETECTED (Probability: {deception_prob:.1f}%)")
                print("   Warning: This message matches patterns of scams or manipulation.")
            else:
                print(f"✅ LIKELY TRUTHFUL (Safe Probability: {probs[0]*100:.1f}%)")
                print("   Analysis: Text patterns appear normal.")
            print("-" * 30)

        # Sleep to save CPU
        time.sleep(1.0)

except KeyboardInterrupt:
    print("Exiting...")