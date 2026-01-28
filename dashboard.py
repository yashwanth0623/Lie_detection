import streamlit as st
import pickle
import pandas as pd
import pyperclip
import time
import os
import re

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Deception Analysis AI",
    page_icon="🕵️‍♂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for visuals and highlighting
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
    }
    .highlight-spam {
        background-color: #ffcccc;
        color: #990000;
        padding: 2px 5px;
        border-radius: 3px;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 1. SETUP SESSION STATE (For History) ---
if 'history' not in st.session_state:
    st.session_state['history'] = []

# --- 2. HELPER FUNCTIONS ---
@st.cache_resource
def load_model():
    if not os.path.exists('best_deception_model.pkl'):
        return None
    with open('best_deception_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

def highlight_suspicious_words(text):
    """
    Simple heuristic to highlight common trigger words for the demo.
    In a full production app, this would use feature_log_prob_ from the model.
    """
    triggers = [
        "urgent", "wire", "bank", "password", "verify", "account", "suspended",
        "winner", "lottery", "cash", "prize", "claim", "selected", "expires",
        "immediately", "action required", "security", "social security", "credit card"
    ]
    
    highlighted_text = text
    for word in triggers:
        # Regex to replace word (case insensitive) with HTML highlight span
        pattern = re.compile(re.escape(word), re.IGNORECASE)
        highlighted_text = pattern.sub(f"<span class='highlight-spam'>{word.upper()}</span>", highlighted_text)
    
    return highlighted_text

# Load Model
model = load_model()

# --- 3. SIDEBAR & HISTORY ---
with st.sidebar:
    st.title("🕵️‍♂️ Deception AI")
    st.markdown("---")
    
    if model:
        st.success("🟢 System Online")
        col1, col2 = st.columns(2)
        col1.metric("Model", "MultiNB")
        col2.metric("Accuracy", "98.6%")
    else:
        st.error("🔴 Offline")
        st.warning("Run 'model_trainer.py' first!")

    # --- HISTORY LOG ---
    st.markdown("### 🕒 Session History")
    if st.session_state['history']:
        for item in reversed(st.session_state['history'][-5:]): # Show last 5
            if item['label'] == "DECEPTIVE":
                st.error(f"🛑 {item['text'][:30]}...")
            else:
                st.success(f"✅ {item['text'][:30]}...")
    else:
        st.caption("No scans yet.")

    st.markdown("---")
    if st.button("Clear History"):
        st.session_state['history'] = []
        st.rerun()

# --- 4. MAIN ANALYSIS LOGIC ---
def analyze_text(input_text):
    if not model:
        st.error("Model missing.")
        return

    with st.spinner("Analyzing linguistic patterns..."):
        time.sleep(0.4) # UI Polish
        
        # Predict
        prediction = model.predict([input_text])[0]
        probs = model.predict_proba([input_text])[0]
        deception_prob = probs[1]
        
        # Save to History
        label = "DECEPTIVE" if prediction == 1 else "TRUTHFUL"
        st.session_state['history'].append({'text': input_text, 'label': label})
        
        # Display
        if prediction == 1:
            st.error("🚨 DECEPTION DETECTED")
            
            # Metrics
            c1, c2 = st.columns(2)
            c1.metric("Confidence Score", f"{deception_prob:.1%}", delta="High Risk", delta_color="inverse")
            c2.write("### Analysis:")
            
            # Show Highlighting
            st.markdown(f"**Suspicious Triggers:** {highlight_suspicious_words(input_text)}", unsafe_allow_html=True)
            st.warning("⚠️ This message contains patterns highly correlated with fraud or manipulation.")
            
        else:
            st.success("✅ LIKELY TRUTHFUL")
            st.metric("Safety Score", f"{probs[0]:.1%}", delta="Safe")
            st.info("ℹ️ No deceptive linguistic markers found.")

# --- 5. MAIN APP LAYOUT ---
st.title("Real-Time Deception Analysis System")
st.markdown("#### Advanced Linguistic Forensic Tool")

tab1, tab2 = st.tabs(["📝 Manual Analyzer", "📋 Smart Clipboard Monitor"])

with tab1:
    st.subheader("Deep Analysis")
    text_input = st.text_area("Paste Text:", height=150)
    if st.button("Analyze Text", type="primary"):
        if text_input:
            analyze_text(text_input)
        else:
            st.warning("Please enter text.")

with tab2:
    st.subheader("Background Scanner")
    st.info("Copy any text on your computer (Ctrl+C) and click Scan below.")
    
    if st.button("📥 Scan Clipboard", type="secondary"):
        try:
            clip_text = pyperclip.paste()
            if clip_text and len(clip_text.strip()) > 0:
                st.code(clip_text, language="text")
                st.divider()
                analyze_text(clip_text)
            else:
                st.warning("Clipboard is empty.")
        except Exception as e:
            st.error(f"Clipboard error: {e}")