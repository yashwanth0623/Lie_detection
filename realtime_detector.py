import time
import pyperclip
import pickle
import os

# --- 1. LOAD THE TRAINED MODEL ---
if not os.path.exists('best_deception_model.pkl'):
    print("❌ Error: Model file not found!")
    print("   Please run 'model_trainer.py' first to build the model.")
    exit()

print("⏳ Loading your Best AI Model...")
with open('best_deception_model.pkl', 'rb') as f:
    model = pickle.load(f)
    
# Identify which algorithm won (for display purposes)
model_type = type(model.named_steps['clf']).__name__
print(f"✅ Loaded successfully! Using: {model_type}")
print("   (Waiting for clipboard data... Highlight text & Ctrl+C)")

# --- 2. REAL-TIME MONITOR ---
last_text = ""

try:
    while True:
        current_text = pyperclip.paste()

        if current_text != last_text and len(current_text) > 5:
            last_text = current_text
            
            # Clear console
            print("\n" + "-"*50)
            print(f"🔍 ANALYZING: '{current_text[:60]}...'")
            
            # Predict
            prediction = model.predict([current_text])[0]
            probs = model.predict_proba([current_text])[0]
            deception_prob = probs[1]

            # Display Result
            if prediction == 1:
                print(f"\n🚨 DECEPTION / SCAM DETECTED")
                print(f"   Confidence: {deception_prob:.1%}")
                print("   Recommendation: Be cautious. Verify this sender.")
            else:
                print(f"\n✅ LIKELY TRUTHFUL")
                print(f"   Confidence: {probs[0]:.1%}")
                print("   Recommendation: Looks safe.")
            
            print("-"*50)

        time.sleep(1.0)

except KeyboardInterrupt:
    print("\nExiting...")