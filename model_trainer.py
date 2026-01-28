import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# --- 1. LOAD & CLEAN DATA ---
print("⏳ Loading Dataset...")
url = "https://raw.githubusercontent.com/mohitgupta-1O1/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
df = pd.read_csv(url, encoding='latin-1')
df = df.iloc[:, [0, 1]]
df.columns = ['label', 'message']
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label_num'], test_size=0.2, random_state=42)

# --- 2. DEFINE THE CANDIDATE MODELS ---
# We create a Pipeline that does: Text -> Numbers (TF-IDF) -> Classifier
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('clf', MultinomialNB()) # Placeholder classifier
])

# Define the "Grid" of options to test
# We test 3 Classifiers + different N-Gram ranges (looking at 1 word vs 2-word pairs)
param_grid = [
    # Option 1: Naive Bayes
    {
        'clf': [MultinomialNB()],
        'tfidf__ngram_range': [(1, 1), (1, 2)], # Test single words vs bigrams
        'clf__alpha': [0.1, 1.0]
    },
    # Option 2: Support Vector Machine (Often best for text)
    {
        'clf': [SVC(kernel='linear', probability=True)], # Linear kernel is fast for text
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'clf__C': [0.1, 1.0, 10] # Regularization strength
    },
    # Option 3: Random Forest
    {
        'clf': [RandomForestClassifier()],
        'tfidf__ngram_range': [(1, 1)],
        'clf__n_estimators': [50, 100] # Number of trees
    }
]

# --- 3. RUN THE EXPERIMENT (Grid Search) ---
print("🔬 Starting Model Selection (This may take 1-2 mins)...")
print("   Comparing Naive Bayes, SVM, and Random Forest...")

grid_search = GridSearchCV(pipeline, param_grid, cv=4, verbose=1, n_jobs=-1)
grid_search.fit(X_train, y_train)

# --- 4. REPORT RESULTS ---
print("\n" + "="*40)
print("🏆 WINNER DETERMINED")
print("="*40)
print(f"Best Model: {grid_search.best_estimator_['clf']}")
print(f"Best Params: {grid_search.best_params_}")
print(f"Best Cross-Val Accuracy: {grid_search.best_score_:.4f}")

# Evaluate on Test Data
print("\n📊 Final Test Set Evaluation:")
y_pred = grid_search.predict(X_test)
print(classification_report(y_test, y_pred))

# --- 5. SAVE THE WINNER ---
print("💾 Saving the best model to 'best_deception_model.pkl'...")
with open('best_deception_model.pkl', 'wb') as f:
    pickle.dump(grid_search.best_estimator_, f)
print("✅ Done! You can now run the real-time app.")