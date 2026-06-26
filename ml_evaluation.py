from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import json
import re
import os
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import pdfplumber

# --- File Paths ---
PDF_PATH = "knowledge_base.pdf"
JSON_PATH = "patient_cases.json"

assert os.path.exists(PDF_PATH), f"{PDF_PATH} not found."
assert os.path.exists(JSON_PATH), f"{JSON_PATH} not found."

# --- Extract training data from knowledge_base.pdf ---
print(f"Reading training data from {PDF_PATH}")
symptom_bank = {}
try:
    with pdfplumber.open(PDF_PATH) as pdf:
        full_text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    # Regex pattern to capture Disease Name and Symptoms
    pattern = re.compile(
        r"Disease Name\s*:\s*(.+?)\n(?:.|\n){0,500}?Symptoms\s*:(.*?)(?=\n(?:Risk Factors|Diagnostic Criteria|Threshold Values|Disease Name)\s*:|$)",
        re.IGNORECASE | re.DOTALL
    )

    matches = list(pattern.finditer(full_text))

    if not matches:
        # Fallback parsing if primary regex fails
        print("Warning: Primary regex failed. Attempting line-by-line parsing.")
        current_disease = None
        current_symptoms = []
        lines = full_text.splitlines()
        for i, line in enumerate(lines):
            line = line.strip()
            if line.lower().startswith('disease name:'):
                if current_disease and current_symptoms:
                    symptom_bank[current_disease] = " ".join(current_symptoms)
                current_disease = line.split(':', 1)[1].strip()
                current_symptoms = []
            elif line.lower().startswith('symptoms:'):
                pass
            elif current_disease and line.startswith('-'):
                symptom_text = line[1:].strip()
                symptom_text = re.sub(r'\s+', ' ', symptom_text).replace(',', '').strip()
                if symptom_text:
                    current_symptoms.append(symptom_text.lower())
        # Add the last disease
        if current_disease and current_symptoms:
            symptom_bank[current_disease] = " ".join(current_symptoms)
    else:
        for m in matches:
            disease_name = m.group(1).strip()
            symptoms_blob = m.group(2).strip()
            bullets = []
            for line in symptoms_blob.splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("-") or line.startswith("–"):
                    bullets.append(line[1:].strip())
                else:
                    cleaned_line = re.sub(r'\s+', ' ', line).replace(',', '').strip()
                    if cleaned_line:
                        bullets.append(cleaned_line)

            if disease_name and bullets:
                symptom_bank[disease_name] = " ".join([b.lower() for b in bullets])

except Exception as e:
    print(f"Error parsing PDF: {e}")
    print("Creating dummy symptom data due to PDF parsing error.")
    symptom_bank = {
        "Fever": "fever chills body aches",
        "Cough": "dry cough wet cough sore throat"
    }

# Create training dataframe
train_df = pd.DataFrame([{'disease': k, 'symptoms': v} for k, v in symptom_bank.items()])

if train_df.empty:
    raise ValueError("No training data extracted from PDF. Please check PDF content and parsing logic.")

print(f"Extracted {len(train_df)} diseases and their symptoms for training.")
print("\nTraining data sample:")
print(train_df.head())

# --- Process test data from JSON ---
print(f"\nLoading test data from {JSON_PATH}")
try:
    with open(JSON_PATH, 'r') as f:
        test_cases = json.load(f)
except FileNotFoundError:
    print(f"Error: {JSON_PATH} not found. Please upload it.")
    exit()

test_data = []
for case in test_cases:
    symptoms_list_case = case.get('symptoms', [])
    if not isinstance(symptoms_list_case, list):
        print(f"Warning: 'symptoms' for case {case.get('disease', 'Unknown Case')} is not a list. Skipping.")
        continue

    test_data.append({
        'disease': case.get('disease', 'Unknown'),
        'symptoms_text': ' '.join([str(s).lower().strip() for s in symptoms_list_case if s is not None]),
        'original_symptoms': symptoms_list_case
    })

test_df = pd.DataFrame(test_data)

if test_df.empty:
    raise ValueError("No test data loaded from JSON. Please check JSON file content.")

print(f"Loaded {len(test_df)} test cases.")
print("\nTest data sample:")
print(test_df.head())

# --- Data Preprocessing and Feature Extraction ---
print("\nPreprocessing data and extracting features...")


# ============================
# Evaluate Different Vectorizers
# ============================

vectorizers = {
    "TF-IDF": TfidfVectorizer(stop_words="english", ngram_range=(1, 2)),
    "CountVectorizer": CountVectorizer(stop_words="english", ngram_range=(1, 2))
}

all_results = []

for vec_name, vectorizer in vectorizers.items():

    print(f"\n{'='*60}")
    print(f"Using {vec_name}")
    print(f"{'='*60}")

    # -----------------------
    # Feature Extraction
    # -----------------------
    X_train = vectorizer.fit_transform(train_df["symptoms"])
    X_test = vectorizer.transform(test_df["symptoms_text"])

    # Encode labels
    all_disease_names = list(
        set(train_df["disease"].tolist() + test_df["disease"].tolist())
    )

    le = LabelEncoder()
    le.fit(all_disease_names)

    y_train_encoded = le.transform(train_df["disease"])
    y_test_encoded = le.transform(test_df["disease"])

    # -----------------------
    # Models
    # -----------------------
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel="linear", probability=True),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier()
    }

    results = []

    for model_name, model in models.items():

        print(f"Training {model_name}...")

        try:
            model.fit(X_train, y_train_encoded)
            y_pred = model.predict(X_test)

            results.append({
                "Vectorizer": vec_name,
                "Model": model_name,
                "Accuracy": accuracy_score(y_test_encoded, y_pred),
                "Precision": precision_score(
                    y_test_encoded,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                ),
                "Recall": recall_score(
                    y_test_encoded,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                ),
                "F1-Score": f1_score(
                    y_test_encoded,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                ),
            })

        except Exception as e:
            print(f"Error training {model_name}: {e}")

            results.append({
                "Vectorizer": vec_name,
                "Model": model_name,
                "Accuracy": np.nan,
                "Precision": np.nan,
                "Recall": np.nan,
                "F1-Score": np.nan,
            })

    results_df = pd.DataFrame(results)

    print(f"\nResults using {vec_name}")
    print(results_df)

    all_results.append(results_df)

# ============================
# Combined Results
# ============================

final_results = pd.concat(all_results, ignore_index=True)

print("\n")
print("="*80)
print("FINAL COMPARISON")
print("="*80)
print(final_results)

# Optional: save results
final_results.to_csv("vectorizer_comparison.csv", index=False)
print("\nResults saved to vectorizer_comparison.csv")