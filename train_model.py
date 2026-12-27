import pandas as pd
import numpy as np
import re
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# 1. Load dataset

df = pd.read_csv("dataset/vehicle_problems.csv")

print("Dataset loaded successfully!")
print("Total records:", len(df))


# 2. Text preprocessing

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


df["cleaned_symptoms"] = df["symptom_text"].apply(clean_text)


# 3. Separate features and labels

X = df["cleaned_symptoms"]

y = df["problem_category"]
# 4. Compare Machine Learning Models

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Multinomial Naive Bayes": MultinomialNB(),

    "Linear SVM": LinearSVC(
        max_iter=5000,
        random_state=42
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]

print("\nMODEL COMPARISON")
print("========================")

for name, classifier in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2)
        )),
        ("model", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring
    )

    print(f"\n{name}")
    print("Average Accuracy:",
          round(scores["test_accuracy"].mean() * 100, 2), "%")
    print("Average Precision:",
          round(scores["test_precision_macro"].mean(), 3))
    print("Average Recall:",
          round(scores["test_recall_macro"].mean(), 3))
    print("Average F1-Score:",
          round(scores["test_f1_macro"].mean(), 3))
# 5-Fold Stratified Cross-Validation

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2)
    )),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_validate(
    pipeline,
    X,
    y,
    cv=cv,
    scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"]
)

print("\n5-FOLD CROSS-VALIDATION RESULTS")
print("================================")

print("Accuracy:", scores["test_accuracy"])
print("Average Accuracy:", round(scores["test_accuracy"].mean() * 100, 2), "%")

print("Average Precision:", round(scores["test_precision_macro"].mean(), 3))
print("Average Recall:", round(scores["test_recall_macro"].mean(), 3))
print("Average F1-Score:", round(scores["test_f1_macro"].mean(), 3))

# 4. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDataset Split")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# 5. TF-IDF Vectorization

vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2)
)

# Fit only on training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing data
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF Completed!")
print("Feature matrix:", X_train_tfidf.shape)



# 6. Train Calibrated Linear SVM

base_model = LinearSVC(
    max_iter=5000,
    random_state=42
)

model = CalibratedClassifierCV(
    base_model,
    method="sigmoid",
    cv=5
)

model.fit(X_train_tfidf, y_train)

print("\nCalibrated Linear SVM trained successfully!")


# 7. Model evaluation

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("========================")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))


# 8. Save trained model

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/vehicle_model_svm_test.pkl")

joblib.dump(vectorizer, "model/tfidf_vectorizer_svm_test.pkl")

print("\nModel saved successfully!")

print("TF-IDF vectorizer saved successfully!")