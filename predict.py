import pandas as pd
import joblib
import re

# Load trained model
model = joblib.load("model/vehicle_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")


# Text preprocessing function
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Get user input
print("================================")
print("       AUTOFIX AI")
print("  Vehicle Problem Detection")
print("================================")

symptom = input("\nDescribe your vehicle problem: ")

# Clean user input
cleaned_symptom = clean_text(symptom)

# Convert text into TF-IDF features
symptom_vector = vectorizer.transform([cleaned_symptom])

# Predict vehicle problem
prediction = model.predict(symptom_vector)

print("\n================================")
print("       DIAGNOSIS RESULT")
print("================================")

print("Predicted Problem:", prediction[0])

print("\nNote: This is an AI-generated prediction,")
print("not a confirmed mechanical diagnosis.")

print("================================")
import pandas as pd
import joblib
import re

# Load trained model
model = joblib.load("model/vehicle_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

# Load dataset
df = pd.read_csv("dataset/vehicle_problems.csv")


# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Get user input
print("\n================================")
print("          AUTOFIX AI")
print("    Vehicle Problem Detection")
print("================================")

symptom = input("\nDescribe your vehicle problem: ")

# Clean input
cleaned_symptom = clean_text(symptom)

# Convert text using TF-IDF
symptom_vector = vectorizer.transform([cleaned_symptom])

# Predict category
prediction = model.predict(symptom_vector)[0]

# Retrieve category information
category_data = df[df["problem_category"] == prediction]

# Get general recommendations
possible_cause = category_data["possible_cause"].mode()[0]
recommended_action = category_data["recommended_action"].mode()[0]
severity = category_data["severity"].mode()[0]


# Display results
print("\n================================")
print("         DIAGNOSIS RESULT")
print("================================")

print("Predicted Problem:", prediction)
print("Possible Cause:", possible_cause)
print("Recommended Action:", recommended_action)
print("Severity:", severity)

print("\nNote: AI predictions are not confirmed diagnoses.")
print("Consult a qualified mechanic for verification.")

print("================================")