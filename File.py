# PROJECT 05 - TRAIN AND SAVE TITANIC MODEL

!pip install -q pandas numpy scikit-learn joblib

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Titanic dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

# Select features
FEATURES = ["Pclass", "Sex", "Age", "Fare"]

# Clean dataset
df = df[FEATURES + ["Survived"]].dropna()

# Encode gender
df["Sex"] = df["Sex"].map({"female": 1, "male": 0})

# Input and target
X = df[FEATURES]
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Decision Tree model
model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
joblib.dump(model, "model.joblib")

print("\nModel saved successfully!")

# Download model
from google.colab import files
files.download("model.joblib")
