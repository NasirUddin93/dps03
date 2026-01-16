import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# 1. Load REAL Dataset (Matches Report)
# Ensure 'data/diabetes.csv' exists
if not os.path.exists('data/diabetes.csv'):
    print(" Error: diabetes.csv not found in data/ folder.")
    exit()

df = pd.read_csv('data/diabetes.csv')

# 2. Handle Zero Values (Matches Report Methodology)
# Replace zeros with NaN and then fill with mean (Simple Imputation)
cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_fix:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].mean())

# 3. Define Features (All 8 features as per Report)
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 4. Train/Test Split (80/20 as per Report)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train Random Forest (Matches Report)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}") # Should be close to 72-76%

# 7. Save Model & Means (Important for App Imputation)
if not os.path.exists("model"):
    os.makedirs("model")

# Save the model
joblib.dump(model, "model/disease_model.pkl")

# Save the column means so the App can use them for imputation
means = X.mean()
joblib.dump(means, "model/feature_means.pkl")

print(" Model and Feature Means saved successfully!")