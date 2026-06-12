"""
train_model.py
--------------
Trains a Random Forest classifier on the Pima Indians Diabetes dataset,
evaluates it, and saves the model + scaler to disk for use by app.py.

Run once:
    python train_model.py
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)

# -- Paths
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, 'diabetes', 'diabetes.csv')
MODEL_PATH  = os.path.join(BASE_DIR, 'diabetes', 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'diabetes', 'scaler.pkl')

# -- Load Data
print("[*] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"    Shape: {df.shape}")
print(f"    Outcome distribution:\n{df['Outcome'].value_counts()}\n")

# -- Replace biologically implausible zeros with column median
zero_impute_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_impute_cols:
    median_val = df[col][df[col] != 0].median()
    df[col]    = df[col].replace(0, median_val)
    print(f"    {col}: zeros -> median ({median_val:.2f})")

print()

FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
TARGET   = 'Outcome'

X = df[FEATURES].values
y = df[TARGET].values

# -- Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# -- Scaling
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# -- Train Model
print("[*] Training Random Forest classifier...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# -- Evaluate
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc       = accuracy_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_proba)
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')

print("\n[RESULTS]")
print(f"    Accuracy  : {acc*100:.2f}%")
print(f"    ROC-AUC   : {roc_auc:.4f}")
print(f"    5-Fold CV : {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")
print(f"\n    Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
print(f"\n    Classification Report:\n{classification_report(y_test, y_pred, target_names=['No Diabetes','Diabetes'])}")

importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("    Feature Importances:")
for feat, imp in importances.items():
    print(f"      {feat:<35} {imp:.4f}")

# -- Save Artifacts
joblib.dump(model,  MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
print(f"\n[OK] Model saved  -> {MODEL_PATH}")
print(f"[OK] Scaler saved -> {SCALER_PATH}")
