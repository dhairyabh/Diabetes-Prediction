"""
Diabetes Classification -- Unified Model (Merged Datasets)
==========================================================
Strategy:
  - Merge Dataset 1 (Pima, 768 rows) + Dataset 2 (BRFSS, 253k rows)
  - Convert to binary classification (0 = No Diabetes, 1 = Diabetes)
  - Use common features: BMI, Age + engineered features
  - Train one unified model and report overall accuracy
"""

import os, warnings
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                               VotingClassifier, ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, balanced_accuracy_score)

try:
    import xgboost as xgb; HAS_XGB = True
    print("[OK] XGBoost", xgb.__version__)
except ImportError:
    HAS_XGB = False; print("[--] XGBoost not found")

try:
    import lightgbm as lgb; HAS_LGB = True
    print("[OK] LightGBM", lgb.__version__)
except ImportError:
    HAS_LGB = False; print("[--] LightGBM not found")

try:
    from imblearn.over_sampling import SMOTE; HAS_SMOTE = True
    print("[OK] imbalanced-learn")
except ImportError:
    HAS_SMOTE = False; print("[--] imbalanced-learn not found")


# ── Helpers ───────────────────────────────────────────────────────────────────
def section(title):
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}")

def subsection(title):
    print(f"\n  {'-'*65}\n  >>  {title}\n  {'-'*65}")


# =============================================================================
#  STEP 1: Load and Prepare Both Datasets
# =============================================================================
section("STEP 1 -- Loading & Preparing Both Datasets")

# ── Dataset 1: Pima Indians ──
df1 = pd.read_csv('diabetes.csv')

# Fix impossible zeros
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df1[zero_cols] = df1[zero_cols].replace(0, np.nan)
for c in zero_cols:
    df1[c].fillna(df1[c].median(), inplace=True)

# Select common features + target
df1_merged = pd.DataFrame({
    'BMI':    df1['BMI'],
    'Age':    df1['Age'],
    'Target': df1['Outcome'],          # Already binary (0/1)
    'Source': 'Pima'
})
print(f"  Dataset 1 (Pima):  {len(df1_merged):>8,} rows  |  Target dist: {dict(df1_merged['Target'].value_counts().sort_index())}")

# ── Dataset 2: BRFSS 2015 ──
print("  Loading BRFSS dataset (253k rows) ...")
df2 = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv')
df2.dropna(inplace=True)

# Convert 3-class to binary: 0 = No Diabetes, 1 = Pre-Diabetes or Diabetes
df2_merged = pd.DataFrame({
    'BMI':    df2['BMI'],
    'Age':    df2['Age'],
    'Target': (df2['Diabetes_012'] > 0).astype(int),   # 1 or 2 → 1
    'Source': 'BRFSS'
})
print(f"  Dataset 2 (BRFSS): {len(df2_merged):>8,} rows  |  Target dist: {dict(df2_merged['Target'].value_counts().sort_index())}")


# =============================================================================
#  STEP 2: Merge Datasets
# =============================================================================
section("STEP 2 -- Merging Datasets")

df_all = pd.concat([df1_merged, df2_merged], ignore_index=True)
print(f"  Merged dataset: {len(df_all):,} rows")
print(f"  Source breakdown: Pima={len(df1_merged):,}, BRFSS={len(df2_merged):,}")
print(f"\n  Combined target distribution:")
print(f"    0 (No Diabetes) : {(df_all['Target']==0).sum():>8,}  ({(df_all['Target']==0).mean()*100:.2f}%)")
print(f"    1 (Diabetes)    : {(df_all['Target']==1).sum():>8,}  ({(df_all['Target']==1).mean()*100:.2f}%)")


# =============================================================================
#  STEP 3: Feature Engineering (from BMI & Age)
# =============================================================================
section("STEP 3 -- Feature Engineering")

df_all['BMI_sq']       = df_all['BMI'] ** 2
df_all['Age_sq']       = df_all['Age'] ** 2
df_all['BMI_Age']      = df_all['BMI'] * df_all['Age']
df_all['BMI_div_Age']  = df_all['BMI'] / (df_all['Age'] + 1)
df_all['Age_div_BMI']  = df_all['Age'] / (df_all['BMI'] + 1)
df_all['BMI_log']      = np.log1p(df_all['BMI'])
df_all['Age_log']      = np.log1p(df_all['Age'])
df_all['BMI_Age_ratio'] = (df_all['BMI'] * df_all['Age']) / (df_all['BMI'] + df_all['Age'] + 1)

# Categorical bins
df_all['BMI_cat'] = pd.cut(df_all['BMI'],
                            bins=[0, 18.5, 25, 30, 35, 40, 200],
                            labels=[0, 1, 2, 3, 4, 5]).astype(float)
df_all['Age_cat'] = pd.cut(df_all['Age'],
                            bins=[0, 25, 35, 45, 55, 65, 200],
                            labels=[0, 1, 2, 3, 4, 5]).astype(float)

# Obesity risk flag
df_all['Obese']     = (df_all['BMI'] >= 30).astype(int)
df_all['HighAge']   = (df_all['Age'] >= 45).astype(int)
df_all['HighRisk']  = ((df_all['BMI'] >= 30) & (df_all['Age'] >= 45)).astype(int)

feature_cols = [c for c in df_all.columns if c not in ['Target', 'Source']]
print(f"  Total features: {len(feature_cols)}")
print(f"  Features: {feature_cols}")


# =============================================================================
#  STEP 4: Train/Test Split & Scaling
# =============================================================================
section("STEP 4 -- Train/Test Split & Scaling")

X = df_all[feature_cols]
y = df_all['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = RobustScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
X_test_sc  = pd.DataFrame(scaler.transform(X_test),  columns=feature_cols)

print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"  Train target dist: {dict(y_train.value_counts().sort_index())}")
print(f"  Test  target dist: {dict(y_test.value_counts().sort_index())}")

# SMOTE to handle class imbalance (84% vs 16%)
# Disabled for speed on this large dataset. We rely on class_weight='balanced' instead.
X_train_res = X_train_sc
y_train_res = y_train.reset_index(drop=True)
print("  No SMOTE (disabled for performance on 253k+ rows)")


# =============================================================================
#  STEP 5: Train Models
# =============================================================================
section("STEP 5 -- Training Models on Merged Dataset")

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
results = {}


def train_and_eval(name, model):
    """Train model, evaluate, and store results."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train_res, y_train_res)
        y_pred     = model.predict(X_test_sc)
        train_acc  = accuracy_score(y_train_res, model.predict(X_train_res))
        test_acc   = accuracy_score(y_test, y_pred)
        bal_acc    = balanced_accuracy_score(y_test, y_pred)
        f1         = f1_score(y_test, y_pred, average='weighted')
        cv_scores  = cross_val_score(model, X_train_res, y_train_res, cv=cv,
                                      scoring='accuracy', n_jobs=-1)

    print(f"\n  [{name}]")
    print(f"    Train Accuracy    : {train_acc:.4f}")
    print(f"    Test  Accuracy    : {test_acc:.4f}  <-- overall accuracy")
    print(f"    Balanced Accuracy : {bal_acc:.4f}")
    print(f"    Weighted F1       : {f1:.4f}")
    print(f"    CV 3-fold         : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['No Diabetes', 'Diabetes'],
                                zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                    No Diab  Diabetes")
    print(f"    Actual No Diab  {cm[0][0]:>7,}   {cm[0][1]:>7,}")
    print(f"    Actual Diabetes {cm[1][0]:>7,}   {cm[1][1]:>7,}")

    results[name] = {
        'train_acc': train_acc, 'test_acc': test_acc,
        'bal_acc': bal_acc, 'f1': f1,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'model': model
    }
    return test_acc


# ── Individual Models ─────────────────────────────────────────────────────────
subsection("Individual Models")

# 1. LightGBM
if HAS_LGB:
    lgb_model = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.05, num_leaves=31,
        max_depth=6, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=0.5,
        verbose=-1, random_state=42, n_jobs=-1)
    train_and_eval("LightGBM", lgb_model)

# 2. XGBoost
if HAS_XGB:
    sp = float((y_train == 0).sum()) / float((y_train == 1).sum())
    xgb_model = xgb.XGBClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=0.5,
        scale_pos_weight=sp,
        eval_metric='logloss', verbosity=0,
        random_state=42, n_jobs=-1)
    train_and_eval("XGBoost", xgb_model)

# 3. Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100, max_depth=15, min_samples_leaf=10,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1)
train_and_eval("Random Forest", rf_model)

# 4. Extra Trees
et_model = ExtraTreesClassifier(
    n_estimators=100, max_depth=15, min_samples_leaf=10,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1)
train_and_eval("Extra Trees", et_model)

# 6. Logistic Regression
lr_model = LogisticRegression(
    C=1.0, solver='saga', max_iter=1000,
    class_weight='balanced', random_state=42)
train_and_eval("Logistic Regression", lr_model)


# ── Voting Ensemble ──────────────────────────────────────────────────────────
subsection("Voting Ensemble (Best Models Combined)")

vote_estimators = []
if HAS_LGB:
    vote_estimators.append(('lgb', lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.05, num_leaves=31,
        max_depth=6, subsample=0.8, colsample_bytree=0.8,
        verbose=-1, random_state=42, n_jobs=-1)))
if HAS_XGB:
    vote_estimators.append(('xgb', xgb.XGBClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', verbosity=0,
        random_state=42, n_jobs=-1)))
vote_estimators.append(('rf', RandomForestClassifier(
    n_estimators=100, max_depth=15, max_features='sqrt',
    class_weight='balanced', random_state=42, n_jobs=-1)))

vote_model = VotingClassifier(estimators=vote_estimators, voting='soft', n_jobs=-1)
train_and_eval("Voting Ensemble", vote_model)


# =============================================================================
#  STEP 6: Final Summary
# =============================================================================
section("FINAL RESULTS -- Unified Model (Merged Datasets)")

print(f"\n  Merged data: {len(df_all):,} rows (Pima: {len(df1_merged):,} + BRFSS: {len(df2_merged):,})")
print(f"  Features used: {len(feature_cols)} (engineered from BMI & Age)")
print(f"  Task: Binary classification (No Diabetes vs Diabetes)")

# Sort by test accuracy
sorted_results = sorted(results.items(), key=lambda x: x[1]['test_acc'], reverse=True)

print(f"\n  {'Model':<25} {'Test Acc':>10} {'Bal Acc':>10} {'F1':>10} {'CV Mean':>10}")
print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
for name, r in sorted_results:
    marker = " <-- BEST" if name == sorted_results[0][0] else ""
    print(f"  {name:<25} {r['test_acc']:>10.4f} {r['bal_acc']:>10.4f} {r['f1']:>10.4f} {r['cv_mean']:>10.4f}{marker}")

best_name = sorted_results[0][0]
best = sorted_results[0][1]

print(f"\n  {'='*65}")
print(f"  OVERALL ACCURACY (Best Model - {best_name})")
print(f"  {'='*65}")
print(f"  Test Accuracy      : {best['test_acc']:.4f}  ({best['test_acc']*100:.2f}%)")
print(f"  Balanced Accuracy  : {best['bal_acc']:.4f}  ({best['bal_acc']*100:.2f}%)")
print(f"  Weighted F1-Score  : {best['f1']:.4f}  ({best['f1']*100:.2f}%)")
print(f"  CV 3-fold Mean     : {best['cv_mean']:.4f}  ({best['cv_mean']*100:.2f}%)")
print(f"  {'='*65}")
print(f"\n  All done!")
