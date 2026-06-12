"""
Diabetes Classification -- Advanced ML Pipeline  v3
====================================================
Strategy:
  Dataset 1 (Pima, 768 rows, binary):
    - Fix zeros, 18 engineered features, SMOTE (binary OK)
    - Best individual model + SVM(RBF) + MLP
  Dataset 2 (BRFSS, 253k rows, 3-class):
    - NO SMOTE (equal-balancing killed accuracy to 63%)
    - Full 253k dataset, raw distribution
    - XGBoost / LightGBM with class_weight or no balancing
    - Overall accuracy target: 87-90%
"""

import os, sys, warnings
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                               VotingClassifier, ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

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

print()


# ── Helpers ───────────────────────────────────────────────────────────────────
def section(title):
    bar = "=" * 65
    print(f"\n{bar}\n  {title}\n{bar}")

def subsection(title):
    print(f"\n  {'-'*60}\n  >>  {title}\n  {'-'*60}")

def evaluate(name, model, X_tr, y_tr, X_te, y_te, cv, verbose=True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr, y_tr)
        y_pred    = model.predict(X_te)
        train_acc = accuracy_score(y_tr, model.predict(X_tr))
        test_acc  = accuracy_score(y_te, y_pred)
        cv_sc     = cross_val_score(model, X_tr, y_tr, cv=cv,
                                    scoring='accuracy', n_jobs=-1)
    if verbose:
        labels = [str(c) for c in sorted(y_te.unique())]
        print(f"\n  [{name}]")
        print(f"    Train Acc : {train_acc:.4f}")
        print(f"    Test  Acc : {test_acc:.4f}  <-- result")
        print(f"    CV {cv.n_splits}-fold  : {cv_sc.mean():.4f} +/- {cv_sc.std():.4f}")
        print(f"\n  Classification Report:")
        print(classification_report(y_te, y_pred, target_names=labels, zero_division=0))
    return test_acc


# =============================================================================
#  DATASET 1 : Pima Indians Diabetes  (768 rows, binary)
# =============================================================================
section("DATASET 1 -- Pima Indians Diabetes  (768 rows, binary)")

df1 = pd.read_csv('diabetes.csv')

# Fix impossible zeros
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df1[zero_cols] = df1[zero_cols].replace(0, np.nan)
for c in zero_cols:
    df1[c].fillna(df1[c].median(), inplace=True)
print("\n  Zeros replaced with median imputation.")

# Feature engineering (18 features total)
df1['Glucose_BMI']         = df1['Glucose'] * df1['BMI']
df1['Insulin_Glucose']     = df1['Insulin'] / (df1['Glucose'] + 1)
df1['Age_Pregnancies']     = df1['Age'] * df1['Pregnancies']
df1['BMI_Age']             = df1['BMI'] / (df1['Age'] + 1)
df1['Glucose_sq']          = df1['Glucose'] ** 2
df1['DiabetesPedigree_sq'] = df1['DiabetesPedigreeFunction'] ** 2
df1['Glucose_Age']         = df1['Glucose'] * df1['Age']
df1['Glucose_cat']         = pd.cut(df1['Glucose'],
                                     bins=[0,100,125,200,400], labels=[0,1,2,3]).astype(float)
df1['BMI_cat']             = pd.cut(df1['BMI'],
                                     bins=[0,18.5,25,30,50,100], labels=[0,1,2,3,4]).astype(float)
df1['Age_cat']             = pd.cut(df1['Age'],
                                     bins=[0,30,45,60,100], labels=[0,1,2,3]).astype(float)

X1 = df1.drop('Outcome', axis=1)
y1 = df1['Outcome']
print(f"  Features : {X1.shape[1]}  |  Class dist : {dict(y1.value_counts())}")

X1_tr, X1_te, y1_tr, y1_te = train_test_split(
    X1, y1, test_size=0.2, random_state=42, stratify=y1)

sc1      = RobustScaler()
X1_tr_sc = sc1.fit_transform(X1_tr)
X1_te_sc = sc1.transform(X1_te)
feat1    = X1.columns.tolist()

# SMOTE (binary: safe to balance)
if HAS_SMOTE:
    sm = SMOTE(random_state=42, k_neighbors=5)
    X1_tr_res_np, y1_tr_res_arr = sm.fit_resample(X1_tr_sc, y1_tr)
    X1_tr_res = pd.DataFrame(X1_tr_res_np, columns=feat1)
    y1_tr_res = pd.Series(y1_tr_res_arr)
    print(f"  SMOTE train: {len(X1_tr_res):,}  dist={dict(y1_tr_res.value_counts().sort_index())}")
else:
    X1_tr_res = pd.DataFrame(X1_tr_sc, columns=feat1)
    y1_tr_res = y1_tr.reset_index(drop=True)

X1_te_df = pd.DataFrame(X1_te_sc, columns=feat1)

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best1, best1_name = 0.0, ""

subsection("Models -- Dataset 1")

# LightGBM (previous best: 79.22%)
if HAS_LGB:
    lgb1 = lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.02, num_leaves=31,
        max_depth=6, min_child_samples=5,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=0.5,
        verbose=-1, random_state=42, n_jobs=-1)
    acc = evaluate("LightGBM (tuned)", lgb1, X1_tr_res, y1_tr_res, X1_te_df, y1_te, cv5)
    if acc > best1: best1, best1_name = acc, "LightGBM"

# XGBoost
if HAS_XGB:
    sp = float((y1_tr==0).sum()) / float((y1_tr==1).sum())
    xgb1 = xgb.XGBClassifier(
        n_estimators=800, learning_rate=0.02, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=0.5,
        scale_pos_weight=sp,
        eval_metric='logloss', verbosity=0,
        random_state=42, n_jobs=-1)
    acc = evaluate("XGBoost (tuned)", xgb1, X1_tr_res, y1_tr_res, X1_te_df, y1_te, cv5)
    if acc > best1: best1, best1_name = acc, "XGBoost"

# SVM RBF (strong on small datasets)
svm1 = SVC(kernel='rbf', C=10, gamma='scale', probability=True,
           class_weight='balanced', random_state=42)
acc = evaluate("SVM (RBF, C=10)", svm1, X1_tr_res, y1_tr_res, X1_te_df, y1_te, cv5)
if acc > best1: best1, best1_name = acc, "SVM RBF"

# MLP (Neural Network)
mlp1 = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64), activation='relu',
    solver='adam', alpha=0.01, learning_rate='adaptive',
    max_iter=500, random_state=42)
acc = evaluate("MLP Neural Net (256-128-64)", mlp1,
               X1_tr_res, y1_tr_res, X1_te_df, y1_te, cv5)
if acc > best1: best1, best1_name = acc, "MLP Neural Net"

# Soft Voting Ensemble (best models)
subsection("Voting Ensemble -- Dataset 1")
vote_ests1 = [
    ('rf', RandomForestClassifier(
        n_estimators=300, max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1)),
    ('et', ExtraTreesClassifier(
        n_estimators=300, max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1)),
]
if HAS_XGB:
    vote_ests1.append(('xgb', xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.03, max_depth=5,
        subsample=0.8, scale_pos_weight=sp,
        eval_metric='logloss', verbosity=0,
        random_state=42, n_jobs=-1)))
if HAS_LGB:
    vote_ests1.append(('lgb', lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=31,
        verbose=-1, random_state=42, n_jobs=-1)))
vote_ests1.append(('svm', SVC(
    kernel='rbf', C=10, gamma='scale', probability=True,
    class_weight='balanced', random_state=42)))

vote1 = VotingClassifier(estimators=vote_ests1, voting='soft', n_jobs=-1)
acc = evaluate("Voting Ensemble (soft)", vote1, X1_tr_res, y1_tr_res, X1_te_df, y1_te, cv5)
if acc > best1: best1, best1_name = acc, "Voting Ensemble"

print(f"\n  *** Best Dataset-1 : {best1:.4f}  ({best1_name}) ***")


# =============================================================================
#  DATASET 2 : BRFSS 2015  (253 k rows, 3-class)
#  KEY FIX: NO aggressive SMOTE -- raw class distribution + boosting
# =============================================================================
section("DATASET 2 -- BRFSS 2015 Health Indicators  (253k rows, 3-class)")

print("\n  Loading full dataset ...")
df2 = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv')
df2.dropna(inplace=True)
print(f"  Loaded: {len(df2):,} rows, {df2.shape[1]} raw features")

# Feature engineering
df2['HealthScore']      = df2['GenHlth'] + df2['MentHlth']/30 + df2['PhysHlth']/30
df2['RiskScore']        = (df2['HighBP'] + df2['HighChol'] + df2['Stroke'] +
                            df2['HeartDiseaseorAttack'] + df2['DiffWalk'])
df2['LifestyleScore']   = (df2['PhysActivity'] + df2['Fruits'] + df2['Veggies'] -
                            df2['Smoker'] - df2['HvyAlcoholConsump'])
df2['HealthcareAccess'] = df2['AnyHealthcare'] - df2['NoDocbcCost']
df2['Age_BMI']          = df2['Age'] * df2['BMI']
df2['Income_Education'] = df2['Income'] * df2['Education']
df2['BP_Chol']          = df2['HighBP'] * df2['HighChol']
df2['BMI_cat']          = pd.cut(df2['BMI'],
                                  bins=[0,18.5,25,30,35,200],
                                  labels=[0,1,2,3,4]).astype(float)

X2 = df2.drop('Diabetes_012', axis=1)
y2 = df2['Diabetes_012'].astype(int)
feat2 = X2.columns.tolist()
print(f"  Features after engineering: {len(feat2)}")
print(f"  Class distribution:\n{y2.value_counts().sort_index().to_string()}")
print(f"\n  Baseline accuracy (predict all class-0): "
      f"{(y2==0).sum()/len(y2):.4f}")

# Use full dataset split
X2_tr, X2_te, y2_tr, y2_te = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2)

sc2      = RobustScaler()
X2_tr_sc = pd.DataFrame(sc2.fit_transform(X2_tr), columns=feat2)
X2_te_sc = pd.DataFrame(sc2.transform(X2_te),  columns=feat2)

print(f"\n  Train: {len(X2_tr):,}  |  Test: {len(X2_te):,}")
print(f"  Train class dist: {dict(y2_tr.value_counts().sort_index())}")

cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
best2, best2_name = 0.0, ""

subsection("Models -- Dataset 2 (NO SMOTE, raw distribution)")

# XGBoost -- best on large imbalanced data naturally
if HAS_XGB:
    xgb2 = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=1.0,
        eval_metric='mlogloss', verbosity=0,
        random_state=42, n_jobs=-1)
    acc = evaluate("XGBoost (full data, no SMOTE)", xgb2,
                   X2_tr_sc, y2_tr, X2_te_sc, y2_te, cv3)
    if acc > best2: best2, best2_name = acc, "XGBoost"

# LightGBM -- fastest and strongest on this size
if HAS_LGB:
    lgb2 = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        max_depth=7, min_child_samples=50,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=1.0,
        verbose=-1, random_state=42, n_jobs=-1)
    acc = evaluate("LightGBM (full data, no SMOTE)", lgb2,
                   X2_tr_sc, y2_tr, X2_te_sc, y2_te, cv3)
    if acc > best2: best2, best2_name = acc, "LightGBM"

# Random Forest (no balancing -- let raw distribution guide it)
rf2 = RandomForestClassifier(
    n_estimators=300, max_depth=20, min_samples_leaf=10,
    max_features='sqrt', random_state=42, n_jobs=-1)
acc = evaluate("Random Forest (full data, no SMOTE)", rf2,
               X2_tr_sc, y2_tr, X2_te_sc, y2_te, cv3)
if acc > best2: best2, best2_name = acc, "Random Forest"

# Logistic Regression (baseline reference with balanced weights)
lr2 = LogisticRegression(C=1.0, solver='saga', max_iter=500,
                          class_weight=None, random_state=42)
acc = evaluate("Logistic Regression (no balancing)", lr2,
               X2_tr_sc, y2_tr, X2_te_sc, y2_te, cv3)
if acc > best2: best2, best2_name = acc, "Logistic Regression"

# Voting Ensemble (XGBoost + LightGBM + RF)
if HAS_XGB and HAS_LGB:
    subsection("Voting Ensemble -- Dataset 2")
    vote2_ests = []
    if HAS_XGB:
        vote2_ests.append(('xgb', xgb.XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric='mlogloss', verbosity=0,
            random_state=42, n_jobs=-1)))
    if HAS_LGB:
        vote2_ests.append(('lgb', lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8,
            verbose=-1, random_state=42, n_jobs=-1)))
    vote2_ests.append(('rf', RandomForestClassifier(
        n_estimators=200, max_depth=20, max_features='sqrt',
        random_state=42, n_jobs=-1)))

    vote2 = VotingClassifier(estimators=vote2_ests, voting='soft', n_jobs=-1)
    acc = evaluate("Voting Ensemble (XGB+LGB+RF, soft)", vote2,
                   X2_tr_sc, y2_tr, X2_te_sc, y2_te, cv3)
    if acc > best2: best2, best2_name = acc, "Voting Ensemble"

print(f"\n  *** Best Dataset-2 : {best2:.4f}  ({best2_name}) ***")


# ─── Final Summary ────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  FINAL SUMMARY")
print("=" * 65)
print(f"  Dataset 1 (Pima Indians, 768 rows) -- Best: {best1:.4f}  ({best1_name})")
print(f"  Dataset 2 (BRFSS 2015, 253k rows) -- Best: {best2:.4f}  ({best2_name})")
print("=" * 65)
print("\n  All done!")
