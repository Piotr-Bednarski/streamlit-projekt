import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

sciezka_skryptu = os.path.dirname(os.path.abspath(__file__))
sciezka_modelu = os.path.join(sciezka_skryptu, "model.pkl")

df = pd.read_csv("heart.csv")
print(f"Wczytano dane: {df.shape[0]} wierszy, {df.shape[1]} kolumn")

categorical_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
numeric_copls   = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
cel = "HeartDisease"

X = df[categorical_cols + numeric_copls]
y = df[cel]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_copls),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )),
])

print("Trening modelu...")
pipeline.fit(X_train, y_train)

y_pred  = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]
accuracy  = accuracy_score(y_test, y_pred)
auc_score = roc_auc_score(y_test, y_proba)

print(f"\nDokladnosc: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"AUC-ROC:    {auc_score:.4f}")
print("\n" + classification_report(y_test, y_pred,
                                   target_names=["Brak choroby", "Choroba serca"]))

cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
print(f"Walidacja krzyzowa (5-fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

rf_model = pipeline.named_steps["classifier"]
ohe        = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
ohe_names  = ohe.get_feature_names_out(categorical_cols).tolist()
all_feats  = numeric_copls + ohe_names
feat_imp   = dict(zip(all_feats, rf_model.feature_importances_))

joblib.dump({
    "pipeline":           pipeline,
    "feature_names":      categorical_cols + numeric_copls,
    "numeric_cols":       numeric_copls,
    "categorical_cols":   categorical_cols,
    "feature_importance": feat_imp,
    "accuracy":           accuracy,
    "auc":                auc_score,
}, sciezka_modelu)

