"""
train_models.py
-----------------
Trains and compares three classifiers on the extracted URL features:
  1. Logistic Regression   (linear baseline)
  2. Random Forest         (bagged trees, required)
  3. Gradient Boosting     (boosted trees — chosen as the "third classifier"
                            because it contrasts nicely with Random Forest:
                            both are tree ensembles but built very
                            differently, which makes for a more informative
                            comparison than picking an unrelated model
                            like SVM or KNN)

Uses an 80/20 stratified train/test split so both classes stay balanced
in the test set, and a fixed random_state everywhere for reproducibility.
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from feature_engineering import FEATURE_COLUMNS

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_features(path: str = "data/features.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def train_all(X_train, y_train, scale_for_logreg: bool = True):
    """Train all three models. Logistic Regression gets scaled features
    (it's sensitive to feature magnitude); tree models don't need scaling."""
    models = get_models()
    fitted = {}
    scaler = StandardScaler().fit(X_train)

    for name, model in models.items():
        if name == "Logistic Regression" and scale_for_logreg:
            model.fit(scaler.transform(X_train), y_train)
        else:
            model.fit(X_train, y_train)
        fitted[name] = model

    return fitted, scaler


def predict_all(fitted_models: dict, scaler, X_test):
    preds = {}
    for name, model in fitted_models.items():
        if name == "Logistic Regression":
            preds[name] = model.predict(scaler.transform(X_test))
        else:
            preds[name] = model.predict(X_test)
    return preds


if __name__ == "__main__":
    df = load_features()
    X_train, X_test, y_train, y_test = split_data(df)

    fitted_models, scaler = train_all(X_train, y_train)
    predictions = predict_all(fitted_models, scaler, X_test)

    joblib.dump(fitted_models, "data/fitted_models.joblib")
    joblib.dump(scaler, "data/scaler.joblib")
    X_test.assign(label=y_test).to_csv("data/test_set.csv", index=False)

    from sklearn.metrics import accuracy_score

    for name, preds in predictions.items():
        acc = accuracy_score(y_test, preds)
        print(f"{name}: accuracy = {acc:.3f}")

    print("\nSaved: data/fitted_models.joblib, data/scaler.joblib, data/test_set.csv")
