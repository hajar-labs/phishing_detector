"""
evaluation.py
--------------
Model evaluation utilities: metrics table, confusion matrix plots, and
false-negative deep-dive (the "why did the model miss this phish?" analysis
that's the most important part of the report).

Also includes a trivial blacklist baseline for comparison: a URL is
flagged only if its exact string (or domain) was seen during "training"
(i.e. is in a known-bad list). This is meant to illustrate why a blacklist
fails to generalize to brand-new phishing URLs, unlike a learned classifier.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from feature_engineering import FEATURE_COLUMNS, extract_features


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
    }


def metrics_table(predictions: dict, y_true) -> pd.DataFrame:
    rows = {name: compute_metrics(y_true, preds) for name, preds in predictions.items()}
    return pd.DataFrame(rows).T.round(3)


def plot_confusion_matrices(predictions: dict, y_true, save_path: str = None):
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_true, preds)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
            xticklabels=["Legit", "Phishing"], yticklabels=["Legit", "Phishing"],
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def find_false_negatives(y_true, y_pred, urls, n: int = 5) -> pd.DataFrame:
    """
    False negative = actual phishing (1) predicted as legitimate (0).
    These are the dangerous errors in a security context: a user visits
    a real phishing site the model waved through.
    """
    df = pd.DataFrame({"url": urls, "actual": y_true, "predicted": y_pred})
    df = df.reset_index(drop=True)
    fn = df[(df["actual"] == 1) & (df["predicted"] == 0)]
    fn_sample = fn.head(n).copy()

    # attach feature values so we can inspect *why* the model was fooled
    feat_rows = fn_sample["url"].apply(extract_features).apply(pd.Series)
    fn_full = pd.concat([fn_sample.reset_index(drop=True), feat_rows.reset_index(drop=True)], axis=1)
    return fn_full


def blacklist_baseline(train_urls: set, test_urls: pd.Series) -> pd.Series:
    """
    Simple blacklist: flag a URL as phishing only if its exact string was
    already in the "known bad" set. Anything unseen defaults to "legit" —
    which is exactly the weakness this baseline is meant to expose: it
    cannot catch any phishing URL it hasn't seen verbatim before.
    """
    return test_urls.apply(lambda u: 1 if u in train_urls else 0)


if __name__ == "__main__":
    import joblib
    from train_models import load_features, split_data, predict_all

    df = load_features()
    X_train, X_test, y_train, y_test = split_data(df)
    fitted_models = joblib.load("data/fitted_models.joblib")
    scaler = joblib.load("data/scaler.joblib")

    predictions = predict_all(fitted_models, scaler, X_test)

    print(metrics_table(predictions, y_test))

    plot_confusion_matrices(predictions, y_test, save_path="figures/confusion_matrices.png")
    print("\nSaved figures/confusion_matrices.png")

    test_urls = df.loc[X_test.index, "url"]
    best_model_name = max(predictions, key=lambda n: f1_score(y_test, predictions[n]))
    fn_df = find_false_negatives(y_test.values, predictions[best_model_name], test_urls.values, n=5)
    fn_df.to_csv("data/false_negatives.csv", index=False)
    print(f"\nFalse negatives for {best_model_name}:")
    print(fn_df[["url"] + FEATURE_COLUMNS])
