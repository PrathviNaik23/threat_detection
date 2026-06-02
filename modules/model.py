"""
model.py
--------
Defines and trains the AI cyber threat detection model.
Uses a Random Forest classifier as the core algorithm.
Also evaluates with Decision Tree and Naive Bayes for comparison.
"""

import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)


class CyberThreatModel:
    """
    AI-based cyber threat detection model.

    Trains three classifiers and picks the best one.
    Saves model metrics and the trained model to disk.
    """

    def __init__(self):
        self.best_model    = None
        self.best_name     = None
        self.accuracy      = None
        self.report        = None
        self.conf_matrix   = None
        self.X_test        = None
        self.y_test        = None
        self.feature_names = None

    # ── Training ──────────────────────────────────────────────────
    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Split data, train three models, pick the best by accuracy.

        Parameters
        ----------
        X : feature matrix
        y : label vector
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.X_test = X_test
        self.y_test = y_test

        candidates = {
            "Random Forest":   RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "Decision Tree":   DecisionTreeClassifier(max_depth=10, random_state=42),
            "Naive Bayes":     GaussianNB(),
        }

        best_acc   = -1
        best_name  = None
        best_model = None

        print("\n      ┌─────────────────────────────────────────┐")
        print(  "      │   Model Comparison                      │")
        print(  "      ├──────────────────┬──────────────────────┤")
        print(  "      │ Model            │ Accuracy             │")
        print(  "      ├──────────────────┼──────────────────────┤")

        for name, clf in candidates.items():
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            acc   = accuracy_score(y_test, preds)
            print(f"      │ {name:<16} │ {acc*100:>6.2f}%              │")

            if acc > best_acc:
                best_acc   = acc
                best_name  = name
                best_model = clf
                best_preds = preds

        print(  "      └──────────────────┴──────────────────────┘")
        print(f"\n      ✔  Best model: {best_name} ({best_acc*100:.2f}% accuracy)")

        self.best_model  = best_model
        self.best_name   = best_name
        self.accuracy    = best_acc
        self.report      = classification_report(y_test, best_preds)
        self.conf_matrix = confusion_matrix(y_test, best_preds)

        # Save model to disk
        os.makedirs("models", exist_ok=True)
        with open("models/threat_model.pkl", "wb") as f:
            pickle.dump(best_model, f)

        # Save metrics
        with open("models/metrics.txt", "w") as f:
            f.write(f"Best Model : {best_name}\n")
            f.write(f"Accuracy   : {best_acc*100:.2f}%\n\n")
            f.write("Classification Report:\n")
            f.write(self.report)
            f.write("\nConfusion Matrix:\n")
            f.write(str(self.conf_matrix))

        print("      Model and metrics saved to models/")

    # ── Prediction ────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict threat labels for a batch of feature vectors."""
        return self.best_model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities (for confidence scoring)."""
        if hasattr(self.best_model, "predict_proba"):
            return self.best_model.predict_proba(X)
        return None

    # ── Persistence ───────────────────────────────────────────────
    @staticmethod
    def load(path="models/threat_model.pkl"):
        """Load a previously saved model."""
        with open(path, "rb") as f:
            return pickle.load(f)
