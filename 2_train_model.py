import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from utils import flip_landmarks_x

DATA_FILE = "hand_landmarks.csv"
MODEL_FILE = "sign_model.pkl"


def main():
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Run 1_collect_data.py first.")
        return

    df = pd.read_csv(DATA_FILE)
    unique_labels = sorted(df["label"].unique())
    if len(unique_labels) < 2:
        print("Error: Collect at least 2 different signs before training.")
        return

    X_raw = df.drop(columns=["label"]).values
    y_raw = df["label"].values

    X_flipped = np.array([flip_landmarks_x(row) for row in X_raw])
    X = np.vstack([X_raw, X_flipped])
    y = np.concatenate([y_raw, y_raw])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTrained on {len(X_train)} samples | Tested on {len(X_test)} samples")
    print(f"Signs: {unique_labels}")
    print(f"Test Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))

    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"model": model, "labels": unique_labels}, f)

    print(f"Model saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
