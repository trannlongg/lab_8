"""
ITA202 - LAB 8: MINI PROJECT
Quy trinh Machine Learning End-to-End:
1. Tao du lieu va tien xu ly
2. Baseline Pipeline: StandardScaler + LogisticRegression
3. Toi uu RandomForestClassifier bang GridSearchCV
4. Danh gia, ve Confusion Matrix, luu va nap lai mo hinh

Cai dat thu vien:
    pip install numpy pandas matplotlib scikit-learn joblib
Chay:
    python ITA202_Lab8_Mini_Project.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ============================================================
# CAU HINH
# ============================================================
RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "lab8_best_model.pkl")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print("=" * 65)
    print("ITA202 - LAB 8: MINI PROJECT")
    print("=" * 65)

    # --------------------------------------------------------
    # BAI 1: TAO DU LIEU, TACH X/y, CHIA TRAIN/TEST 75/25
    # --------------------------------------------------------
    print("\n[BAI 1] TAO DU LIEU VA TIEN XU LY")

    # Tao bo du lieu phan loai gia lap gom 1000 mau, 10 dac trung.
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        weights=[0.55, 0.45],
        class_sep=1.0,
        random_state=RANDOM_STATE,
    )

    feature_names = [f"feature_{i + 1}" for i in range(X.shape[1])]
    data = pd.DataFrame(X, columns=feature_names)
    data["target"] = y

    print("Kich thuoc du lieu:", data.shape)
    print("\n5 dong du lieu dau tien:")
    print(data.head())
    print("\nSo luong moi lop:")
    print(data["target"].value_counts().sort_index())

    # X la tap dac trung, y la nhan can du doan.
    X = data.drop(columns=["target"])
    y = data["target"]

    # Chia 75% train va 25% test, giu ty le cac lop bang stratify.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nSo mau Train: {len(X_train)} ({len(X_train) / len(X):.0%})")
    print(f"So mau Test : {len(X_test)} ({len(X_test) / len(X):.0%})")

    # --------------------------------------------------------
    # BAI 2: BASELINE PIPELINE - SCALER + LOGISTIC REGRESSION
    # --------------------------------------------------------
    print("\n[BAI 2] BASELINE MODEL VOI PIPELINE")

    baseline_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    baseline_pipeline.fit(X_train, y_train)
    baseline_predictions = baseline_pipeline.predict(X_test)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    print("Baseline model: StandardScaler + LogisticRegression")
    print(f"Baseline Test Accuracy: {baseline_accuracy:.4f}")

    # --------------------------------------------------------
    # BAI 3: RANDOM FOREST + GRIDSEARCHCV
    # --------------------------------------------------------
    print("\n[BAI 3] TOI UU VA DANH GIA NANG CAO")

    # Thay LogisticRegression bang RandomForestClassifier trong Pipeline.
    # Giữ StandardScaler trong Pipeline theo cấu trúc yêu cầu của đề.
    random_forest_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
    ])

    # Tham so can thu nghiem bang GridSearchCV.
    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_split": [2, 5],
    }

    grid_search = GridSearchCV(
        estimator=random_forest_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )

    print("Dang toi uu tham so bang GridSearchCV...")
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print("\nTham so tot nhat:")
    print(grid_search.best_params_)
    print(f"Best Cross-validation Accuracy: {grid_search.best_score_:.4f}")

    # Danh gia mo hinh tot nhat tren tap Test.
    y_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)

    print(f"\nOptimized Random Forest Test Accuracy: {test_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Ve va luu Confusion Matrix.
    cm = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Class 0", "Class 1"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Optimized Random Forest")
    plt.tight_layout()

    confusion_matrix_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(confusion_matrix_path, dpi=150)
    plt.close()
    print("Da luu Confusion Matrix tai:", confusion_matrix_path)

    # --------------------------------------------------------
    # BAI 4: LUU MO HINH, LOAD LAI VA DU DOAN MAU MOI
    # --------------------------------------------------------
    print("\n[BAI 4] LUU VA NAP LAI MO HINH")

    # Luu toan bo Pipeline da duoc toi uu.
    joblib.dump(best_model, MODEL_PATH)
    print("Da luu mo hinh tai:", MODEL_PATH)

    # Nap lai mo hinh tu file PKL.
    loaded_model = joblib.load(MODEL_PATH)
    print("Nap lai mo hinh thanh cong.")

    # Lay mot mau tu tap Test de minh hoa du doan sau khi load.
    # Trong ung dung thuc te, thay mau nay bang du lieu moi co 10 feature.
    new_sample = X_test.iloc[[0]]
    new_prediction = loaded_model.predict(new_sample)

    print("\nMau du lieu moi (lay tu X_test de minh hoa):")
    print(new_sample)
    print("Nhan du doan:", int(new_prediction[0]))

    if hasattr(loaded_model, "predict_proba"):
        probabilities = loaded_model.predict_proba(new_sample)[0]
        print("Xac suat tung lop:", np.round(probabilities, 4))

    # Luu bang so sanh ket qua de tien theo doi.
    results = pd.DataFrame({
        "Model": ["Baseline Logistic Regression", "Optimized Random Forest"],
        "Test Accuracy": [baseline_accuracy, test_accuracy],
    })
    results_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    results.to_csv(results_path, index=False)

    print("\nBang so sanh mo hinh:")
    print(results.to_string(index=False))
    print("\nDa luu bang so sanh tai:", results_path)

    print("\n" + "=" * 65)
    print("HOAN THANH LAB 8!")
    print("Cac tep ket qua nam trong thu muc:", OUTPUT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
