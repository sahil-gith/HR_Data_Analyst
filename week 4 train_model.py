"""Week 4 HR Metrics & Predictive Analytics: employee attrition prototype.

Run from this folder with: python train_model.py
The target label is a historical attrition flag. This is an educational
classification exercise, not a validated production retention system.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "HR_Week3_Anonymized_Employee_Data.csv"
ARTIFACTS = ROOT / "artifacts"
CHARTS = ROOT / "reports" / "figures"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)

TARGET = "Attrition_Flag"
FEATURES = [
    "Department",
    "Job_Role",
    "Employment_Type",
    "Annual_Salary_INR",
    "Performance_Rating",
    "Attendance_Percentage",
    "Training_Hours",
    "Promotion_Last_5_Years",
    "Tenure_Years",
]
CAT_FEATURES = ["Department", "Job_Role", "Employment_Type", "Promotion_Last_5_Years"]
NUM_FEATURES = [c for c in FEATURES if c not in CAT_FEATURES]
RANDOM_STATE = 42
TEST_SIZE = 0.20
DEFAULT_THRESHOLD = 0.50


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUM_FEATURES),
            ("categorical", categorical_pipeline, CAT_FEATURES),
        ],
        remainder="drop",
    )


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def style_axis(ax: plt.Axes, title: str, xlabel: str | None = None, ylabel: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=12, color="#172B4D")
    if xlabel:
        ax.set_xlabel(xlabel, color="#42526E")
    if ylabel:
        ax.set_ylabel(ylabel, color="#42526E")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linestyle="--")
    ax.set_axisbelow(True)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = set(FEATURES + [TARGET, "Attrition_Status"])
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    # Keep only rows with a valid binary target; never include target duplicates
    # or protected/demographic fields in the feature matrix.
    df = df.loc[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    if y.nunique() != 2 or y.value_counts().min() < 10:
        raise ValueError("The target needs two classes and at least 10 rows in each class.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Logistic Regression: interpretable baseline with one-hot categorical inputs.
    logistic_pipeline = Pipeline(
        [
            ("preprocess", make_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=5000, solver="liblinear")),
        ]
    )
    logistic_grid = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid={"model__C": [0.001, 0.01, 0.1, 1, 10, 100]},
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    logistic_grid.fit(X_train, y_train)
    logistic_model = logistic_grid.best_estimator_

    # Random Forest comparator. It is not assumed to be better merely because
    # it is more complex; it is evaluated with the same split and CV strategy.
    forest_pipeline = Pipeline(
        [
            ("preprocess", make_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            ),
        ]
    )
    forest_grid = GridSearchCV(
        estimator=forest_pipeline,
        param_grid={
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 3, 5],
            "model__min_samples_leaf": [2, 4, 6],
            "model__max_features": ["sqrt", 0.8],
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    forest_grid.fit(X_train, y_train)
    forest_model = forest_grid.best_estimator_

    # Prior-only baseline: shows what happens when the model has no ranking signal.
    dummy_model = DummyClassifier(strategy="prior")
    dummy_model.fit(X_train, y_train)

    candidates = {
        "Logistic Regression": (logistic_model, logistic_grid.best_params_),
        "Random Forest": (forest_model, forest_grid.best_params_),
        "Dummy Prior Baseline": (dummy_model, {}),
    }

    model_comparison: dict[str, dict[str, Any]] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    for name, (model, params) in candidates.items():
        cv_result = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "average_precision": "average_precision",
                "balanced_accuracy": "balanced_accuracy",
            },
            n_jobs=-1,
            error_score="raise",
        )
        probabilities = model.predict_proba(X_test)[:, 1]
        test_probabilities[name] = probabilities
        predicted = (probabilities >= DEFAULT_THRESHOLD).astype(int)
        model_comparison[name] = {
            "best_parameters": params,
            "cv_roc_auc_mean": float(np.mean(cv_result["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(cv_result["test_roc_auc"], ddof=1)),
            "cv_average_precision_mean": float(np.mean(cv_result["test_average_precision"])),
            "cv_average_precision_std": float(np.std(cv_result["test_average_precision"], ddof=1)),
            "cv_balanced_accuracy_mean": float(np.mean(cv_result["test_balanced_accuracy"])),
            "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
            "test_average_precision": float(average_precision_score(y_test, probabilities)),
            "test_accuracy_at_0_5": float(accuracy_score(y_test, predicted)),
            "test_balanced_accuracy_at_0_5": float(balanced_accuracy_score(y_test, predicted)),
            "test_precision_at_0_5": float(precision_score(y_test, predicted, zero_division=0)),
            "test_recall_at_0_5": float(recall_score(y_test, predicted, zero_division=0)),
            "test_f1_at_0_5": float(f1_score(y_test, predicted, zero_division=0)),
            "test_confusion_matrix_at_0_5": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        }

    # Selection uses training-set cross-validation average precision only.
    # The held-out test set is not used to select the model or its parameters.
    selected_name = max(
        ["Logistic Regression", "Random Forest"],
        key=lambda name: model_comparison[name]["cv_average_precision_mean"],
    )
    selected_model = candidates[selected_name][0]
    selected_probabilities = test_probabilities[selected_name]
    selected_predictions = (selected_probabilities >= DEFAULT_THRESHOLD).astype(int)
    selected_metrics = model_comparison[selected_name]

    # Descriptive data quality and profile summaries.
    target_counts = y.value_counts().sort_index()
    missing_values = df[FEATURES + [TARGET]].isna().sum().to_dict()
    data_profile = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells_in_model_columns_and_target": int(df[FEATURES + [TARGET]].isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_no_count": int((y == 0).sum()),
        "target_yes_count": int((y == 1).sum()),
        "target_attrition_rate": float(y.mean()),
        "target_prevalence_in_test": float(y_test.mean()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_attrition_count": int(y_train.sum()),
        "test_attrition_count": int(y_test.sum()),
        "missing_values_by_field": {k: int(v) for k, v in missing_values.items()},
        "feature_columns": FEATURES,
        "excluded_columns": [
            "Age", "Gender", "Location", "Hire_Date", "Attrition_Status", "Attrition_Flag (target)"
        ],
    }
    group_summaries: dict[str, list[dict[str, Any]]] = {}
    for col in ["Department", "Employment_Type", "Promotion_Last_5_Years", "Performance_Rating"]:
        summary = (
            df.groupby(col, dropna=False)[TARGET]
            .agg(records="count", attrition_cases="sum", attrition_rate="mean")
            .reset_index()
            .sort_values("attrition_rate", ascending=False)
        )
        group_summaries[col] = summary.to_dict(orient="records")
        summary.to_csv(ARTIFACTS / f"attrition_by_{col.lower()}.csv", index=False)

    # Main evaluation charts (held-out test set, threshold 0.50 unless noted).
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    navy, teal, amber, grey = "#17365D", "#168C8C", "#D9982E", "#6B778C"

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    bars = ax.bar(["Stayed (0)", "Attrition (1)"], [int((y == 0).sum()), int((y == 1).sum())], color=[navy, amber], width=0.55)
    style_axis(ax, "Target distribution", "Observed outcome", "Employee records")
    ax.set_ylim(0, max(target_counts.values) * 1.22)
    for bar, value in zip(bars, [int((y == 0).sum()), int((y == 1).sum())]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, f"{value} ({value / len(df):.1%})", ha="center", color=navy, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS / "01_target_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    department_summary = (
        df.groupby("Department")[TARGET]
        .agg(records="count", attrition_rate="mean")
        .sort_values("attrition_rate")
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(department_summary.index, department_summary["attrition_rate"] * 100, color=teal)
    style_axis(ax, "Observed attrition rate by department", "Observed attrition rate (%)", "Department")
    for i, value in enumerate(department_summary["attrition_rate"] * 100):
        ax.text(value + 0.4, i, f"{value:.1f}%", va="center", fontsize=8, color=navy)
    ax.set_xlim(0, max(40, float((department_summary["attrition_rate"] * 100).max() + 8)))
    fig.tight_layout()
    fig.savefig(CHARTS / "02_department_attrition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for name, color in [("Logistic Regression", teal), ("Random Forest", amber), ("Dummy Prior Baseline", grey)]:
        prob = test_probabilities[name]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_value = model_comparison[name]["test_roc_auc"]
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_value:.3f})", color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#AAB2BD", lw=1.2, label="No-discrimination reference")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style_axis(ax, "ROC curves - held-out test set", "False positive rate", "True positive rate")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS / "03_roc_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for name, color in [("Logistic Regression", teal), ("Random Forest", amber), ("Dummy Prior Baseline", grey)]:
        prob = test_probabilities[name]
        precision, recall, _ = precision_recall_curve(y_test, prob)
        ap_value = model_comparison[name]["test_average_precision"]
        ax.plot(recall, precision, lw=2, label=f"{name} (AP = {ap_value:.3f})", color=color)
    prevalence = float(y_test.mean())
    ax.axhline(prevalence, linestyle="--", color="#AAB2BD", lw=1.2, label=f"Test prevalence = {prevalence:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style_axis(ax, "Precision-recall curves - held-out test set", "Recall", "Precision")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_precision_recall.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    cm = confusion_matrix(y_test, selected_predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted attrition"])
    ax.set_yticks([0, 1], ["Actual stay", "Actual attrition"])
    ax.set_title(f"Confusion matrix - {selected_name} (threshold = {DEFAULT_THRESHOLD:.2f})", loc="left", fontsize=12, fontweight="bold", color="#172B4D", pad=12)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, fontweight="bold", color="#172B4D")
    ax.set_xlabel("Predicted class", color="#42526E")
    ax.set_ylabel("Actual class", color="#42526E")
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    fig.savefig(CHARTS / "05_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Model probability distribution is a useful diagnostic for a small sample.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    stayed_probs = selected_probabilities[y_test.to_numpy() == 0]
    left_probs = selected_probabilities[y_test.to_numpy() == 1]
    bins = np.linspace(0, max(0.5, float(selected_probabilities.max()) + 0.02), 16)
    ax.hist(stayed_probs, bins=bins, alpha=0.75, label="Actual stay", color=navy)
    ax.hist(left_probs, bins=bins, alpha=0.70, label="Actual attrition", color=amber)
    ax.axvline(DEFAULT_THRESHOLD, linestyle="--", lw=1.5, color=teal, label="0.50 display threshold")
    style_axis(ax, "Predicted score distributions on test set", "Model score (not calibrated risk)", "Employees")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(CHARTS / "06_score_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Save the selected model and reproducibility metadata.
    joblib.dump(selected_model, ARTIFACTS / "attrition_model.joblib")
    selected_prediction_report = classification_report(
        y_test,
        selected_predictions,
        target_names=["Stay (0)", "Attrition (1)"],
        output_dict=True,
        zero_division=0,
    )
    output = {
        "project": "Week 4 - HR Metrics & Predictive Analytics",
        "target": TARGET,
        "positive_class": 1,
        "positive_class_meaning": "Attrition = Yes",
        "selected_model": selected_name,
        "selected_model_parameters": candidates[selected_name][1],
        "selection_metric": "5-fold stratified cross-validation average precision on training set",
        "decision_threshold_for_reported_classification_metrics": DEFAULT_THRESHOLD,
        "threshold_note": "0.50 is a conventional display threshold, not an optimized or approved HR decision cutoff.",
        "data_profile": data_profile,
        "model_comparison": model_comparison,
        "selected_model_test_classification_report": selected_prediction_report,
        "group_summaries": group_summaries,
        "software": {
            "python": "3.x",
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "caveats": [
            "The target is a historical cross-sectional attrition flag; a prospective prediction horizon is not defined.",
            "The dataset contains only 296 rows and 48 positive outcomes.",
            "The held-out test result does not demonstrate useful discrimination.",
            "Scores are not calibrated probabilities of future resignation.",
            "Do not use this prototype for hiring, firing, promotion, compensation, discipline, or employee-level interventions.",
        ],
    }
    save_json(ARTIFACTS / "model_metrics.json", output)
    pd.DataFrame(
        {
            "actual_attrition_flag": y_test.to_numpy(),
            "predicted_attrition_score": selected_probabilities,
            "predicted_flag_at_0_50": selected_predictions,
        }
    ).to_csv(ARTIFACTS / "heldout_test_predictions.csv", index=False)

    print("Training completed")
    print("Rows:", len(df), "| Attrition cases:", int(y.sum()), "| Rate:", f"{y.mean():.2%}")
    print("Selected model:", selected_name, "| Params:", candidates[selected_name][1])
    for name, metrics in model_comparison.items():
        print(
            name,
            "CV AP:", round(metrics["cv_average_precision_mean"], 3),
            "CV ROC-AUC:", round(metrics["cv_roc_auc_mean"], 3),
            "Test AP:", round(metrics["test_average_precision"], 3),
            "Test ROC-AUC:", round(metrics["test_roc_auc"], 3),
            "Test F1@0.5:", round(metrics["test_f1_at_0_5"], 3),
        )
    print("Saved model, metrics, predictions, and six charts under:", ROOT)


if __name__ == "__main__":
    main()
