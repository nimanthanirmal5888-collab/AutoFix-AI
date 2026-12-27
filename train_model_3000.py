"""Train AutoFix AI's expanded symptom classifier safely.

This version uses group-aware splits so paraphrases from one example_group do
not appear on both sides of evaluation. It compares word-only and combined
word/character TF-IDF models, and saves candidate artifacts under NEW names.
It does not overwrite the currently active Flask model.

Run from the AutoFix-AI project root:
    python train_model_3000.py
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "vehicle_problems.csv"
MODEL_DIR = PROJECT_DIR / "model"
MODEL_OUTPUT_PATH = MODEL_DIR / "vehicle_model_3000_candidate.pkl"
FEATURE_OUTPUT_PATH = MODEL_DIR / "tfidf_vectorizer_3000_candidate.pkl"
REPORT_OUTPUT_PATH = MODEL_DIR / "training_report_3000.json"

RANDOM_STATE = 42
N_SPLITS = 5
REQUIRED_COLUMNS = {"symptom_text", "problem_category", "transmission_type"}


def clean_text(value: object) -> str:
    text = str(value).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_model_input(symptom: object, transmission: object) -> str:
    """Build the exact text representation that Flask must also use at inference."""
    symptom_text = str(symptom).strip()
    transmission_text = str(transmission).strip()
    if not transmission_text or transmission_text.lower() in {"nan", "none"}:
        transmission_text = "Not specified"
    allowed = {"manual": "Manual", "automatic": "Automatic",
               "not specified": "Not specified"}
    transmission_text = allowed.get(transmission_text.lower(), "Not specified")
    return clean_text(f"Transmission {transmission_text}. Symptom {symptom_text}")


def load_and_validate_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place vehicle_problems.csv inside the project's dataset folder."
        )

    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = data.copy()
    data["symptom_text"] = data["symptom_text"].fillna("").astype(str).str.strip()
    data["problem_category"] = data["problem_category"].fillna("").astype(str).str.strip()
    data["transmission_type"] = (
        data["transmission_type"].fillna("Not specified").astype(str).str.strip()
    )
    valid_transmissions = {"Manual", "Automatic", "Not specified"}
    data.loc[~data["transmission_type"].isin(valid_transmissions),
             "transmission_type"] = "Not specified"
    data = data[
        (data["symptom_text"] != "") & (data["problem_category"] != "")
    ].copy()
    data["model_input"] = data.apply(
        lambda row: build_model_input(row["symptom_text"], row["transmission_type"]),
        axis=1,
    )
    data = data[data["model_input"] != ""].copy()

    original_count = len(data)
    data = data.drop_duplicates(
        subset=["model_input", "problem_category"]
    ).reset_index(drop=True)
    removed_duplicates = original_count - len(data)

    if "example_group" in data.columns:
        group_ids = data["example_group"].fillna("").astype(str).str.strip()
        blank_mask = group_ids.eq("")
        group_ids.loc[blank_mask] = [
            f"ungrouped_row_{row_id}" for row_id in data.index[blank_mask]
        ]
        data["_group"] = group_ids
    else:
        print(
            "WARNING: example_group is missing. Evaluation can only group "
            "exact symptom duplicates, not paraphrases."
        )
        data["_group"] = data["cleaned_symptoms"]

    labels_per_group = data.groupby("_group")["problem_category"].nunique()
    inconsistent = labels_per_group[labels_per_group > 1]
    if not inconsistent.empty:
        raise ValueError(
            "Each example_group must have one category. Conflicting groups: "
            f"{inconsistent.index.tolist()[:10]}"
        )

    groups_per_class = data.groupby("problem_category")["_group"].nunique()
    too_small = groups_per_class[groups_per_class < N_SPLITS]
    if not too_small.empty:
        raise ValueError(
            f"Each category needs at least {N_SPLITS} separate groups. "
            f"Insufficient groups: {too_small.to_dict()}"
        )

    print("Dataset:", path)
    print("Usable records:", len(data))
    print("Duplicate symptom/category rows removed:", removed_duplicates)
    print("Unique example groups:", data["_group"].nunique())
    print("Categories:", data["problem_category"].nunique())
    print("\\nRecords by transmission type:")
    print(data["transmission_type"].value_counts(dropna=False).to_string())
    print("\nRecords per category:")
    print(data["problem_category"].value_counts().sort_index().to_string())
    if "data_origin" in data.columns:
        print("\nData origin:")
        print(data["data_origin"].value_counts(dropna=False).to_string())
    return data


def make_word_features() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 3),
        min_df=1,
        sublinear_tf=True,
    )


def make_combined_features() -> FeatureUnion:
    """Combine word patterns with character patterns for spelling variation."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "character_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    max_features=10000,
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def make_features_for_model(model_name: str):
    if model_name.startswith("Word + Character TF-IDF"):
        return make_combined_features()
    return make_word_features()


def is_svm_model(model_name: str) -> bool:
    return "Linear SVM" in model_name


def grouped_splits(X, y, groups):
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return list(splitter.split(X, y, groups))


def calibrate_svm(X_features, y, groups):
    # Calibration folds are also group-aware; the model still exposes the
    # predict_proba() interface expected by the Flask application.
    calibration_cv = grouped_splits(X_features, y, groups)
    base_svm = LinearSVC(
        C=0.3,
        class_weight="balanced",
        max_iter=15000,
        random_state=RANDOM_STATE,
    )
    signature = inspect.signature(CalibratedClassifierCV)
    estimator_arg = (
        {"estimator": base_svm}
        if "estimator" in signature.parameters
        else {"base_estimator": base_svm}
    )
    calibrator = CalibratedClassifierCV(
        **estimator_arg,
        method="sigmoid",
        cv=calibration_cv,
        n_jobs=-1,
    )
    calibrator.fit(X_features, y)
    return calibrator


def main() -> int:
    data = load_and_validate_dataset(DATASET_PATH)
    X = data["model_input"].reset_index(drop=True)
    y = data["problem_category"].reset_index(drop=True)
    groups = data["_group"].reset_index(drop=True)

    # First grouped fold is reserved as a final holdout set.
    holdout_splits = grouped_splits(X, y, groups)
    train_ids, test_ids = holdout_splits[0]
    X_train, X_test = X.iloc[train_ids].reset_index(drop=True), X.iloc[test_ids].reset_index(drop=True)
    y_train, y_test = y.iloc[train_ids].reset_index(drop=True), y.iloc[test_ids].reset_index(drop=True)
    g_train = groups.iloc[train_ids].reset_index(drop=True)
    g_test = groups.iloc[test_ids].reset_index(drop=True)

    group_overlap = set(g_train).intersection(set(g_test))
    if group_overlap:
        raise RuntimeError(f"Group leakage found: {list(group_overlap)[:5]}")

    print("\nGROUP-AWARE HOLDOUT")
    print("Training records:", len(X_train), "| groups:", g_train.nunique())
    print("Testing records:", len(X_test), "| groups:", g_test.nunique())
    print("Group overlap:", len(group_overlap))

    cv_splits = grouped_splits(X_train, y_train, g_train)
    candidates = {
        "Word TF-IDF + Logistic Regression": Pipeline(
            [("features", make_word_features()),
             ("classifier", LogisticRegression(
                 C=1.0, class_weight="balanced", max_iter=5000,
                 random_state=RANDOM_STATE))]
        ),
        "Word TF-IDF + Linear SVM": Pipeline(
            [("features", make_word_features()),
             ("classifier", LinearSVC(
                 C=0.3, class_weight="balanced", max_iter=15000,
                 random_state=RANDOM_STATE))]
        ),
        "Word + Character TF-IDF + Logistic Regression": Pipeline(
            [("features", make_combined_features()),
             ("classifier", LogisticRegression(
                 C=0.3, class_weight="balanced", max_iter=5000,
                 random_state=RANDOM_STATE))]
        ),
        "Word + Character TF-IDF + Linear SVM": Pipeline(
            [("features", make_combined_features()),
             ("classifier", LinearSVC(
                 C=0.3, class_weight="balanced", max_iter=15000,
                 random_state=RANDOM_STATE))]
        ),
        "Word TF-IDF + Multinomial Naive Bayes": Pipeline(
            [("features", make_word_features()),
             ("classifier", MultinomialNB(alpha=0.5))]
        ),
    }

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(
            precision_score, average="macro", zero_division=0
        ),
        "recall_macro": make_scorer(
            recall_score, average="macro", zero_division=0
        ),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }

    comparison = {}
    print("\nGROUPED CROSS-VALIDATION MODEL COMPARISON")
    print("=========================================")
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )
        comparison[name] = {
            metric: float(scores[f"test_{metric}"].mean())
            for metric in scoring
        }
        print(f"\n{name}")
        print("  Accuracy:", round(comparison[name]["accuracy"] * 100, 2), "%")
        print("  Macro precision:", round(comparison[name]["precision_macro"], 3))
        print("  Macro recall:", round(comparison[name]["recall_macro"], 3))
        print("  Macro F1:", round(comparison[name]["f1_macro"], 3))

    selected_name = max(
        comparison,
        key=lambda name: (
            comparison[name]["f1_macro"], comparison[name]["accuracy"]
        ),
    )
    print("\nSelected model:", selected_name)

    # For a fair holdout result, fit the selected feature extractor on
    # training only. Any selected Linear SVM is calibrated with grouped folds
    # so the resulting model exposes predict_proba() for Flask.
    if is_svm_model(selected_name):
        holdout_features = make_features_for_model(selected_name)
        X_train_features = holdout_features.fit_transform(X_train)
        X_test_features = holdout_features.transform(X_test)
        holdout_model = calibrate_svm(X_train_features, y_train, g_train)
    else:
        holdout_pipeline = candidates[selected_name]
        holdout_pipeline.fit(X_train, y_train)
        holdout_features = holdout_pipeline.named_steps["features"]
        holdout_model = holdout_pipeline.named_steps["classifier"]
        X_test_features = holdout_features.transform(X_test)

    predictions = holdout_model.predict(X_test_features)
    holdout_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }
    print("\nFINAL GROUP-AWARE HOLDOUT RESULTS")
    print("=================================")
    print("Accuracy:", round(holdout_metrics["accuracy"] * 100, 2), "%")
    print("Macro precision:", round(holdout_metrics["precision_macro"], 3))
    print("Macro recall:", round(holdout_metrics["recall_macro"], 3))
    print("Macro F1:", round(holdout_metrics["f1_macro"], 3))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    test_transmission = data.iloc[test_ids]["transmission_type"].reset_index(drop=True)
    automatic_mask = test_transmission.eq("Automatic")
    automatic_metrics = None
    if automatic_mask.any():
        automatic_metrics = {
            "records": int(automatic_mask.sum()),
            "accuracy": float(accuracy_score(
                y_test[automatic_mask], predictions[automatic_mask]
            )),
            "macro_f1": float(f1_score(
                y_test[automatic_mask], predictions[automatic_mask],
                average="macro", zero_division=0
            )),
            "classification_report": classification_report(
                y_test[automatic_mask], predictions[automatic_mask],
                output_dict=True, zero_division=0
            ),
        }
        print("\\nAUTOMATIC-ONLY HOLDOUT RESULTS")
        print("Records:", automatic_metrics["records"])
        print("Accuracy:", round(automatic_metrics["accuracy"] * 100, 2), "%")
        print("Macro F1:", round(automatic_metrics["macro_f1"], 3))
    else:
        print("\\nNo Automatic records landed in the holdout fold; "
              "automatic-only metrics are unavailable.")

    # Refit the selected model on all data only after evaluation. Save as
    # candidate artifacts, leaving the application's current model untouched.
    if is_svm_model(selected_name):
        final_features = make_features_for_model(selected_name)
        X_all_features = final_features.fit_transform(X)
        final_model = calibrate_svm(X_all_features, y, groups)
    else:
        final_pipeline = candidates[selected_name]
        final_pipeline.fit(X, y)
        final_features = final_pipeline.named_steps["features"]
        final_model = final_pipeline.named_steps["classifier"]

    if not hasattr(final_model, "predict_proba"):
        raise RuntimeError(
            "Selected model does not support predict_proba(); candidate not saved."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_OUTPUT_PATH)
    joblib.dump(final_features, FEATURE_OUTPUT_PATH)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(DATASET_PATH),
        "records_used": int(len(data)),
        "transmission_counts": {
            str(k): int(v) for k, v in data["transmission_type"].value_counts().items()
        },
        "categories": sorted(y.unique().tolist()),
        "category_counts": {
            str(k): int(v) for k, v in y.value_counts().sort_index().items()
        },
        "unique_example_groups": int(groups.nunique()),
        "evaluation": "StratifiedGroupKFold; paraphrase groups are kept together",
        "holdout_training_records": int(len(X_train)),
        "holdout_testing_records": int(len(X_test)),
        "holdout_training_groups": int(g_train.nunique()),
        "holdout_testing_groups": int(g_test.nunique()),
        "holdout_group_overlap": int(len(group_overlap)),
        "grouped_cv_comparison": comparison,
        "selected_model": selected_name,
        "holdout_metrics": holdout_metrics,
        "automatic_only_holdout_metrics": automatic_metrics,
        "model_input_fields": ["transmission_type", "symptom_text"],
        "saved_model": str(MODEL_OUTPUT_PATH),
        "saved_feature_extractor": str(FEATURE_OUTPUT_PATH),
        "supports_predict_proba": True,
        "data_limitations": (
            "The additional Automatic records are synthetic curated scenarios, not verified workshop cases. The example_group values on generated Automatic records are unique per row, so near-duplicate template wording may still occur across folds. These "
            "metrics measure performance on this dataset and do not establish "
            "real-world workshop diagnosis accuracy."
        ),
    }
    REPORT_OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nCANDIDATE FILES SAVED")
    print("Model:", MODEL_OUTPUT_PATH)
    print("Feature extractor:", FEATURE_OUTPUT_PATH)
    print("Report:", REPORT_OUTPUT_PATH)
    print("Current active Flask model files were NOT overwritten.")
    print("Candidate supports predict_proba().")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nTRAINING FAILED: {exc}", file=sys.stderr)
        raise
