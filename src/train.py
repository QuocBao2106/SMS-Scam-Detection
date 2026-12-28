"""Training, StratifiedGroupKFold cross-validation, evaluation, and model selection."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_FILES,
    REPORTS_FIGURES_DIR,
    REPORTS_METRICS_DIR,
)
from src.data_loader import compute_sha256
from src.evaluate import (
    build_error_analysis_df,
    compute_classification_metrics,
    get_positive_scores,
    plot_confusion_matrix_figure,
    plot_cv_comparison,
    plot_precision_recall_curves,
)
from src.preprocessing import normalize_for_matching, preprocess_sms

METRIC_KEYS = (
    "accuracy",
    "precision_1",
    "recall_1",
    "f1_1",
    "macro_f1",
    "weighted_f1",
    "pr_auc",
    "roc_auc",
)


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    experiment_label: str
    vectorizer_name: str
    vectorizer_label: str
    classifier_name: str
    classifier_label: str
    build_vectorizer: Callable[[], TfidfVectorizer]
    build_classifier: Callable[[], Any]


def _build_word_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        preprocessor=preprocess_sms,
    )


def _build_char_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        preprocessor=preprocess_sms,
    )


def get_experiment_specs() -> List[ExperimentSpec]:
    """Define the 6 baseline experiments (2 TF-IDF configurations x 3 classifiers)."""
    vectorizers = [
        ("word_tfidf", "Word TF-IDF (1,2)", _build_word_tfidf),
        ("char_tfidf", "Char_wb TF-IDF (3,5)", _build_char_tfidf),
    ]
    classifiers = [
        ("multinomial_nb", "MultinomialNB", lambda: MultinomialNB(alpha=1.0)),
        (
            "logistic_regression",
            "LogisticRegression",
            lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        (
            "linear_svc",
            "LinearSVC",
            lambda: LinearSVC(C=1.0, random_state=RANDOM_STATE),
        ),
    ]

    specs: List[ExperimentSpec] = []
    for vec_name, vec_label, vec_fn in vectorizers:
        for clf_name, clf_label, clf_fn in classifiers:
            specs.append(
                ExperimentSpec(
                    experiment_id=f"{vec_name}__{clf_name}",
                    experiment_label=f"{vec_label} + {clf_label}",
                    vectorizer_name=vec_name,
                    vectorizer_label=vec_label,
                    classifier_name=clf_name,
                    classifier_label=clf_label,
                    build_vectorizer=vec_fn,
                    build_classifier=clf_fn,
                )
            )
    return specs


def build_pipeline(spec: ExperimentSpec) -> Pipeline:
    """Create a fresh unfitted sklearn Pipeline(tfidf -> classifier)."""
    return Pipeline(
        [
            ("tfidf", spec.build_vectorizer()),
            ("clf", spec.build_classifier()),
        ]
    )


def _serialize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    serialized: Dict[str, Any] = {}
    for key, value in params.items():
        if callable(value):
            serialized[key] = f"{value.__module__}.{value.__name__}"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            serialized[key] = value
        elif isinstance(value, tuple):
            serialized[key] = list(value)
        else:
            serialized[key] = str(value)
    return serialized


def run_cv_experiments(
    df_train: pd.DataFrame,
    specs: List[ExperimentSpec],
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run leak-free StratifiedGroupKFold cross-validation using raw `message` input."""
    X = df_train["message"].astype(str)
    y = df_train["label"].to_numpy(dtype=int)
    groups = df_train["message"].map(normalize_for_matching)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(cv.split(X, y, groups))

    # Verify zero group leakage across every fold
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        overlap = set(groups.iloc[tr_idx]) & set(groups.iloc[va_idx])
        if overlap:
            raise AssertionError(f"Group leakage detected in fold {fold_idx}: {len(overlap)} overlapping groups.")
        if len(np.unique(y[va_idx])) < 2:
            raise ValueError(f"Validation fold {fold_idx} does not contain both classes.")

    rows: List[Dict[str, Any]] = []
    for spec in specs:
        fold_metrics: List[Dict[str, Any]] = []
        score_types_seen = set()

        for tr_idx, va_idx in splits:
            pipe = build_pipeline(spec)
            pipe.fit(X.iloc[tr_idx], y[tr_idx])

            y_val = y[va_idx]
            y_pred = pipe.predict(X.iloc[va_idx])
            y_score, score_type = get_positive_scores(pipe, X.iloc[va_idx])
            score_types_seen.add(score_type)

            metrics = compute_classification_metrics(y_val, y_pred, y_score)
            fold_metrics.append(metrics)

        sample_pipe = build_pipeline(spec)
        row: Dict[str, Any] = {
            "experiment_id": spec.experiment_id,
            "experiment_label": spec.experiment_label,
            "vectorizer": spec.vectorizer_name,
            "classifier": spec.classifier_name,
            "score_type": next(iter(score_types_seen)),
            "n_splits": len(splits),
            "train_samples": int(len(df_train)),
            "unique_groups": int(groups.nunique()),
        }
        for key in METRIC_KEYS:
            vals = [m[key] for m in fold_metrics]
            row[f"{key}_mean"] = round(float(np.mean(vals)), 6)
            row[f"{key}_std"] = round(float(np.std(vals, ddof=1)), 6)

        row["oof_tn"] = int(sum(m["tn"] for m in fold_metrics))
        row["oof_fp"] = int(sum(m["fp"] for m in fold_metrics))
        row["oof_fn"] = int(sum(m["fn"] for m in fold_metrics))
        row["oof_tp"] = int(sum(m["tp"] for m in fold_metrics))
        row["tfidf_params"] = json.dumps(
            _serialize_params(sample_pipe.named_steps["tfidf"].get_params()), ensure_ascii=False
        )
        row["classifier_params"] = json.dumps(
            _serialize_params(sample_pipe.named_steps["clf"].get_params()), ensure_ascii=False
        )
        rows.append(row)

    cv_df = pd.DataFrame(rows).sort_values(
        by=["f1_1_mean", "macro_f1_mean", "pr_auc_mean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return cv_df


def select_best_experiment_id(cv_df: pd.DataFrame) -> str:
    """Select best experiment strictly from CV results (F1 class 1, Macro F1, PR-AUC)."""
    ordered = cv_df.sort_values(
        by=["f1_1_mean", "macro_f1_mean", "pr_auc_mean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return str(ordered.loc[0, "experiment_id"])


def evaluate_on_test_split(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    specs: List[ExperimentSpec],
    selected_experiment_id: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]:
    """Fit all 6 pipelines on full df_train and evaluate on df_test (without tuning on test)."""
    X_train = df_train["message"].astype(str)
    y_train = df_train["label"].to_numpy(dtype=int)
    X_test = df_test["message"].astype(str)
    y_test = df_test["label"].to_numpy(dtype=int)

    rows: List[Dict[str, Any]] = []
    pr_curves: List[Dict[str, Any]] = []
    selected_bundle: Dict[str, Any] = {}

    for spec in specs:
        pipe = build_pipeline(spec)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_score, score_type = get_positive_scores(pipe, X_test)
        metrics = compute_classification_metrics(y_test, y_pred, y_score)

        vocab_size = int(len(pipe.named_steps["tfidf"].vocabulary_))
        is_selected = spec.experiment_id == selected_experiment_id

        row = {
            "experiment_id": spec.experiment_id,
            "experiment_label": spec.experiment_label,
            "vectorizer": spec.vectorizer_name,
            "classifier": spec.classifier_name,
            "selected_by_cv": is_selected,
            "score_type": score_type,
            "vocab_size": vocab_size,
            "train_samples": int(len(df_train)),
            "test_samples": int(len(df_test)),
            **{k: round(metrics[k], 6) if isinstance(metrics[k], float) else metrics[k] for k in metrics},
        }
        rows.append(row)

        pr_curves.append(
            {
                "experiment_id": spec.experiment_id,
                "experiment_label": spec.experiment_label,
                "y_true": y_test,
                "y_score": y_score,
                "pr_auc": metrics["pr_auc"],
            }
        )

        if is_selected:
            selected_bundle = {
                "spec": spec,
                "pipeline": pipe,
                "y_pred": y_pred,
                "y_score": y_score,
                "score_type": score_type,
                "metrics": metrics,
                "vocab_size": vocab_size,
            }

    test_df = pd.DataFrame(rows).sort_values(
        by=["f1_1", "macro_f1", "pr_auc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return test_df, selected_bundle, pr_curves


def run_training_pipeline(
    processed_dir: Path = DATA_PROCESSED_DIR,
    raw_dir: Path = DATA_RAW_DIR,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = REPORTS_METRICS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> Dict[str, Any]:
    """Run Phase 4 end-to-end across Official Benchmark and Unseen Test."""
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_hashes_before = {fname: compute_sha256(raw_dir / fname) for fname in RAW_FILES}

    train_official = pd.read_csv(processed_dir / "train_official.csv")
    test_official = pd.read_csv(processed_dir / "test_official.csv")
    train_dedup = pd.read_csv(processed_dir / "train_dedup.csv")
    test_unseen = pd.read_csv(processed_dir / "test_unseen.csv")

    specs = get_experiment_specs()

    # 1. Cross-validation on both directions (model selection strictly from CV)
    cv_official_df = run_cv_experiments(train_official, specs=specs, n_splits=5, random_state=RANDOM_STATE)
    cv_unseen_df = run_cv_experiments(train_dedup, specs=specs, n_splits=5, random_state=RANDOM_STATE)

    best_official_id = select_best_experiment_id(cv_official_df)
    best_unseen_id = select_best_experiment_id(cv_unseen_df)

    # 2. Final evaluation on held-out Test splits
    test_official_df, official_bundle, pr_official = evaluate_on_test_split(
        df_train=train_official,
        df_test=test_official,
        specs=specs,
        selected_experiment_id=best_official_id,
    )
    test_unseen_df, unseen_bundle, pr_unseen = evaluate_on_test_split(
        df_train=train_dedup,
        df_test=test_unseen,
        specs=specs,
        selected_experiment_id=best_unseen_id,
    )

    # 3. Save CSV evaluation tables
    cv_official_df.to_csv(metrics_dir / "cv_results_official.csv", index=False, encoding="utf-8-sig")
    cv_unseen_df.to_csv(metrics_dir / "cv_results_unseen.csv", index=False, encoding="utf-8-sig")
    test_official_df.to_csv(metrics_dir / "test_results_official.csv", index=False, encoding="utf-8-sig")
    test_unseen_df.to_csv(metrics_dir / "test_results_unseen.csv", index=False, encoding="utf-8-sig")

    # 4. Error analysis on Unseen Test for the primary selected model
    error_df = build_error_analysis_df(
        df_test=test_unseen,
        y_pred=unseen_bundle["y_pred"],
        y_score=unseen_bundle["y_score"],
        score_type=unseen_bundle["score_type"],
    )
    error_df.to_csv(metrics_dir / "preprocessing_error_analysis.csv", index=False, encoding="utf-8-sig")

    # 5. Persist models with Joblib (best_model.joblib = Unseen Test winner trained on train_dedup.csv)
    best_model_path = models_dir / "best_model.joblib"
    best_official_path = models_dir / "best_model_official.joblib"
    joblib.dump(unseen_bundle["pipeline"], best_model_path)
    joblib.dump(official_bundle["pipeline"], best_official_path)

    # 6. Generate figures
    plot_cv_comparison(
        cv_official_df,
        cv_unseen_df,
        output_path=figures_dir / "07_cv_model_comparison.png",
    )

    off_m = official_bundle["metrics"]
    plot_confusion_matrix_figure(
        cm_values=(off_m["tn"], off_m["fp"], off_m["fn"], off_m["tp"]),
        title="Confusion Matrix — Official Test (597 mẫu)",
        subtitle=f"Mô hình chọn từ Official CV: {official_bundle['spec'].experiment_label}",
        output_path=figures_dir / "08_confusion_matrix_official.png",
    )

    uns_m = unseen_bundle["metrics"]
    plot_confusion_matrix_figure(
        cm_values=(uns_m["tn"], uns_m["fp"], uns_m["fn"], uns_m["tp"]),
        title="Confusion Matrix — Unseen Test (536 mẫu)",
        subtitle=f"Mô hình chính chọn từ Unseen CV: {unseen_bundle['spec'].experiment_label}",
        output_path=figures_dir / "09_confusion_matrix_unseen.png",
    )

    plot_precision_recall_curves(
        pr_data_official=pr_official,
        pr_data_unseen=pr_unseen,
        output_path=figures_dir / "10_precision_recall_curves.png",
    )

    # 7. Verify raw files unchanged & write metadata.json
    raw_hashes_after = {fname: compute_sha256(raw_dir / fname) for fname in RAW_FILES}
    assert raw_hashes_before == raw_hashes_after, "Raw dataset files were modified unexpectedly!"

    unseen_cv_row = cv_unseen_df[cv_unseen_df["experiment_id"] == best_unseen_id].iloc[0].to_dict()
    official_cv_row = cv_official_df[cv_official_df["experiment_id"] == best_official_id].iloc[0].to_dict()

    metadata = {
        "project_name": "Vietnamese SMS Scam Detection Using Machine Learning",
        "random_state": RANDOM_STATE,
        "cv_strategy": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "cv_grouping_function": "src.preprocessing.normalize_for_matching",
        "label_mapping": {
            "0": "Tin nhắn hợp lệ",
            "1": "Tin nhắn rác hoặc có dấu hiệu lừa đảo",
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
        },
        "primary_model": {
            "artifact_path": "models/best_model.joblib",
            "selection_direction": "Unseen Test",
            "trained_on": "data/processed/train_dedup.csv",
            "train_samples": int(len(train_dedup)),
            "evaluated_on": "data/processed/test_unseen.csv",
            "test_samples": int(len(test_unseen)),
            "experiment_id": unseen_bundle["spec"].experiment_id,
            "experiment_label": unseen_bundle["spec"].experiment_label,
            "vectorizer": unseen_bundle["spec"].vectorizer_name,
            "classifier": unseen_bundle["spec"].classifier_name,
            "score_type": unseen_bundle["score_type"],
            "score_note": (
                "LinearSVC outputs signed decision_function margin scores, not calibrated probabilities."
                if unseen_bundle["score_type"] == "decision_score"
                else "Model outputs class probabilities via predict_proba."
            ),
            "vocab_size": unseen_bundle["vocab_size"],
            "tfidf_params": _serialize_params(unseen_bundle["pipeline"].named_steps["tfidf"].get_params()),
            "classifier_params": _serialize_params(unseen_bundle["pipeline"].named_steps["clf"].get_params()),
            "cv_metrics": {k: unseen_cv_row[k] for k in unseen_cv_row if k.endswith(("_mean", "_std"))},
            "test_metrics": unseen_bundle["metrics"],
            "error_counts": {
                "false_positives": int((error_df["error_type"] == "False Positive").sum()),
                "false_negatives": int((error_df["error_type"] == "False Negative").sum()),
                "total_errors": int(len(error_df)),
            },
        },
        "official_benchmark_model": {
            "artifact_path": "models/best_model_official.joblib",
            "selection_direction": "Official Benchmark",
            "trained_on": "data/processed/train_official.csv",
            "train_samples": int(len(train_official)),
            "evaluated_on": "data/processed/test_official.csv",
            "test_samples": int(len(test_official)),
            "experiment_id": official_bundle["spec"].experiment_id,
            "experiment_label": official_bundle["spec"].experiment_label,
            "vectorizer": official_bundle["spec"].vectorizer_name,
            "classifier": official_bundle["spec"].classifier_name,
            "score_type": official_bundle["score_type"],
            "vocab_size": official_bundle["vocab_size"],
            "tfidf_params": _serialize_params(official_bundle["pipeline"].named_steps["tfidf"].get_params()),
            "classifier_params": _serialize_params(official_bundle["pipeline"].named_steps["clf"].get_params()),
            "cv_metrics": {k: official_cv_row[k] for k in official_cv_row if k.endswith(("_mean", "_std"))},
            "test_metrics": official_bundle["metrics"],
        },
        "raw_files_sha256": raw_hashes_after,
    }
    (models_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[OK] Official CV best: {best_official_id}")
    print(f"[OK] Unseen CV best  : {best_unseen_id}")
    print(f"[OK] Saved models & metadata to {models_dir}")
    print(f"[OK] Saved metrics & error analysis to {metrics_dir}")
    print(f"[OK] Saved figures to {figures_dir}")
    return metadata


if __name__ == "__main__":
    run_training_pipeline()
