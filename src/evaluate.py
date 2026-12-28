"""Evaluation metrics, error analysis, and visualization helpers for SMS models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import REPORTS_FIGURES_DIR

CLASS_LABELS = ["Hợp lệ (0)", "Rác / Lừa đảo (1)"]


def get_positive_scores(estimator: Any, X: Any) -> Tuple[np.ndarray, str]:
    """Return continuous positive-class scores and their score type.

    - MultinomialNB / LogisticRegression -> `predict_proba` (probability in [0, 1]).
    - LinearSVC -> `decision_function` (signed margin score, NOT probability).
    """
    if hasattr(estimator, "predict_proba"):
        classes = list(estimator.classes_)
        pos_idx = classes.index(1)
        probs = estimator.predict_proba(X)[:, pos_idx]
        return np.asarray(probs, dtype=float), "probability"

    scores = np.asarray(estimator.decision_function(X), dtype=float)
    if hasattr(estimator, "classes_") and len(estimator.classes_) == 2 and estimator.classes_[1] != 1:
        scores = -scores
    return scores, "decision_score"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> Dict[str, Any]:
    """Compute all 9 required binary classification metrics with pos_label=1."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _infer_category_hint(message: str, message_clean: str) -> str:
    """Assign a lightweight keyword-based context hint for error analysis."""
    text = f"{message} {message_clean}".lower()
    if "otp" in text or "mã xác thực" in text or "ma xac thuc" in text or "mã xác nhận" in text:
        return "OTP / Mã xác thực"
    if any(
        kw in text
        for kw in (
            "số dư",
            "so du",
            "biến động",
            "bien dong",
            "giao dịch",
            "giao dich",
            "chuyển tiền",
            "chuyen tien",
            "chuyển khoản",
            "chuyen khoan",
            "tài khoản",
            "tai khoan",
            "ngân hàng",
            "ngan hang",
            "stk",
            "digibank",
            "vietcombank",
            "bidv",
            "sacombank",
            "tpbank",
            "acb",
            "vpbank",
            "agribank",
        )
    ):
        return "Ngân hàng / Giao dịch / Số dư"
    if any(kw in text for kw in ("[qc]", "(qc)", "từ chối qc", "tu choi qc", "ưu đãi", "uu dai", "khuyến mại", "khuyen mai", "[tb]", "(tb)", "viettel", "vinaphone", "mobifone")):
        return "Quảng cáo / Thông báo hợp lệ"
    if "[url]" in message_clean or "http" in text or "www." in text:
        return "Chứa liên kết"
    return "Khác"


def build_error_analysis_df(
    df_test: pd.DataFrame,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    score_type: str,
) -> pd.DataFrame:
    """Extract all False Positive and False Negative predictions for detailed review."""
    records: List[Dict[str, Any]] = []
    y_true = df_test["label"].to_numpy()
    messages = df_test["message"].astype(str).tolist()
    messages_clean = (
        df_test["message_clean"].astype(str).tolist()
        if "message_clean" in df_test.columns
        else [""] * len(df_test)
    )

    for idx, (true_lbl, pred_lbl, score_val) in enumerate(zip(y_true, y_pred, y_score)):
        if int(true_lbl) == int(pred_lbl):
            continue
        error_type = "False Positive" if int(true_lbl) == 0 and int(pred_lbl) == 1 else "False Negative"
        raw_msg = messages[idx]
        clean_msg = messages_clean[idx]
        records.append(
            {
                "error_type": error_type,
                "row_index": idx,
                "true_label": int(true_lbl),
                "pred_label": int(pred_lbl),
                "score_type": score_type,
                "model_score": round(float(score_val), 6),
                "category_hint": _infer_category_hint(raw_msg, clean_msg),
                "message": raw_msg,
                "message_clean": clean_msg,
            }
        )

    columns = [
        "error_type",
        "row_index",
        "true_label",
        "pred_label",
        "score_type",
        "model_score",
        "category_hint",
        "message",
        "message_clean",
    ]
    out_df = pd.DataFrame(records, columns=columns)
    if not out_df.empty:
        out_df = out_df.sort_values(by=["error_type", "model_score"], ascending=[True, False]).reset_index(drop=True)
    return out_df


def plot_cv_comparison(
    cv_official: pd.DataFrame,
    cv_unseen: pd.DataFrame,
    output_path: Path = REPORTS_FIGURES_DIR / "07_cv_model_comparison.png",
) -> Path:
    """Plot 5-fold CV comparison (F1 class 1, Macro F1, PR-AUC) across all 6 experiments."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=0.95)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True)
    metrics_map = [
        ("f1_1_mean", "f1_1_std", "F1 (Lớp 1)", "#c92a2a"),
        ("macro_f1_mean", "macro_f1_std", "Macro F1", "#1c7ed6"),
        ("pr_auc_mean", "pr_auc_std", "PR-AUC", "#2b8a3e"),
    ]

    for ax, (title, df) in zip(
        axes,
        [
            ("Hướng A: Official CV (train_official.csv)", cv_official),
            ("Hướng B: Unseen CV (train_dedup.csv)", cv_unseen),
        ],
    ):
        ordered = df.sort_values(by=["f1_1_mean", "macro_f1_mean"], ascending=[True, True]).reset_index(drop=True)
        y_pos = np.arange(len(ordered))
        bar_h = 0.25

        for offset_idx, (mean_col, std_col, label, color) in enumerate(metrics_map):
            offset = (offset_idx - 1) * bar_h
            vals = ordered[mean_col].to_numpy()
            errs = ordered[std_col].to_numpy()
            bars = ax.barh(
                y_pos + offset,
                vals,
                height=bar_h,
                xerr=errs,
                capsize=2.5,
                label=label,
                color=color,
                alpha=0.88,
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    min(val + 0.012, 1.03),
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{val:.3f}",
                    va="center",
                    ha="left",
                    fontsize=7.8,
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(ordered["experiment_label"].tolist(), fontsize=9)
        ax.set_xlim(0.45, 1.08)
        ax.set_xlabel("Điểm số (Mean ± Std qua 5 folds)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", frameon=True)

    fig.suptitle(
        "So sánh kết quả StratifiedGroupKFold (5 folds) của 6 thí nghiệm",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix_figure(
    cm_values: Tuple[int, int, int, int],
    title: str,
    subtitle: str,
    output_path: Path,
) -> Path:
    """Plot annotated Confusion Matrix with counts and row-normalized percentages."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans", font_scale=1.0)

    tn, fp, fn, tp = cm_values
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for r in range(2):
        for c in range(2):
            annot[r, c] = f"{cm[r, c]}\n({pct[r, c]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.0,
        linecolor="#dee2e6",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán", fontweight="bold")
    ax.set_ylabel("Nhãn thực tế", fontweight="bold")
    ax.set_title(f"{title}\n{subtitle}", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_precision_recall_curves(
    pr_data_official: List[Dict[str, Any]],
    pr_data_unseen: List[Dict[str, Any]],
    output_path: Path = REPORTS_FIGURES_DIR / "10_precision_recall_curves.png",
) -> Path:
    """Plot Precision-Recall curves for all 6 experiments on Official Test and Unseen Test."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=0.95)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)
    colors = ["#1c7ed6", "#2b8a3e", "#c92a2a", "#e67700", "#7048e8", "#0c8599"]

    for ax, (title, curve_items) in zip(
        axes,
        [
            ("Official Test (597 mẫu)", pr_data_official),
            ("Unseen Test (536 mẫu)", pr_data_unseen),
        ],
    ):
        for idx, item in enumerate(curve_items):
            precision, recall, _ = precision_recall_curve(item["y_true"], item["y_score"])
            ax.plot(
                recall,
                precision,
                label=f"{item['experiment_label']} (PR-AUC={item['pr_auc']:.3f})",
                color=colors[idx % len(colors)],
                linewidth=2.0,
            )
        baseline = float(np.mean(curve_items[0]["y_true"])) if curve_items else 0.0
        ax.axhline(baseline, color="#868e96", linestyle="--", linewidth=1.2, label=f"Baseline ({baseline:.3f})")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.04)
        ax.set_xlabel("Recall (Lớp 1)")
        ax.set_ylabel("Precision (Lớp 1)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Đường cong Precision–Recall của 6 thí nghiệm trên hai tập Test",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
