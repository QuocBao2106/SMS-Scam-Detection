"""Exploratory data analysis and data quality auditing for raw Vietnamese SMS datasets."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DATA_RAW_DIR,
    RAW_FILES,
    REPORTS_FIGURES_DIR,
    REPORTS_METRICS_DIR,
)
from src.data_loader import compute_sha256, load_raw_csv

TEXT_COL = "message"
LABEL_COL = "label"
LABEL_NAMES = {0: "Hợp lệ (0)", 1: "Rác / Lừa đảo (1)"}
BRACKET_TAG_RE = re.compile(r"\[[A-Z0-9_]+\]")
WORD_TOKEN_RE = re.compile(r"\[[A-Z0-9_]+\]|[^\W_]+", flags=re.UNICODE)


def normalize_for_audit(text: Any) -> str:
    """Normalize text with Unicode NFC, lowercasing, and collapsed whitespace for auditing."""
    if pd.isna(text):
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _label_str_key(val: Any) -> str:
    if pd.isna(val):
        return "<NA>"
    return str(val).strip()


def _compute_length_metrics(series: pd.Series) -> Dict[str, float]:
    arr = series.to_numpy(dtype=float)
    if len(arr) == 0:
        return {
            "count": 0,
            "min": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "std": 0.0,
        }
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": round(float(np.mean(arr)), 2),
        "p75": float(np.percentile(arr, 75)),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": float(np.max(arr)),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
    }


def _duplicate_stats(df: pd.DataFrame, col: str) -> Dict[str, int]:
    """Compute exact or normalized duplicate metrics on a given text column."""
    non_empty = df[df[col].notna() & (df[col].astype(str) != "")][col].astype(str)
    extra_duplicates = int(non_empty.duplicated(keep="first").sum())
    counts = non_empty.value_counts()
    repeated = counts[counts > 1]
    return {
        "extra_duplicate_rows": extra_duplicates,
        "unique_texts_with_duplicates": int(len(repeated)),
        "total_rows_in_duplicate_groups": int(repeated.sum()),
    }


def _find_internal_conflicts(
    df: pd.DataFrame,
    dataset_name: str,
    key_col: str,
    match_type: str,
) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """Find texts within a single dataset that appear with multiple distinct labels."""
    valid = df[df[key_col].notna() & (df[key_col].astype(str) != "")].copy()
    valid["_label_key"] = valid[LABEL_COL].map(_label_str_key)

    grouped = valid.groupby(key_col, sort=False)
    records: List[Dict[str, Any]] = []
    affected_rows = 0

    for text_key, group in grouped:
        unique_labels = sorted(group["_label_key"].unique().tolist())
        if len(unique_labels) > 1:
            label_counts = group["_label_key"].value_counts().to_dict()
            affected_rows += int(len(group))
            records.append(
                {
                    "scope": dataset_name,
                    "match_type": match_type,
                    "normalized_or_raw_text": text_key,
                    "distinct_labels": ", ".join(unique_labels),
                    "label_counts": json.dumps(label_counts, ensure_ascii=False),
                    "total_occurrences": int(len(group)),
                    "sample_raw_text": str(group[TEXT_COL].iloc[0]),
                }
            )

    summary = {
        "conflicting_unique_texts": len(records),
        "conflicting_total_rows": affected_rows,
    }
    return summary, records


def audit_single_dataset(filename: str, raw_dir: Path = DATA_RAW_DIR) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Run checks 1-5, 7 (internal), and 8 on a single raw CSV file without modifying it."""
    file_path = raw_dir / filename
    df = load_raw_csv(filename, raw_dir=raw_dir)
    size_bytes = file_path.stat().st_size
    sha256 = compute_sha256(file_path)

    # Working copy in memory only
    work = df.copy()
    work["_raw_text_str"] = work[TEXT_COL].fillna("").astype(str)
    work["_norm_text"] = work[TEXT_COL].map(normalize_for_audit)
    work["_char_len"] = work["_raw_text_str"].str.len()
    work["_word_len"] = work["_raw_text_str"].apply(lambda x: len(x.split()))

    # 2. Schema and dtypes
    dtypes_map = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # 3. Label distribution (both raw and stripped string form)
    label_counts_raw = df[LABEL_COL].value_counts(dropna=False).to_dict()
    total_rows = int(len(df))
    label_distribution = {}
    for k, v in label_counts_raw.items():
        key = "<NA>" if pd.isna(k) else str(k)
        label_distribution[key] = {
            "count": int(v),
            "percentage": round(float(v) / total_rows * 100.0, 2) if total_rows else 0.0,
        }
    stripped_unique_labels = sorted(df[LABEL_COL].map(_label_str_key).unique().tolist())

    # 4. Missing values & blank messages
    missing_per_column = {col: int(df[col].isna().sum()) for col in df.columns}
    blank_messages = int(
        (df[TEXT_COL].notna() & (df[TEXT_COL].astype(str).str.strip() == "")).sum()
    )
    missing_or_blank_messages = int(missing_per_column[TEXT_COL] + blank_messages)

    # 5. Internal duplicates (exact raw & normalized)
    exact_dup = _duplicate_stats(work.assign(_exact=work[TEXT_COL]), "_exact")
    norm_dup = _duplicate_stats(work, "_norm_text")

    # 7. Internal conflicting labels
    conflict_raw_summary, conflict_raw_records = _find_internal_conflicts(
        work.assign(_exact=work[TEXT_COL]), filename, "_exact", "exact_raw"
    )
    conflict_norm_summary, conflict_norm_records = _find_internal_conflicts(
        work, filename, "_norm_text", "normalized_nfc_lower_ws"
    )

    # 8. Message length distribution (overall & per label)
    length_stats: Dict[str, Any] = {
        "overall": {
            "char_length": _compute_length_metrics(work["_char_len"]),
            "word_length": _compute_length_metrics(work["_word_len"]),
        },
        "by_label": {},
    }
    for label_val, group in work.groupby(LABEL_COL, dropna=False):
        label_key = "<NA>" if pd.isna(label_val) else str(label_val)
        length_stats["by_label"][label_key] = {
            "char_length": _compute_length_metrics(group["_char_len"]),
            "word_length": _compute_length_metrics(group["_word_len"]),
        }

    # Bracket placeholder tags inventory (read-only audit)
    tag_counter: Counter[str] = Counter()
    msgs_with_tags = 0
    for text in work["_raw_text_str"]:
        tags = BRACKET_TAG_RE.findall(text)
        if tags:
            msgs_with_tags += 1
            tag_counter.update(tags)

    report = {
        "filename": filename,
        "file_size_bytes": int(size_bytes),
        "file_size_kb": round(size_bytes / 1024.0, 2),
        "sha256": sha256,
        "num_rows": total_rows,
        "num_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": dtypes_map,
        "label_distribution": label_distribution,
        "unique_stripped_labels": stripped_unique_labels,
        "missing_values_per_column": missing_per_column,
        "blank_whitespace_messages": blank_messages,
        "total_missing_or_blank_messages": missing_or_blank_messages,
        "duplicates_exact": exact_dup,
        "duplicates_normalized": norm_dup,
        "conflicting_labels_internal": {
            "exact_raw": conflict_raw_summary,
            "normalized": conflict_norm_summary,
        },
        "length_statistics": length_stats,
        "placeholder_tags": {
            "messages_containing_bracket_tags": msgs_with_tags,
            "top_tags": dict(tag_counter.most_common(20)),
        },
        "_conflict_records": conflict_raw_records + conflict_norm_records,
    }
    return report, work


def audit_train_test_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]]:
    """Check exact and normalized overlap and cross-split label conflicts between train and test."""
    train_valid = train_df[train_df[TEXT_COL].notna()].copy()
    test_valid = test_df[test_df[TEXT_COL].notna()].copy()

    # Exact raw overlap
    train_raw_set = set(train_valid[TEXT_COL].astype(str))
    test_raw_set = set(test_valid[TEXT_COL].astype(str))
    exact_overlap_texts = train_raw_set & test_raw_set
    exact_train_rows = int(train_valid[TEXT_COL].astype(str).isin(exact_overlap_texts).sum())
    exact_test_rows = int(test_valid[TEXT_COL].astype(str).isin(exact_overlap_texts).sum())

    # Normalized overlap (NFC + lower + whitespace)
    train_norm_nonempty = train_valid[train_valid["_norm_text"] != ""]
    test_norm_nonempty = test_valid[test_valid["_norm_text"] != ""]

    train_norm_groups = train_norm_nonempty.groupby("_norm_text", sort=False)
    test_norm_groups = test_norm_nonempty.groupby("_norm_text", sort=False)

    overlap_norm_texts = sorted(set(train_norm_groups.groups.keys()) & set(test_norm_groups.groups.keys()))

    overlap_rows_records: List[Dict[str, Any]] = []
    cross_conflict_records: List[Dict[str, Any]] = []
    norm_train_affected_rows = 0
    norm_test_affected_rows = 0

    for norm_text in overlap_norm_texts:
        tr_grp = train_norm_groups.get_group(norm_text)
        te_grp = test_norm_groups.get_group(norm_text)

        tr_labels = sorted(tr_grp[LABEL_COL].map(_label_str_key).unique().tolist())
        te_labels = sorted(te_grp[LABEL_COL].map(_label_str_key).unique().tolist())
        is_label_conflict = tr_labels != te_labels

        norm_train_affected_rows += int(len(tr_grp))
        norm_test_affected_rows += int(len(te_grp))

        overlap_rows_records.append(
            {
                "normalized_text": norm_text,
                "train_count": int(len(tr_grp)),
                "test_count": int(len(te_grp)),
                "train_labels": ", ".join(tr_labels),
                "test_labels": ", ".join(te_labels),
                "label_conflict": is_label_conflict,
                "train_sample_raw": str(tr_grp[TEXT_COL].iloc[0]),
                "test_sample_raw": str(te_grp[TEXT_COL].iloc[0]),
            }
        )

        if is_label_conflict:
            cross_conflict_records.append(
                {
                    "scope": "train_vs_test",
                    "match_type": "normalized_nfc_lower_ws",
                    "normalized_or_raw_text": norm_text,
                    "distinct_labels": ", ".join(sorted(set(tr_labels) | set(te_labels))),
                    "label_counts": json.dumps(
                        {
                            "train": tr_grp[LABEL_COL].map(_label_str_key).value_counts().to_dict(),
                            "test": te_grp[LABEL_COL].map(_label_str_key).value_counts().to_dict(),
                        },
                        ensure_ascii=False,
                    ),
                    "total_occurrences": int(len(tr_grp) + len(te_grp)),
                    "sample_raw_text": str(tr_grp[TEXT_COL].iloc[0]),
                }
            )

    overlap_cols = [
        "normalized_text",
        "train_count",
        "test_count",
        "train_labels",
        "test_labels",
        "label_conflict",
        "train_sample_raw",
        "test_sample_raw",
    ]
    overlap_df = pd.DataFrame(overlap_rows_records, columns=overlap_cols)

    total_test = len(test_df)
    summary = {
        "exact_raw": {
            "unique_overlapping_texts": int(len(exact_overlap_texts)),
            "train_rows_affected": exact_train_rows,
            "test_rows_affected": exact_test_rows,
            "test_overlap_percentage": round(exact_test_rows / total_test * 100.0, 2) if total_test else 0.0,
        },
        "normalized_nfc_lower_ws": {
            "unique_overlapping_texts": int(len(overlap_norm_texts)),
            "train_rows_affected": norm_train_affected_rows,
            "test_rows_affected": norm_test_affected_rows,
            "test_overlap_percentage": round(norm_test_affected_rows / total_test * 100.0, 2)
            if total_test
            else 0.0,
            "cross_split_label_conflicts": int(len(cross_conflict_records)),
        },
    }
    return summary, overlap_df, cross_conflict_records


def _style_axes() -> None:
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=1.0)


def generate_eda_figures(
    reports: Dict[str, Dict[str, Any]],
    frames: Dict[str, pd.DataFrame],
    overlap_summary: Dict[str, Any],
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> List[Path]:
    """Generate and save all Phase 2 EDA figures into reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _style_axes()
    saved_paths: List[Path] = []

    # 1. Label distribution across full_dataset, train, test
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    dist_rows = []
    for fname in RAW_FILES:
        rep = reports[fname]
        for label_key, stats in rep["label_distribution"].items():
            label_int = int(label_key) if label_key.isdigit() else label_key
            dist_rows.append(
                {
                    "Dataset": fname.replace(".csv", ""),
                    "Nhãn": LABEL_NAMES.get(label_int, label_key),
                    "Số lượng": stats["count"],
                    "Tỷ lệ (%)": stats["percentage"],
                }
            )
    dist_df = pd.DataFrame(dist_rows)
    palette = {"Hợp lệ (0)": "#2b8a3e", "Rác / Lừa đảo (1)": "#c92a2a"}

    sns.barplot(data=dist_df, x="Dataset", y="Số lượng", hue="Nhãn", palette=palette, ax=axes[0])
    axes[0].set_title("Số lượng mẫu theo nhãn trên từng tập dữ liệu", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Số lượng tin nhắn")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", padding=3, fontsize=9)

    sns.barplot(data=dist_df, x="Dataset", y="Tỷ lệ (%)", hue="Nhãn", palette=palette, ax=axes[1])
    axes[1].set_title("Tỷ lệ phần trăm nhãn trên từng tập dữ liệu", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Tỷ lệ (%)")
    axes[1].set_ylim(0, 100)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)

    fig.suptitle("Phân bố nhãn bộ dữ liệu SMS tiếng Việt", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p1 = figures_dir / "01_label_distribution.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Message length distribution (char & word) on train.csv and test.csv
    train_work = frames["train.csv"].copy()
    test_work = frames["test.csv"].copy()
    train_work["Tập"] = "train"
    test_work["Tập"] = "test"
    combined_split = pd.concat([train_work, test_work], ignore_index=True)
    combined_split["Nhãn"] = combined_split[LABEL_COL].map(lambda x: LABEL_NAMES.get(x, str(x)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(
        data=train_work.assign(Nhãn=train_work[LABEL_COL].map(lambda x: LABEL_NAMES.get(x, str(x)))),
        x="_char_len",
        hue="Nhãn",
        palette=palette,
        bins=40,
        kde=True,
        alpha=0.45,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Phân bố số ký tự trên tập Train", fontweight="bold")
    axes[0, 0].set_xlabel("Số ký tự")
    axes[0, 0].set_ylabel("Tần suất")

    sns.histplot(
        data=train_work.assign(Nhãn=train_work[LABEL_COL].map(lambda x: LABEL_NAMES.get(x, str(x)))),
        x="_word_len",
        hue="Nhãn",
        palette=palette,
        bins=40,
        kde=True,
        alpha=0.45,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Phân bố số từ trên tập Train", fontweight="bold")
    axes[0, 1].set_xlabel("Số từ (tách theo khoảng trắng)")
    axes[0, 1].set_ylabel("Tần suất")

    sns.boxplot(
        data=combined_split,
        x="Tập",
        y="_char_len",
        hue="Nhãn",
        palette=palette,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("So sánh độ dài ký tự (Train vs Test)", fontweight="bold")
    axes[1, 0].set_xlabel("")
    axes[1, 0].set_ylabel("Số ký tự")

    sns.boxplot(
        data=combined_split,
        x="Tập",
        y="_word_len",
        hue="Nhãn",
        palette=palette,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("So sánh độ dài số từ (Train vs Test)", fontweight="bold")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("Số từ")

    fig.suptitle("Phân bố độ dài tin nhắn SMS theo nhãn", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    p2 = figures_dir / "02_message_length_distribution.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Duplicates, Train-Test overlap, and conflicting labels
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    dup_rows = []
    for fname in RAW_FILES:
        rep = reports[fname]
        ds_name = fname.replace(".csv", "")
        dup_rows.append(
            {
                "Dataset": ds_name,
                "Loại kiểm tra": "Trùng nguyên bản (dư)",
                "Số dòng": rep["duplicates_exact"]["extra_duplicate_rows"],
            }
        )
        dup_rows.append(
            {
                "Dataset": ds_name,
                "Loại kiểm tra": "Trùng sau chuẩn hóa (dư)",
                "Số dòng": rep["duplicates_normalized"]["extra_duplicate_rows"],
            }
        )
        dup_rows.append(
            {
                "Dataset": ds_name,
                "Loại kiểm tra": "Mâu thuẫn nhãn nội bộ",
                "Số dòng": rep["conflicting_labels_internal"]["normalized"]["conflicting_total_rows"],
            }
        )
    dup_df = pd.DataFrame(dup_rows)
    sns.barplot(data=dup_df, x="Dataset", y="Số dòng", hue="Loại kiểm tra", ax=axes[0])
    axes[0].set_title("Trùng lặp và mâu thuẫn nhãn trong từng tập", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Số dòng bị ảnh hưởng")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", padding=3, fontsize=8.5)

    overlap_bars = pd.DataFrame(
        [
            {
                "Hạng mục": "Văn bản duy nhất\ntrùng (nguyên bản)",
                "Số lượng": overlap_summary["exact_raw"]["unique_overlapping_texts"],
            },
            {
                "Hạng mục": "Văn bản duy nhất\ntrùng (chuẩn hóa)",
                "Số lượng": overlap_summary["normalized_nfc_lower_ws"]["unique_overlapping_texts"],
            },
            {
                "Hạng mục": "Dòng Test trùng\nvới Train (chuẩn hóa)",
                "Số lượng": overlap_summary["normalized_nfc_lower_ws"]["test_rows_affected"],
            },
            {
                "Hạng mục": "Dòng Train trùng\nvới Test (chuẩn hóa)",
                "Số lượng": overlap_summary["normalized_nfc_lower_ws"]["train_rows_affected"],
            },
            {
                "Hạng mục": "Khác nhãn giữa\nTrain và Test",
                "Số lượng": overlap_summary["normalized_nfc_lower_ws"]["cross_split_label_conflicts"],
            },
        ]
    )
    sns.barplot(
        data=overlap_bars,
        x="Hạng mục",
        y="Số lượng",
        color="#1c7ed6",
        ax=axes[1],
    )
    axes[1].set_title("Kiểm tra trùng lặp giữa Train và Test", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Số lượng")
    axes[1].tick_params(axis="x", labelsize=8.5)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%d", padding=3, fontsize=9)

    fig.suptitle("Kiểm định trùng lặp dữ liệu và rò rỉ Train–Test", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p3 = figures_dir / "03_duplicates_and_overlap.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Top tokens / placeholder tags per label on train.csv
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for idx, label_val in enumerate([0, 1]):
        subset = train_work[train_work[LABEL_COL] == label_val]["_raw_text_str"]
        token_counts: Counter[str] = Counter()
        for msg in subset:
            norm_msg = unicodedata.normalize("NFC", msg)
            tokens = WORD_TOKEN_RE.findall(norm_msg)
            cleaned = [
                tok if BRACKET_TAG_RE.fullmatch(tok) else tok.lower()
                for tok in tokens
                if len(tok) > 1 or BRACKET_TAG_RE.fullmatch(tok)
            ]
            token_counts.update(cleaned)

        top_items = token_counts.most_common(15)
        tok_df = pd.DataFrame(top_items, columns=["Token", "Tần suất"])
        color = "#2b8a3e" if label_val == 0 else "#c92a2a"
        sns.barplot(data=tok_df, y="Token", x="Tần suất", color=color, ax=axes[idx])
        axes[idx].set_title(
            f"Top 15 token/thẻ phổ biến — {LABEL_NAMES.get(label_val, str(label_val))} (Train)",
            fontweight="bold",
        )
        axes[idx].set_xlabel("Số lần xuất hiện")
        axes[idx].set_ylabel("")
        for container in axes[idx].containers:
            axes[idx].bar_label(container, fmt="%d", padding=3, fontsize=8.5)

    fig.suptitle("Khám phá từ khóa & thẻ ẩn danh phổ biến trên tập Train", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    p4 = figures_dir / "04_top_placeholders_or_tokens.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def run_full_audit(
    raw_dir: Path = DATA_RAW_DIR,
    metrics_dir: Path = REPORTS_METRICS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> Dict[str, Any]:
    """Run complete Phase 2 data audit across all 3 raw files and write metrics + figures."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    reports: Dict[str, Dict[str, Any]] = {}
    frames: Dict[str, pd.DataFrame] = {}
    all_conflict_records: List[Dict[str, Any]] = []

    for fname in RAW_FILES:
        rep, work_df = audit_single_dataset(fname, raw_dir=raw_dir)
        all_conflict_records.extend(rep.pop("_conflict_records"))
        reports[fname] = rep
        frames[fname] = work_df

    overlap_summary, overlap_df, cross_conflict_records = audit_train_test_overlap(
        frames["train.csv"], frames["test.csv"]
    )
    all_conflict_records.extend(cross_conflict_records)

    full_rows = reports["full_dataset.csv"]["num_rows"]
    train_rows = reports["train.csv"]["num_rows"]
    test_rows = reports["test.csv"]["num_rows"]

    full_report = {
        "cross_file_consistency": {
            "full_dataset_rows": full_rows,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "train_plus_test_rows": train_rows + test_rows,
            "matches_full_dataset_row_count": bool(full_rows == train_rows + test_rows),
            "train_ratio_percent": round(train_rows / full_rows * 100.0, 2) if full_rows else 0.0,
            "test_ratio_percent": round(test_rows / full_rows * 100.0, 2) if full_rows else 0.0,
        },
        "datasets": reports,
        "train_test_overlap": overlap_summary,
    }

    # Save data_quality_report.json
    report_json_path = metrics_dir / "data_quality_report.json"
    report_json_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save dataset_summary.csv
    summary_rows = []
    for fname in RAW_FILES:
        rep = reports[fname]
        lbl0 = rep["label_distribution"].get("0", {"count": 0, "percentage": 0.0})
        lbl1 = rep["label_distribution"].get("1", {"count": 0, "percentage": 0.0})
        summary_rows.append(
            {
                "dataset": fname,
                "file_size_bytes": rep["file_size_bytes"],
                "num_rows": rep["num_rows"],
                "num_columns": rep["num_columns"],
                "columns": ", ".join(rep["columns"]),
                "label_0_count": lbl0["count"],
                "label_0_pct": lbl0["percentage"],
                "label_1_count": lbl1["count"],
                "label_1_pct": lbl1["percentage"],
                "missing_message": rep["missing_values_per_column"].get(TEXT_COL, 0),
                "blank_message": rep["blank_whitespace_messages"],
                "exact_extra_duplicates": rep["duplicates_exact"]["extra_duplicate_rows"],
                "norm_extra_duplicates": rep["duplicates_normalized"]["extra_duplicate_rows"],
                "internal_label_conflicts_norm": rep["conflicting_labels_internal"]["normalized"][
                    "conflicting_unique_texts"
                ],
            }
        )
    pd.DataFrame(summary_rows).to_csv(metrics_dir / "dataset_summary.csv", index=False, encoding="utf-8-sig")

    # Save length_statistics.csv
    len_rows = []
    for fname in RAW_FILES:
        ls = reports[fname]["length_statistics"]
        for metric_type, stats in ls["overall"].items():
            len_rows.append({"dataset": fname, "segment": "overall", "metric": metric_type, **stats})
        for lbl_key, seg in ls["by_label"].items():
            for metric_type, stats in seg.items():
                len_rows.append({"dataset": fname, "segment": f"label_{lbl_key}", "metric": metric_type, **stats})
    pd.DataFrame(len_rows).to_csv(metrics_dir / "length_statistics.csv", index=False, encoding="utf-8-sig")

    # Save train_test_overlap.csv
    overlap_df.to_csv(metrics_dir / "train_test_overlap.csv", index=False, encoding="utf-8-sig")

    # Save conflicting_labels.csv
    conflict_cols = [
        "scope",
        "match_type",
        "normalized_or_raw_text",
        "distinct_labels",
        "label_counts",
        "total_occurrences",
        "sample_raw_text",
    ]
    pd.DataFrame(all_conflict_records, columns=conflict_cols).to_csv(
        metrics_dir / "conflicting_labels.csv", index=False, encoding="utf-8-sig"
    )

    # Generate figures
    saved_figs = generate_eda_figures(reports, frames, overlap_summary, figures_dir=figures_dir)

    print(f"[OK] Saved data quality metrics to {metrics_dir}")
    print(f"[OK] Saved {len(saved_figs)} EDA figures to {figures_dir}")
    return full_report


if __name__ == "__main__":
    run_full_audit()
