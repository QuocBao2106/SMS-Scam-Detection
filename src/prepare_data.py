"""Prepare Official Benchmark and Unseen Test datasets in data/processed/.

All raw datasets in data/raw/ are strictly read-only and never modified.
Duplicate detection and cross-split leakage removal rely exclusively on
`normalize_for_matching()`, never on placeholder-replaced output of `preprocess_sms()`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RAW_FILES,
    REPORTS_FIGURES_DIR,
    REPORTS_METRICS_DIR,
)
from src.data_loader import compute_sha256, load_raw_csv
from src.preprocessing import count_entity_replacements, normalize_for_matching, preprocess_sms

LABEL_NAMES = {0: "Hợp lệ (0)", 1: "Rác / Lừa đảo (1)"}


def _label_stats(df: pd.DataFrame) -> Dict[str, Any]:
    total = int(len(df))
    counts = df["label"].value_counts().to_dict()
    c0 = int(counts.get(0, 0))
    c1 = int(counts.get(1, 0))
    return {
        "total_rows": total,
        "label_0_count": c0,
        "label_0_pct": round(c0 / total * 100.0, 2) if total else 0.0,
        "label_1_count": c1,
        "label_1_pct": round(c1 / total * 100.0, 2) if total else 0.0,
    }


def _aggregate_entity_replacements(messages: pd.Series) -> Dict[str, int]:
    totals = {"[URL]": 0, "[MONEY]": 0, "[DATE]": 0, "[TIME]": 0, "[NUMBER]": 0}
    for msg in messages:
        counts = count_entity_replacements(msg)
        for k, v in counts.items():
            totals[k] += v
    return totals


def _verify_non_empty_clean(df: pd.DataFrame, name: str) -> int:
    is_empty = df["message_clean"].isna() | (df["message_clean"].astype(str).str.strip() == "")
    empty_count = int(is_empty.sum())
    if empty_count > 0:
        raise ValueError(f"Dataset '{name}' contains {empty_count} empty 'message_clean' rows.")
    return empty_count


def _generate_comparison_figures(
    summary_rows: List[Dict[str, Any]],
    removal_breakdown: List[Dict[str, Any]],
    entity_totals: Dict[str, int],
    figures_dir: Path,
) -> List[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=1.0)
    saved: List[Path] = []

    # Figure 05: Label distribution before and after cleaning (Official vs Dedup/Unseen)
    target_names = ["train_official", "train_dedup", "test_official", "test_unseen"]
    label_rows = []
    for row in summary_rows:
        if row["dataset"] not in target_names:
            continue
        label_rows.append(
            {
                "Tập dữ liệu": row["dataset"],
                "Nhãn": "Hợp lệ (0)",
                "Số lượng": row["label_0_count"],
                "Tỷ lệ (%)": row["label_0_pct"],
            }
        )
        label_rows.append(
            {
                "Tập dữ liệu": row["dataset"],
                "Nhãn": "Rác / Lừa đảo (1)",
                "Số lượng": row["label_1_count"],
                "Tỷ lệ (%)": row["label_1_pct"],
            }
        )
    plot_df = pd.DataFrame(label_rows)
    palette = {"Hợp lệ (0)": "#2b8a3e", "Rác / Lừa đảo (1)": "#c92a2a"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.barplot(data=plot_df, x="Tập dữ liệu", y="Số lượng", hue="Nhãn", palette=palette, ax=axes[0])
    axes[0].set_title("Số lượng mẫu theo nhãn: Official vs Dedup/Unseen", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Số lượng tin nhắn")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", padding=3, fontsize=8.5)

    sns.barplot(data=plot_df, x="Tập dữ liệu", y="Tỷ lệ (%)", hue="Nhãn", palette=palette, ax=axes[1])
    axes[1].set_title("Tỷ lệ phần trăm nhãn trước và sau làm sạch", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Tỷ lệ (%)")
    axes[1].set_ylim(0, 100)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.5)

    fig.suptitle("So sánh phân bố nhãn trước và sau làm sạch (Giai đoạn 3)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig5_path = figures_dir / "05_preprocessing_label_comparison.png"
    fig.savefig(fig5_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(fig5_path)

    # Figure 06: Removal breakdown + Entity placeholder replacement counts
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    rem_df = pd.DataFrame(removal_breakdown)
    sns.barplot(data=rem_df, y="reason_label", x="rows_removed", hue="split", ax=axes[0])
    axes[0].set_title("Số dòng bị loại khi tạo Unseen Test & Train Dedup", fontweight="bold")
    axes[0].set_xlabel("Số dòng bị loại")
    axes[0].set_ylabel("")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", padding=3, fontsize=8.5)

    ent_df = pd.DataFrame(
        [{"Thẻ chuẩn hóa": k, "Số lần thay thế": v} for k, v in entity_totals.items()]
    ).sort_values("Số lần thay thế", ascending=False)
    sns.barplot(data=ent_df, x="Thẻ chuẩn hóa", y="Số lần thay thế", color="#1c7ed6", ax=axes[1])
    axes[1].set_title("Số lượt thay thế thực thể mới bởi preprocess_sms()\n(Train + Test Official)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Số lượt thay thế")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%d", padding=3, fontsize=9)

    fig.suptitle("Tác động của tiền xử lý và khử trùng lặp dữ liệu", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig6_path = figures_dir / "06_preprocessing_cleaning_impact.png"
    fig.savefig(fig6_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(fig6_path)

    return saved


def prepare_datasets(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    metrics_dir: Path = REPORTS_METRICS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> Dict[str, Any]:
    """Build Official Benchmark and Unseen Test datasets plus Phase 3 reports."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Record raw SHA-256 before reading to guarantee immutability
    raw_hashes_before = {fname: compute_sha256(raw_dir / fname) for fname in RAW_FILES}

    train_raw = load_raw_csv("train.csv", raw_dir=raw_dir)
    test_raw = load_raw_csv("test.csv", raw_dir=raw_dir)

    # ------------------------------------------------------------------
    # A. Official Benchmark: preserve exact rows & labels + message_clean
    # ------------------------------------------------------------------
    train_official = train_raw[["message", "label"]].copy()
    train_official["message_clean"] = train_official["message"].map(preprocess_sms)

    test_official = test_raw[["message", "label"]].copy()
    test_official["message_clean"] = test_official["message"].map(preprocess_sms)

    # ------------------------------------------------------------------
    # B. Unseen Test & Train Dedup using normalize_for_matching() ONLY
    # ------------------------------------------------------------------
    train_work = train_raw[["message", "label"]].copy()
    train_work["_match_key"] = train_work["message"].map(normalize_for_matching)

    test_work = test_raw[["message", "label"]].copy()
    test_work["_match_key"] = test_work["message"].map(normalize_for_matching)

    # 1. Detect conflicting-label groups inside Train, inside Test, and across Train vs Test
    train_label_nunique = train_work.groupby("_match_key")["label"].nunique()
    train_internal_conflicts = set(train_label_nunique[train_label_nunique > 1].index)

    test_label_nunique = test_work.groupby("_match_key")["label"].nunique()
    test_internal_conflicts = set(test_label_nunique[test_label_nunique > 1].index)

    train_labels_per_key = train_work.groupby("_match_key")["label"].apply(set)
    test_labels_per_key = test_work.groupby("_match_key")["label"].apply(set)
    shared_keys = set(train_labels_per_key.index) & set(test_labels_per_key.index)
    cross_split_conflicts = {
        k for k in shared_keys if train_labels_per_key[k] != test_labels_per_key[k]
    }

    all_conflicting_keys = train_internal_conflicts | test_internal_conflicts | cross_split_conflicts

    # 2. Build train_dedup.csv
    train_conflict_mask = train_work["_match_key"].isin(all_conflicting_keys)
    train_removed_conflicts = int(train_conflict_mask.sum())
    train_no_conflict = train_work[~train_conflict_mask].copy()

    train_dup_mask = train_no_conflict.duplicated(subset=["_match_key"], keep="first")
    train_removed_duplicates = int(train_dup_mask.sum())
    train_dedup = train_no_conflict[~train_dup_mask][["message", "label"]].copy().reset_index(drop=True)
    train_dedup["message_clean"] = train_dedup["message"].map(preprocess_sms)

    # 3. Build test_unseen.csv
    all_train_match_keys = set(train_work["_match_key"])

    test_conflict_mask = test_work["_match_key"].isin(all_conflicting_keys)
    test_removed_conflicts = int(test_conflict_mask.sum())
    test_no_conflict = test_work[~test_conflict_mask].copy()

    test_dup_mask = test_no_conflict.duplicated(subset=["_match_key"], keep="first")
    test_removed_duplicates = int(test_dup_mask.sum())
    test_dedup_internal = test_no_conflict[~test_dup_mask].copy()

    test_overlap_mask = test_dedup_internal["_match_key"].isin(all_train_match_keys)
    test_removed_train_overlap = int(test_overlap_mask.sum())
    test_unseen = test_dedup_internal[~test_overlap_mask][["message", "label"]].copy().reset_index(drop=True)
    test_unseen["message_clean"] = test_unseen["message"].map(preprocess_sms)

    # ------------------------------------------------------------------
    # Save processed datasets
    # ------------------------------------------------------------------
    output_frames = {
        "train_official.csv": train_official,
        "test_official.csv": test_official,
        "train_dedup.csv": train_dedup,
        "test_unseen.csv": test_unseen,
    }
    for filename, df in output_frames.items():
        df.to_csv(processed_dir / filename, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Verification assertions
    # ------------------------------------------------------------------
    assert len(train_official) == len(train_raw), "train_official row count mismatch"
    assert len(test_official) == len(test_raw), "test_official row count mismatch"
    assert train_official["label"].value_counts().to_dict() == train_raw["label"].value_counts().to_dict()
    assert test_official["label"].value_counts().to_dict() == test_raw["label"].value_counts().to_dict()

    empty_counts = {
        name: _verify_non_empty_clean(df, name) for name, df in output_frames.items()
    }

    train_dedup_keys = set(train_dedup["message"].map(normalize_for_matching))
    test_unseen_keys = set(test_unseen["message"].map(normalize_for_matching))
    remaining_overlap = sorted(train_dedup_keys & test_unseen_keys)
    assert len(remaining_overlap) == 0, f"Overlap remained between train_dedup and test_unseen: {len(remaining_overlap)}"
    assert len(train_dedup_keys) == len(train_dedup), "Internal duplicate remained in train_dedup"
    assert len(test_unseen_keys) == len(test_unseen), "Internal duplicate remained in test_unseen"

    raw_hashes_after = {fname: compute_sha256(raw_dir / fname) for fname in RAW_FILES}
    assert raw_hashes_before == raw_hashes_after, "Raw data hash changed unexpectedly!"

    # ------------------------------------------------------------------
    # Build metrics reports
    # ------------------------------------------------------------------
    datasets_stats = {
        "train_raw": _label_stats(train_raw),
        "train_official": _label_stats(train_official),
        "train_dedup": _label_stats(train_dedup),
        "test_raw": _label_stats(test_raw),
        "test_official": _label_stats(test_official),
        "test_unseen": _label_stats(test_unseen),
    }

    summary_rows = [{"dataset": k, **v} for k, v in datasets_stats.items()]
    pd.DataFrame(summary_rows).to_csv(
        metrics_dir / "preprocessing_summary.csv", index=False, encoding="utf-8-sig"
    )

    removal_breakdown = [
        {
            "split": "train_dedup",
            "reason_code": "conflicting_labels",
            "reason_label": "Mâu thuẫn nhãn",
            "rows_removed": train_removed_conflicts,
        },
        {
            "split": "train_dedup",
            "reason_code": "internal_duplicates",
            "reason_label": "Trùng lặp nội bộ",
            "rows_removed": train_removed_duplicates,
        },
        {
            "split": "test_unseen",
            "reason_code": "conflicting_labels",
            "reason_label": "Mâu thuẫn nhãn",
            "rows_removed": test_removed_conflicts,
        },
        {
            "split": "test_unseen",
            "reason_code": "internal_duplicates",
            "reason_label": "Trùng lặp nội bộ",
            "rows_removed": test_removed_duplicates,
        },
        {
            "split": "test_unseen",
            "reason_code": "train_test_overlap",
            "reason_label": "Trùng với tập Train",
            "rows_removed": test_removed_train_overlap,
        },
    ]
    pd.DataFrame(removal_breakdown).to_csv(
        metrics_dir / "preprocessing_removed_breakdown.csv", index=False, encoding="utf-8-sig"
    )

    train_entities = _aggregate_entity_replacements(train_official["message"])
    test_entities = _aggregate_entity_replacements(test_official["message"])
    combined_entities = {k: train_entities[k] + test_entities[k] for k in train_entities}

    report = {
        "datasets": datasets_stats,
        "conflicting_label_groups": {
            "train_internal_groups": len(train_internal_conflicts),
            "test_internal_groups": len(test_internal_conflicts),
            "cross_split_groups": len(cross_split_conflicts),
            "total_unique_conflicting_groups": len(all_conflicting_keys),
            "conflicting_normalized_texts": sorted(all_conflicting_keys),
        },
        "deduplication_and_filtering": {
            "train_dedup": {
                "initial_rows": len(train_raw),
                "removed_conflicting_rows": train_removed_conflicts,
                "removed_duplicate_rows": train_removed_duplicates,
                "total_removed_rows": train_removed_conflicts + train_removed_duplicates,
                "final_rows": len(train_dedup),
            },
            "test_unseen": {
                "initial_rows": len(test_raw),
                "removed_conflicting_rows": test_removed_conflicts,
                "removed_internal_duplicate_rows": test_removed_duplicates,
                "removed_overlap_with_train_rows": test_removed_train_overlap,
                "total_removed_rows": (
                    test_removed_conflicts + test_removed_duplicates + test_removed_train_overlap
                ),
                "final_rows": len(test_unseen),
            },
        },
        "entity_replacements_official": {
            "train_official": train_entities,
            "test_official": test_entities,
            "combined": combined_entities,
        },
        "verification": {
            "train_dedup_vs_test_unseen_overlap_count": len(remaining_overlap),
            "empty_message_clean_counts": empty_counts,
            "raw_files_unchanged_sha256": raw_hashes_after,
        },
    }

    (metrics_dir / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    saved_figs = _generate_comparison_figures(
        summary_rows=summary_rows,
        removal_breakdown=removal_breakdown,
        entity_totals=combined_entities,
        figures_dir=figures_dir,
    )

    print(f"[OK] Wrote processed datasets to {processed_dir}")
    print(f"[OK] Wrote preprocessing metrics to {metrics_dir}")
    print(f"[OK] Wrote {len(saved_figs)} figures to {figures_dir}")
    return report


if __name__ == "__main__":
    prepare_datasets()
