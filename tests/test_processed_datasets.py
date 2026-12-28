"""Integration tests verifying processed Official Benchmark and Unseen Test datasets."""

from __future__ import annotations

import unittest

import pandas as pd

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from src.preprocessing import normalize_for_matching, preprocess_sms


class TestProcessedDatasets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_raw = pd.read_csv(DATA_RAW_DIR / "train.csv")
        cls.test_raw = pd.read_csv(DATA_RAW_DIR / "test.csv")
        cls.train_official = pd.read_csv(DATA_PROCESSED_DIR / "train_official.csv")
        cls.test_official = pd.read_csv(DATA_PROCESSED_DIR / "test_official.csv")
        cls.train_dedup = pd.read_csv(DATA_PROCESSED_DIR / "train_dedup.csv")
        cls.test_unseen = pd.read_csv(DATA_PROCESSED_DIR / "test_unseen.csv")

    def test_official_benchmark_preserves_rows_and_labels(self) -> None:
        self.assertEqual(len(self.train_official), len(self.train_raw))
        self.assertEqual(len(self.test_official), len(self.test_raw))
        self.assertEqual(
            self.train_official["label"].value_counts().to_dict(),
            self.train_raw["label"].value_counts().to_dict(),
        )
        self.assertEqual(
            self.test_official["label"].value_counts().to_dict(),
            self.test_raw["label"].value_counts().to_dict(),
        )

    def test_no_empty_clean_messages(self) -> None:
        for name, df in [
            ("train_official", self.train_official),
            ("test_official", self.test_official),
            ("train_dedup", self.train_dedup),
            ("test_unseen", self.test_unseen),
        ]:
            with self.subTest(dataset=name):
                self.assertIn("message_clean", df.columns)
                empty_mask = df["message_clean"].isna() | (df["message_clean"].astype(str).str.strip() == "")
                self.assertEqual(int(empty_mask.sum()), 0)

    def test_zero_overlap_and_no_duplicates_in_unseen_split(self) -> None:
        train_keys = self.train_dedup["message"].map(normalize_for_matching)
        test_keys = self.test_unseen["message"].map(normalize_for_matching)

        self.assertEqual(len(set(train_keys)), len(self.train_dedup))
        self.assertEqual(len(set(test_keys)), len(self.test_unseen))
        self.assertEqual(len(set(train_keys) & set(test_keys)), 0)

        raw_train_keys = set(self.train_raw["message"].map(normalize_for_matching))
        self.assertEqual(len(raw_train_keys & set(test_keys)), 0)

    def test_clean_column_matches_preprocess_sms(self) -> None:
        for df in (self.train_official, self.test_official, self.train_dedup, self.test_unseen):
            sample = df.head(50)
            recomputed = sample["message"].map(preprocess_sms)
            self.assertTrue((sample["message_clean"] == recomputed).all())


if __name__ == "__main__":
    unittest.main()
