"""Phase 4 verification tests for model training, Joblib persistence, and SMSPredictor."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, MODELS_DIR, RANDOM_STATE
from src.data_loader import compute_sha256
from src.evaluate import get_positive_scores
from src.predictor import load_predictor
from src.preprocessing import normalize_for_matching, preprocess_sms
from src.train import build_pipeline, get_experiment_specs


class TestTrainingAndPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metadata = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
        cls.predictor = load_predictor()

    def test_joblib_reload_and_subprocess_isolation(self) -> None:
        primary = joblib.load(MODELS_DIR / "best_model.joblib")
        official = joblib.load(MODELS_DIR / "best_model_official.joblib")
        self.assertIn("tfidf", primary.named_steps)
        self.assertIn("clf", primary.named_steps)
        self.assertIn("tfidf", official.named_steps)
        self.assertIn("clf", official.named_steps)

        # Verify joblib.load works cleanly in a fresh Python process
        code = (
            "import joblib; "
            "m = joblib.load('models/best_model.joblib'); "
            "p = m.predict(['Ma OTP la 123456'])[0]; "
            "assert p in (0, 1)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_predict_new_vietnamese_sms_messages(self) -> None:
        samples = [
            "Ma OTP xac thuc GD la 482910, hieu luc 2 phut. Quy khach khong chia se cho bat ky ai.",
            "VCB: TK 0011001234567 +5.000.000VND luc 14:30 ngay 15/10/2025. So du: 12.500.000VND.",
            "[TB] Viettel tang 20% gia tri the nap trong ngay 20/11 tai https://viettel.vn/pay/tt.",
            "Tai khoan cua ban dang bi khoa, truy cap ngay https://vietcombank-login.vip de xac nhan.",
            "Chuc mung ban trung thuong xe SH va 50 trieu, lien he Zalo 0912345678 de nhan qua.",
        ]
        results = self.predictor.predict_batch(samples)
        self.assertEqual(len(results), len(samples))
        for res in results:
            self.assertIn(res["label"], (0, 1))
            self.assertIn(res["score_type"], ("probability", "decision_score"))
            if res["score_type"] == "decision_score":
                self.assertIsNone(res["probabilities"])
            else:
                self.assertIsNotNone(res["probabilities"])

        with self.assertRaises(ValueError):
            self.predictor.predict_one("   \n  ")

    def test_preprocessing_consistency_inside_pipeline(self) -> None:
        raw_sms = "  Truy cập https://viettel.vn/s/ftth  để nhận 50.000đ, gọi 0912345678\nnhé! "
        pipeline = self.predictor.pipeline
        vec_preproc = pipeline.named_steps["tfidf"].build_preprocessor()
        self.assertEqual(vec_preproc(raw_sms), preprocess_sms(raw_sms))

        pred_from_raw = int(pipeline.predict([raw_sms])[0])
        pred_from_clean = int(pipeline.predict([preprocess_sms(raw_sms)])[0])
        self.assertEqual(pred_from_raw, pred_from_clean)

    def test_no_group_leakage_in_stratified_group_kfold(self) -> None:
        for fname in ("train_official.csv", "train_dedup.csv"):
            with self.subTest(dataset=fname):
                df = pd.read_csv(DATA_PROCESSED_DIR / fname)
                X = df["message"].astype(str)
                y = df["label"].to_numpy(dtype=int)
                groups = df["message"].map(normalize_for_matching)

                cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                splits = list(cv.split(X, y, groups))
                self.assertEqual(len(splits), 5)
                for tr_idx, va_idx in splits:
                    overlap = set(groups.iloc[tr_idx]) & set(groups.iloc[va_idx])
                    self.assertEqual(len(overlap), 0)

    def test_reproducibility_with_fixed_random_state(self) -> None:
        train_dedup = pd.read_csv(DATA_PROCESSED_DIR / "train_dedup.csv")
        test_unseen = pd.read_csv(DATA_PROCESSED_DIR / "test_unseen.csv")

        best_id = self.metadata["primary_model"]["experiment_id"]
        spec = next(s for s in get_experiment_specs() if s.experiment_id == best_id)

        p1 = build_pipeline(spec).fit(train_dedup["message"].astype(str), train_dedup["label"].to_numpy())
        p2 = build_pipeline(spec).fit(train_dedup["message"].astype(str), train_dedup["label"].to_numpy())

        pred1 = p1.predict(test_unseen["message"].astype(str))
        pred2 = p2.predict(test_unseen["message"].astype(str))
        score1, _ = get_positive_scores(p1, test_unseen["message"].astype(str))
        score2, _ = get_positive_scores(p2, test_unseen["message"].astype(str))

        self.assertTrue(np.array_equal(pred1, pred2))
        self.assertTrue(np.allclose(score1, score2))

    def test_raw_datasets_remain_unmodified(self) -> None:
        expected = self.metadata["raw_files_sha256"]
        for fname, expected_hash in expected.items():
            self.assertEqual(compute_sha256(DATA_RAW_DIR / fname), expected_hash)


if __name__ == "__main__":
    unittest.main()
