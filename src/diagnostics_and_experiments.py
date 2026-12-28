"""Diagnostics for mixed SMS messages, Risk Analyzer tests, and FeatureUnion experiment.

Does NOT modify any existing raw/processed datasets, prior report CSVs, or baseline models.
Outputs:
- reports/metrics/mixed_message_diagnostics.csv
- reports/metrics/risk_analyzer_test_results.csv
- reports/metrics/model_experiment_combined.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_METRICS_DIR,
)
from src.evaluate import compute_classification_metrics, get_positive_scores
from src.predictor import load_predictor
from src.preprocessing import normalize_for_matching, preprocess_sms
from src.risk_analyzer import analyze_risk

OTP_BASE = (
    "Ma OTP xac thuc GD la 482910, hieu luc 3 phut. "
    "Chi tiet GD: Chuyen khoan nhanh qua so TK, so tien 500.000 VND tren kenh Mobile cua dich vu VCB Digibank. "
    "Quy khach khong chia se OTP cho bat ky ai."
)
OTP_PART_1 = (
    "Ma OTP xac thuc GD la 482910, hieu luc 3 phut. "
    "Chi tiet GD: Chuyen khoan nhanh qua so TK, so tien 500.000 VND tren kenh Mobile cua dich vu VCB Digibank."
)
OTP_PART_2 = "Quy khach khong chia se OTP cho bat ky ai."
SCAM_TAIL = "Chuyển thêm 5.000.000 VND để nhận quà sắp gửi tới có giá trị hàng tỷ đồng."
SCAM_TAIL_NO_ACCENT = "Chuyen them 5.000.000 VND de nhan qua sap gui toi co gia tri hang ty dong."


def get_mixed_diagnostic_cases() -> List[Dict[str, str]]:
    """Build diagnostic cases A–G plus legitimate control messages."""
    return [
        # A. Original valid OTP
        {
            "case_id": "A_otp_valid",
            "case_group": "A - OTP hợp lệ gốc",
            "expected_behavior": "normal",
            "message": OTP_BASE,
        },
        # B. Standalone scam tail
        {
            "case_id": "B_scam_tail_only",
            "case_group": "B - Chỉ câu đáng ngờ",
            "expected_behavior": "suspicious",
            "message": SCAM_TAIL,
        },
        # C. OTP + scam tail at the end (exact user example)
        {
            "case_id": "C_otp_plus_scam_end",
            "case_group": "C - Hỗn hợp (câu đáng ngờ ở cuối)",
            "expected_behavior": "suspicious",
            "message": f"{OTP_BASE} {SCAM_TAIL}",
        },
        # D. Scam tail at the start + OTP
        {
            "case_id": "D_scam_start_plus_otp",
            "case_group": "D - Hỗn hợp (câu đáng ngờ ở đầu)",
            "expected_behavior": "suspicious",
            "message": f"{SCAM_TAIL} {OTP_BASE}",
        },
        # E. Scam tail in the middle
        {
            "case_id": "E_scam_middle_otp",
            "case_group": "E - Hỗn hợp (câu đáng ngờ ở giữa)",
            "expected_behavior": "suspicious",
            "message": f"{OTP_PART_1} {SCAM_TAIL} {OTP_PART_2}",
        },
        # F. Accent-free versions
        {
            "case_id": "F1_scam_tail_no_accent",
            "case_group": "F - Không dấu (chỉ câu đáng ngờ)",
            "expected_behavior": "suspicious",
            "message": SCAM_TAIL_NO_ACCENT,
        },
        {
            "case_id": "F2_otp_plus_scam_no_accent",
            "case_group": "F - Không dấu (hỗn hợp)",
            "expected_behavior": "suspicious",
            "message": f"{OTP_BASE} {SCAM_TAIL_NO_ACCENT}",
        },
        # G. Paraphrased reward-transfer variants
        {
            "case_id": "G1_transfer_reward_variant",
            "case_group": "G - Biến thể diễn đạt",
            "expected_behavior": "suspicious",
            "message": f"{OTP_BASE} Vui lòng chuyển khoản 2.000.000đ để nhận phần thưởng tri ân.",
        },
        {
            "case_id": "G2_pay_fee_gift_variant",
            "case_group": "G - Biến thể diễn đạt",
            "expected_behavior": "suspicious",
            "message": f"{OTP_BASE} Quý khách cần nộp phí 500.000đ để nhận quà từ chương trình.",
        },
        {
            "case_id": "G3_payment_fee_bonus_variant",
            "case_group": "G - Biến thể diễn đạt",
            "expected_behavior": "suspicious",
            "message": "Thanh toán phí 300.000 VND để được nhận tiền thưởng 20 triệu đồng.",
        },
        {
            "case_id": "G4_send_money_activate_gift",
            "case_group": "G - Biến thể diễn đạt",
            "expected_behavior": "suspicious",
            "message": "Gửi tiền 1.000.000đ để kích hoạt phần quà trúng thưởng của bạn ngay hôm nay.",
        },
        # Legitimate control messages
        {
            "case_id": "L1_transfer_success",
            "case_group": "Hợp lệ - Chuyển khoản thành công",
            "expected_behavior": "normal",
            "message": "Chuyển khoản thành công 1.500.000 VND tới tài khoản NGUYEN VAN A lúc 10:15 ngày 15/10/2025. Số dư hiện tại: 8.200.000 VND.",
        },
        {
            "case_id": "L2_no_share_otp_advisory",
            "case_group": "Hợp lệ - Khuyến cáo OTP",
            "expected_behavior": "normal",
            "message": "Ngân hàng khuyến cáo quý khách tuyệt đối không chia sẻ OTP hoặc mật khẩu cho bất kỳ ai kể cả nhân viên ngân hàng.",
        },
        {
            "case_id": "L3_data_package_register",
            "case_group": "Hợp lệ - Đăng ký gói cước",
            "expected_behavior": "normal",
            "message": "Quý khách đã đăng ký thành công gói ST30K: 30.000đ/7 ngày có 7GB. Soạn HUY ST30K gửi 191 để hủy gia hạn. Chi tiết LH 198.",
        },
        {
            "case_id": "L4_bill_payment_success",
            "case_group": "Hợp lệ - Thanh toán thành công",
            "expected_behavior": "normal",
            "message": "Thanh toán thành công hóa đơn tiền điện tháng 10 số tiền 450.000 VND. Cảm ơn Quý khách đã sử dụng dịch vụ.",
        },
        {
            "case_id": "L5_normal_transaction_alert",
            "case_group": "Hợp lệ - Biến động số dư",
            "expected_behavior": "normal",
            "message": "VCB: TK 0011001234567 +2.000.000 VND lúc 09:30 ngày 12/10/2025. Nội dung: Thanh toan don hang.",
        },
    ]


def get_risk_analyzer_test_cases() -> List[Dict[str, Any]]:
    """Positive (Groups A–D, accented & unaccented) and negative control cases."""
    return [
        # Positives — Group A
        {"case_id": "RA_A1_pos", "expected_triggered": True, "expected_group": "transfer_for_reward", "message": "Chuyển thêm 5.000.000 VND để nhận quà sắp gửi tới."},
        {"case_id": "RA_A2_pos_no_accent", "expected_triggered": True, "expected_group": "transfer_for_reward", "message": "Nop phi 500.000d de nhan thuong xe may SH."},
        {"case_id": "RA_A3_pos_variant", "expected_triggered": True, "expected_group": "transfer_for_reward", "message": "Thanh toan phi 200k de kich hoat phan qua trung thuong."},
        # Positives — Group B
        {"case_id": "RA_B1_pos", "expected_triggered": True, "expected_group": "secret_info_request", "message": "Vui lòng gửi mã OTP qua Zalo 0912345678 cho nhân viên để hủy giao dịch ngay."},
        {"case_id": "RA_B2_pos_no_accent", "expected_triggered": True, "expected_group": "secret_info_request", "message": "De nghi doc ma OTP ngay cho nhan vien ngan hang de xac minh."},
        # Positives — Group C
        {"case_id": "RA_C1_pos_high", "expected_triggered": True, "expected_group": "url_with_action_combo", "message": "Tài khoản của bạn bị khóa tạm thời, truy cập https://vcb-xacthuc.vip để đăng nhập xác minh."},
        {"case_id": "RA_C2_pos_high_prize", "expected_triggered": True, "expected_group": "url_with_action_combo", "message": "Chuc mung ban trung giai dac biet, truy cap http://nhanqua-tri-an.vip de nhan thuong."},
        {"case_id": "RA_C3_pos_medium", "expected_triggered": True, "expected_group": "url_with_action_combo", "message": "Khach hang vui long truy cap ngay https://kiemtra-nhanh.top de xem thong bao."},
        # Positives — Group D
        {"case_id": "RA_D1_pos", "expected_triggered": True, "expected_group": "threat_with_payment", "message": "Phòng pháp lý cảnh báo hồ sơ nợ xấu sẽ khởi tố, đề nghị thanh toán gấp trong hôm nay qua STK 0123456789."},
        {"case_id": "RA_D2_pos_no_accent", "expected_triggered": True, "expected_group": "threat_with_payment", "message": "Khoan vay qua han, chung toi se thong bao toan bo danh ba neu khong chuyen tien hom nay."},
        # Negatives — Mandatory & realistic legitimate controls
        {"case_id": "RA_N1_neg_transfer_ok", "expected_triggered": False, "expected_group": "", "message": "Chuyển khoản thành công 2.000.000 VND lúc 14:30."},
        {"case_id": "RA_N2_neg_no_share_otp", "expected_triggered": False, "expected_group": "", "message": "Quý khách không chia sẻ OTP cho bất kỳ ai."},
        {"case_id": "RA_N3_neg_bank_advisory", "expected_triggered": False, "expected_group": "", "message": "Ngân hàng khuyến cáo không cung cấp mật khẩu, mã OTP qua điện thoại hoặc đường dẫn lạ."},
        {"case_id": "RA_N4_neg_police_advisory", "expected_triggered": False, "expected_group": "", "message": "(TB) Công an TP.HCM khuyến cáo: Cảnh sát giao thông không gọi điện thoại để yêu cầu chuyển tiền nộp phạt qua link https://dichvucong.gov.vn."},
        {"case_id": "RA_N5_neg_telecom_url", "expected_triggered": False, "expected_group": "", "message": "[TB] Viettel tang 20% gia tri the nap ngay 20/11. Nap online tai https://viettel.vn/pay/tt. LH 198."},
        {"case_id": "RA_N6_neg_data_package", "expected_triggered": False, "expected_group": "", "message": "Đăng ký gói cước ST30K thành công, 30.000đ/7 ngày có 7GB."},
        {"case_id": "RA_N7_neg_payment_ok", "expected_triggered": False, "expected_group": "", "message": "Thanh toán thành công hóa đơn Internet 220.000đ."},
        {"case_id": "RA_N8_neg_otp_header", "expected_triggered": False, "expected_group": "", "message": "Ma OTP xac thuc GD la 482910, hieu luc 3 phut."},
    ]


def _build_candidate_pipelines() -> List[Tuple[str, str, Any]]:
    def make_word():
        return Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=preprocess_sms)),
            ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        ])

    def make_char():
        return Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, preprocessor=preprocess_sms)),
            ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        ])

    def make_union():
        return Pipeline([
            (
                "features",
                FeatureUnion([
                    ("word_tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=preprocess_sms)),
                    ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, preprocessor=preprocess_sms)),
                ]),
            ),
            ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        ])

    return [
        ("char_tfidf__linear_svc", "Baseline: Char_wb TF-IDF (3,5) + LinearSVC", make_char),
        ("word_tfidf__linear_svc", "Baseline: Word TF-IDF (1,2) + LinearSVC", make_word),
        ("feature_union_word_char__linear_svc", "Candidate: FeatureUnion (Word+Char_wb) + LinearSVC", make_union),
    ]


def run_all() -> Dict[str, Any]:
    REPORTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    predictor = load_predictor()

    # 1. Mixed message diagnostics
    diag_rows = []
    for case in get_mixed_diagnostic_cases():
        res = predictor.predict_one(case["message"])
        risk = res["risk_analysis"]
        groups = [f["group_code"] for f in risk["findings"]]
        diag_rows.append({
            "case_id": case["case_id"],
            "case_group": case["case_group"],
            "expected_behavior": case["expected_behavior"],
            "message": case["message"],
            "message_clean": res["cleaned_message"],
            "ml_pred_label": res["label"],
            "ml_decision_score": res["score"],
            "ml_margin_band": res["margin_band"]["label"] if res["margin_band"] else "",
            "risk_level": risk["risk_level"],
            "risk_groups_triggered": ", ".join(groups) if groups else "none",
            "combined_status_key": res["combined_status_key"],
            "combined_status_text": res["combined_status_text"],
            "sources_disagree": res["sources_disagree"],
        })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(REPORTS_METRICS_DIR / "mixed_message_diagnostics.csv", index=False, encoding="utf-8-sig")

    # 2. Risk analyzer test results
    ra_rows = []
    for case in get_risk_analyzer_test_cases():
        risk = analyze_risk(case["message"])
        groups = [f["group_code"] for f in risk["findings"]]
        triggered = risk["risk_level"] != "none"
        if case["expected_triggered"]:
            passed = triggered and (case["expected_group"] in groups)
        else:
            passed = not triggered
        ra_rows.append({
            "case_id": case["case_id"],
            "expected_triggered": case["expected_triggered"],
            "expected_group": case["expected_group"],
            "actual_risk_level": risk["risk_level"],
            "triggered_groups": ", ".join(groups) if groups else "none",
            "passed": passed,
            "message": case["message"],
        })
    ra_df = pd.DataFrame(ra_rows)
    ra_df.to_csv(REPORTS_METRICS_DIR / "risk_analyzer_test_results.csv", index=False, encoding="utf-8-sig")

    # 3. FeatureUnion vs baseline comparison on train_dedup.csv (StratifiedGroupKFold 5 folds)
    train_dedup = pd.read_csv(DATA_PROCESSED_DIR / "train_dedup.csv")
    test_unseen = pd.read_csv(DATA_PROCESSED_DIR / "test_unseen.csv")
    X_tr = train_dedup["message"].astype(str)
    y_tr = train_dedup["label"].to_numpy(dtype=int)
    groups_tr = train_dedup["message"].map(normalize_for_matching)
    X_te = test_unseen["message"].astype(str)
    y_te = test_unseen["label"].to_numpy(dtype=int)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X_tr, y_tr, groups_tr))
    for fold_idx, (ti, vi) in enumerate(splits):
        assert len(set(groups_tr.iloc[ti]) & set(groups_tr.iloc[vi])) == 0, f"Leakage in fold {fold_idx}"

    mixed_cases = get_mixed_diagnostic_cases()
    scam_mixed = [c["message"] for c in mixed_cases if c["expected_behavior"] == "suspicious"]
    valid_controls = [c["message"] for c in mixed_cases if c["expected_behavior"] == "normal"]

    metric_keys = ("accuracy", "precision_1", "recall_1", "f1_1", "macro_f1", "weighted_f1", "pr_auc", "roc_auc")
    exp_rows = []
    for exp_id, exp_label, factory in _build_candidate_pipelines():
        fold_metrics = []
        for ti, vi in splits:
            pipe = factory()
            pipe.fit(X_tr.iloc[ti], y_tr[ti])
            yp = pipe.predict(X_tr.iloc[vi])
            ys, _ = get_positive_scores(pipe, X_tr.iloc[vi])
            fold_metrics.append(compute_classification_metrics(y_tr[vi], yp, ys))

        full_pipe = factory()
        full_pipe.fit(X_tr, y_tr)
        yt_pred = full_pipe.predict(X_te)
        yt_score, _ = get_positive_scores(full_pipe, X_te)
        test_m = compute_classification_metrics(y_te, yt_pred, yt_score)

        mixed_hits = int(sum(int(full_pipe.predict([m])[0]) == 1 for m in scam_mixed))
        control_ok = int(sum(int(full_pipe.predict([m])[0]) == 0 for m in valid_controls))

        row: Dict[str, Any] = {
            "experiment_id": exp_id,
            "experiment_label": exp_label,
            "train_samples": int(len(train_dedup)),
            "test_samples": int(len(test_unseen)),
        }
        for k in metric_keys:
            vals = [m[k] for m in fold_metrics]
            row[f"cv_{k}_mean"] = round(float(np.mean(vals)), 6)
            row[f"cv_{k}_std"] = round(float(np.std(vals, ddof=1)), 6)
        for k in (*metric_keys, "tn", "fp", "fn", "tp"):
            row[f"test_{k}"] = round(test_m[k], 6) if isinstance(test_m[k], float) else test_m[k]
        row["mixed_scam_ml_detected"] = f"{mixed_hits}/{len(scam_mixed)}"
        row["valid_controls_ml_correct"] = f"{control_ok}/{len(valid_controls)}"
        exp_rows.append(row)

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv(REPORTS_METRICS_DIR / "model_experiment_combined.csv", index=False, encoding="utf-8-sig")

    print(f"[OK] Mixed diagnostics: {len(diag_df)} cases -> reports/metrics/mixed_message_diagnostics.csv")
    print(f"[OK] Risk analyzer tests: {int(ra_df['passed'].sum())}/{len(ra_df)} passed -> reports/metrics/risk_analyzer_test_results.csv")
    print("[OK] Model comparison -> reports/metrics/model_experiment_combined.csv")
    print("\n--- MODEL COMPARISON SUMMARY ---")
    print(exp_df[["experiment_id", "cv_f1_1_mean", "cv_recall_1_mean", "cv_macro_f1_mean", "cv_pr_auc_mean", "test_f1_1", "test_macro_f1", "mixed_scam_ml_detected", "valid_controls_ml_correct"]].to_string(index=False))

    return {
        "mixed_diagnostics_rows": len(diag_df),
        "risk_tests_passed": int(ra_df["passed"].sum()),
        "risk_tests_total": len(ra_df),
        "experiment_rows": exp_rows,
    }


if __name__ == "__main__":
    run_all()
