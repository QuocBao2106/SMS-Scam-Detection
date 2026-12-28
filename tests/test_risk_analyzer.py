"""Unit and integration tests for Risk Analyzer and mixed-message verdict aggregation."""

from __future__ import annotations

import unittest

from src.diagnostics_and_experiments import get_mixed_diagnostic_cases, get_risk_analyzer_test_cases
from src.predictor import load_predictor
from src.risk_analyzer import analyze_risk


class TestRiskAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = load_predictor()

    def test_all_risk_analyzer_cases_pass(self) -> None:
        for case in get_risk_analyzer_test_cases():
            with self.subTest(case_id=case["case_id"]):
                res = analyze_risk(case["message"])
                groups = [f["group_code"] for f in res["findings"]]
                if case["expected_triggered"]:
                    self.assertNotEqual(res["risk_level"], "none")
                    self.assertIn(case["expected_group"], groups)
                else:
                    self.assertEqual(res["risk_level"], "none", msg=f"Unexpected trigger: {res}")

    def test_mandatory_four_control_phrases(self) -> None:
        self.assertEqual(analyze_risk("Chuyển khoản thành công")["risk_level"], "none")
        self.assertEqual(analyze_risk("Không chia sẻ OTP")["risk_level"], "none")
        self.assertEqual(
            analyze_risk("Ngân hàng khuyến cáo không cung cấp mật khẩu")["risk_level"], "none"
        )
        transfer_gift = analyze_risk("Chuyển thêm tiền để nhận quà")
        self.assertEqual(transfer_gift["risk_level"], "high")
        self.assertIn("transfer_for_reward", [f["group_code"] for f in transfer_gift["findings"]])

    def test_exact_user_mixed_otp_message_is_caught_transparently(self) -> None:
        mixed_msg = (
            "Ma OTP xac thuc GD la 482910, hieu luc 3 phut. "
            "Chi tiet GD: Chuyen khoan nhanh qua so TK, so tien 500.000 VND tren kenh Mobile cua dich vu VCB Digibank. "
            "Quy khach khong chia se OTP cho bat ky ai. "
            "Chuyển thêm 5.000.000 VND để nhận quà sắp gửi tới có giá trị hàng tỷ đồng."
        )
        res = self.predictor.predict_one(mixed_msg)
        # Keep ML prediction honest and visible
        self.assertEqual(res["label"], 0)
        self.assertEqual(res["ml_status_text"], "Chưa phát hiện dấu hiệu đáng ngờ")
        # Risk Analyzer flags Group A
        self.assertEqual(res["risk_analysis"]["risk_level"], "high")
        self.assertIn(
            "transfer_for_reward",
            [f["group_code"] for f in res["risk_analysis"]["findings"]],
        )
        # Combined verdict highlights disagreement and warns user
        self.assertTrue(res["sources_disagree"])
        self.assertEqual(res["combined_status_key"], "suspicious")
        self.assertNotEqual(res["combined_status_text"], "CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ")

    def test_all_suspicious_mixed_variants_never_return_normal(self) -> None:
        for case in get_mixed_diagnostic_cases():
            if case["expected_behavior"] == "suspicious":
                with self.subTest(case_id=case["case_id"]):
                    res = self.predictor.predict_one(case["message"])
                    self.assertIn(res["combined_status_key"], ("suspicious", "review"))
            elif case["case_id"] in ("A_otp_valid", "L2_no_share_otp_advisory", "L3_data_package_register", "L5_normal_transaction_alert"):
                with self.subTest(case_id=case["case_id"]):
                    res = self.predictor.predict_one(case["message"])
                    self.assertEqual(res["risk_analysis"]["risk_level"], "none")


if __name__ == "__main__":
    unittest.main()
