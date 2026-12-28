"""Tests for SMS Guard entity extraction, margin bands, samples, and privacy guarantees."""

from __future__ import annotations

import unittest

from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.predictor import (
    SAMPLE_SMS_MESSAGES,
    build_safety_recommendations,
    classify_margin_band,
    load_predictor,
)
from src.preprocessing import extract_sms_entities, preprocess_sms


class TestAppHelpersAndPrivacy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = load_predictor()

    def test_extract_sms_entities_comprehensive(self) -> None:
        sms = (
            "Thong bao: Chuyen 500.000đ hoac 2,5 triệu qua https://vcb-xacthuc.vip/check. "
            "Hoac goi 0912.345.678 / 1800 8098. Ma OTP: 482910. Goi ST30K 198, email: test@ezviz.com, thuoc tri.Co"
        )
        entities = extract_sms_entities(sms)
        self.assertEqual(entities["urls"], ["https://vcb-xacthuc.vip/check"])
        self.assertEqual(entities["phone_numbers"], ["0912.345.678", "1800 8098"])
        self.assertEqual(entities["money_amounts"], ["500.000đ", "2,5 triệu"])
        self.assertEqual(entities["cleaned_message"], preprocess_sms(sms))

    def test_extract_sms_entities_empty_and_none(self) -> None:
        for val in (None, "", "   \n\t "):
            res = extract_sms_entities(val)
            self.assertEqual(res["urls"], [])
            self.assertEqual(res["phone_numbers"], [])
            self.assertEqual(res["money_amounts"], [])
            self.assertEqual(res["cleaned_message"], "")

    def test_classify_margin_band_thresholds(self) -> None:
        self.assertEqual(classify_margin_band(0.0)["key"], "near")
        self.assertEqual(classify_margin_band(-0.299)["label"], "Gần ranh giới phân loại")
        self.assertEqual(classify_margin_band(0.30)["label"], "Cách ranh giới ở mức vừa")
        self.assertEqual(classify_margin_band(-0.799)["key"], "moderate")
        self.assertEqual(classify_margin_band(0.80)["label"], "Xa ranh giới phân loại")
        self.assertEqual(classify_margin_band(-1.5)["key"], "far")

    def test_sample_messages_run_through_real_model(self) -> None:
        self.assertEqual(len(SAMPLE_SMS_MESSAGES), 4)
        expected_labels = {
            "bank_phishing": 1,
            "prize_scam": 1,
            "valid_otp": 0,
            "valid_telecom": 0,
        }
        for sample in SAMPLE_SMS_MESSAGES:
            res = self.predictor.predict_one(sample["text"])
            self.assertEqual(res["label"], expected_labels[sample["id"]])
            self.assertIn(res["ui_status_text"], ("Có dấu hiệu đáng ngờ", "Chưa phát hiện dấu hiệu đáng ngờ"))
            self.assertIsNotNone(res["margin_band"])
            self.assertIn("entities", res)
            self.assertGreaterEqual(len(res["safety_recommendations"]), 4)

    def test_safety_recommendations_for_label_zero(self) -> None:
        recs = build_safety_recommendations(
            0, {"urls": ["https://viettel.vn"], "phone_numbers": [], "money_amounts": []}
        )
        joined = " ".join(recs).lower()
        self.assertIn("không đồng nghĩa tin nhắn chắc chắn an toàn", joined)
        self.assertIn("đường dẫn", joined)

    def test_app_privacy_and_wording_compliance(self) -> None:
        app_source = (PROJECT_ROOT / "app" / "app.py").read_text(encoding="utf-8")
        forbidden_patterns = [
            "st.cache_data",
            "import requests",
            "import urllib",
            ".to_csv(",
            "sqlite3",
            "FileHandler",
            "<a href",
            "An toàn 100%",
            "An toàn tuyệt đối",
            "Chắc chắn lừa đảo",
            "tín hiệu rõ nét",
            "fonts.googleapis",
            "cdn.jsdelivr",
            "cdnjs.cloudflare",
        ]
        for pattern in forbidden_patterns:
            self.assertNotIn(pattern, app_source, msg=f"Forbidden pattern found in app.py: {pattern}")

        self.assertIn('layout="wide"', app_source)
        self.assertIn("@st.cache_resource", app_source)
        self.assertIn("Khoảng cách đến ranh giới phân loại", app_source)

        # Verify Streamlit config binds only to localhost and disables telemetry
        toml_text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('address = "127.0.0.1"', toml_text)
        self.assertIn("gatherUsageStats = false", toml_text)

        # Verify inference modules do not log/write SMS content or make network calls
        for rel_path in ("src/preprocessing.py", "src/predictor.py", "src/risk_analyzer.py"):
            src_text = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
            for bad in ("import requests", "import urllib", ".to_csv(", "sqlite3", "FileHandler"):
                self.assertNotIn(bad, src_text, msg=f"Unexpected pattern '{bad}' in {rel_path}")

    def test_long_and_no_accent_sms_prediction(self) -> None:
        long_sms = (
            "Thong bao khan cap tu he thong ngan hang: Tai khoan cua quy khach vua phat sinh giao dich "
            "chuyen khoan 15.000.000 VND tai nuoc ngoai luc 14:30 ngay 15/10/2025. "
            "Neu day khong phai la giao dich do quy khach thuc hien, vui long truy cap ngay "
            "https://vcb-xacthuc.vip/huy-giao-dich hoac goi dien thoai toi so 0912345678 trong vong 15 phut "
            "de duoc nhan vien ho tro khoa the tam thoi va hoan tra so tien da bi tru. "
            "Vui long khong bo qua thong bao nay de tranh rui ro mat tien trong tai khoan thanh toan."
        )
        self.assertGreater(len(long_sms), 450)
        res_long = self.predictor.predict_one(long_sms)
        self.assertIn(res_long["label"], (0, 1))
        self.assertEqual(res_long["entities"]["urls"], ["https://vcb-xacthuc.vip/huy-giao-dich"])
        self.assertEqual(res_long["entities"]["phone_numbers"], ["0912345678"])
        self.assertEqual(res_long["entities"]["money_amounts"], ["15.000.000 VND"])

        no_accent_sms = (
            "Ma OTP xac thuc giao dich cua quy khach la 654321, co hieu luc trong 3 phut. "
            "Quy khach tuyet doi khong cung cap ma nay cho bat ky ai."
        )
        res_no_accent = self.predictor.predict_one(no_accent_sms)
        self.assertEqual(res_no_accent["label"], 0)


class TestStreamlitAppEndToEnd(unittest.TestCase):
    def test_sample_buttons_clear_and_empty_warning(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=20).run()
        self.assertEqual(len(at.exception), 0)

        # Clicking "Kiểm tra tin nhắn" on empty input shows warning and no result cards
        check_btn = next(b for b in at.button if b.label == "Kiểm tra tin nhắn")
        check_btn.click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.warning), 1)

        # Test all 4 sample buttons through the UI
        expected_status = {
            "Giả mạo ngân hàng": "CÓ DẤU HIỆU ĐÁNG NGỜ",
            "Trúng thưởng đáng ngờ": "CÓ DẤU HIỆU ĐÁNG NGỜ",
            "Mã OTP hợp lệ": "CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ",
            "Thông báo nhà mạng": "CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ",
        }
        for label, status_text in expected_status.items():
            btn = next(b for b in at.button if b.label == label)
            btn.click().run()
            self.assertEqual(len(at.exception), 0)
            joined = "\n".join(m.value for m in at.markdown)
            self.assertIn(status_text, joined)
            self.assertNotIn("<a href", joined)
            self.assertIn("Decision Score:", joined)

        # Test exact mixed OTP + scam reward message through the UI
        mixed_msg = (
            "Ma OTP xac thuc GD la 482910, hieu luc 3 phut. "
            "Chi tiet GD: Chuyen khoan nhanh qua so TK, so tien 500.000 VND tren kenh Mobile cua dich vu VCB Digibank. "
            "Quy khach khong chia se OTP cho bat ky ai. "
            "Chuyển thêm 5.000.000 VND để nhận quà sắp gửi tới có giá trị hàng tỷ đồng."
        )
        at.text_area[0].set_value(mixed_msg).run()
        check_btn = next(b for b in at.button if b.label == "Kiểm tra tin nhắn")
        check_btn.click().run()
        self.assertEqual(len(at.exception), 0)
        joined_mixed = "\n".join(m.value for m in at.markdown)
        self.assertIn("CÓ DẤU HIỆU ĐÁNG NGỜ", joined_mixed)
        self.assertIn("Hai nguồn đánh giá chưa thống nhất", joined_mixed)
        self.assertIn("Yêu cầu chuyển tiền để nhận thưởng/quà", joined_mixed)

        # Click "Xóa nội dung" -> clears textarea and restores ready state
        clear_btn = next(b for b in at.button if b.label == "Xóa nội dung")
        clear_btn.click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.text_area[0].value, "")
        joined_after_clear = "\n".join(m.value for m in at.markdown)
        self.assertIn("Sẵn sàng kiểm tra tin nhắn", joined_after_clear)


if __name__ == "__main__":
    unittest.main()
