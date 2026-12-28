"""Unit tests for Vietnamese SMS preprocessing and matching normalization."""

from __future__ import annotations

import unicodedata
import unittest

from src.preprocessing import normalize_for_matching, preprocess_sms


class TestNormalizeForMatching(unittest.TestCase):
    def test_nfc_lowercase_and_whitespace(self) -> None:
        # Decomposed NFD string for "Tiếng Việt"
        nfd_text = unicodedata.normalize("NFD", "  Tiếng   Việt\n\tNhận   THƯỞNG  ")
        result = normalize_for_matching(nfd_text)
        self.assertEqual(result, "tiếng việt nhận thưởng")
        self.assertEqual(result, unicodedata.normalize("NFC", result))

    def test_does_not_replace_entities(self) -> None:
        msg = "Truy cập https://example.vn gọi 0912345678 nhận 500.000đ"
        self.assertEqual(
            normalize_for_matching(msg),
            "truy cập https://example.vn gọi 0912345678 nhận 500.000đ",
        )

    def test_empty_and_missing(self) -> None:
        self.assertEqual(normalize_for_matching(None), "")
        self.assertEqual(normalize_for_matching(float("nan")), "")
        self.assertEqual(normalize_for_matching("   \n\t  "), "")


class TestPreprocessSms(unittest.TestCase):
    def test_vietnamese_with_diacritics_and_nfd(self) -> None:
        nfd_msg = unicodedata.normalize("NFD", "Cảnh báo: Tài khoản của Quý khách cần xác thực!")
        cleaned = preprocess_sms(nfd_msg)
        self.assertEqual(cleaned, "cảnh báo: tài khoản của quý khách cần xác thực!")
        self.assertEqual(cleaned, unicodedata.normalize("NFC", cleaned))

    def test_vietnamese_without_diacritics(self) -> None:
        msg = "Quy khach vui long lien he tong dai de xac nhan."
        self.assertEqual(
            preprocess_sms(msg),
            "quy khach vui long lien he tong dai de xac nhan.",
        )

    def test_urls_and_email_preservation(self) -> None:
        msg = (
            "Truy cập https://viettel.vn/s/ftth. Hoặc http://bit.ly/abc, "
            "www.momo.vn/qua và vietcombank.vn-gll.top! Email: account@ezviz.com. "
            "Thuoc dac tri.Co mot cach khac hoac zalo.me/[NUMBER]"
        )
        cleaned = preprocess_sms(msg)
        self.assertEqual(
            cleaned,
            "truy cập [URL]. hoặc [URL], [URL] và [URL]! email: account@ezviz.com. "
            "thuoc dac tri.co mot cach khac hoac [URL][NUMBER]",
        )

    def test_phone_numbers_and_long_digits_without_over_replacing(self) -> None:
        msg = (
            "Gọi 0912345678, 0912.345.678, +84 912 345 678 hoặc 1800 8098. "
            "Mã OTP là 066595, STK 1400666102025. LH 198 hoặc 191, bấm *098# có 3GB (20%)."
        )
        cleaned = preprocess_sms(msg)
        self.assertEqual(
            cleaned,
            "gọi [NUMBER], [NUMBER], [NUMBER] hoặc [NUMBER]. "
            "mã otp là [NUMBER], stk [NUMBER]. lh 198 hoặc 191, bấm *098# có 3gb (20%).",
        )

    def test_money_formats_and_package_codes(self) -> None:
        msg = (
            "Gói ST30K giá 30.000đ/7 ngày hoặc 50k, hoàn 2,5 triệu, "
            "vay 5tr, nhận 1.000.000 VND, phí 500.000d và $100."
        )
        cleaned = preprocess_sms(msg)
        self.assertEqual(
            cleaned,
            "gói st30k giá [MONEY]/7 ngày hoặc [MONEY], hoàn [MONEY], "
            "vay [MONEY], nhận [MONEY], phí [MONEY] và [MONEY].",
        )

    def test_dates_and_times_without_breaking_ranges(self) -> None:
        msg = (
            "Hiệu lực từ 08h30 đến 14:30 ngày 31/08/2025, hết hạn 15/10. "
            "Đóng trước 1-2 tháng, hỗ trợ 24h theo TT 08/TT-BKHCN."
        )
        cleaned = preprocess_sms(msg)
        self.assertEqual(
            cleaned,
            "hiệu lực từ [TIME] đến [TIME] ngày [DATE], hết hạn [DATE]. "
            "đóng trước 1-2 tháng, hỗ trợ 24h theo tt 08/tt-bkhcn.",
        )

    def test_existing_placeholders_preserved(self) -> None:
        msg = "[TB] Quý khách có [MONEY] trong TK, hết hạn [DATE] lúc [TIME]. LH [NUMBER]."
        cleaned = preprocess_sms(msg)
        self.assertEqual(
            cleaned,
            "[TB] quý khách có [MONEY] trong tk, hết hạn [DATE] lúc [TIME]. lh [NUMBER].",
        )

    def test_extra_whitespace_and_newlines(self) -> None:
        msg = "  Xin   chào\r\n\nQuý   khách\t\tVui lòng   kiểm tra!  "
        self.assertEqual(preprocess_sms(msg), "xin chào quý khách vui lòng kiểm tra!")

    def test_empty_and_whitespace_only(self) -> None:
        self.assertEqual(preprocess_sms(""), "")
        self.assertEqual(preprocess_sms("   \n\t  "), "")
        self.assertEqual(preprocess_sms(None), "")
        self.assertEqual(preprocess_sms(float("nan")), "")

    def test_short_messages(self) -> None:
        self.assertEqual(preprocess_sms("p"), "p")
        self.assertEqual(preprocess_sms("Đang hop"), "đang hop")

    def test_consistency_and_idempotency(self) -> None:
        samples = [
            "Truy cập https://viettel.vn/pay/tt nạp 50k trước 14:30 ngày 31/08, gọi 0912345678.",
            "[TB] Mã OTP: 823164 hiệu lực [TIME]. Số tiền: [MONEY].",
            "Gói ST15K chỉ 15.000đ/3 ngày, 3GB/ngày.",
        ]
        for msg in samples:
            first = preprocess_sms(msg)
            second = preprocess_sms(first)
            self.assertEqual(first, second)
            self.assertEqual(first, preprocess_sms(msg))


if __name__ == "__main__":
    unittest.main()
