"""Rule-based contextual risk analyzer for Vietnamese SMS messages.

This module complements the ML model by detecting high-signal scam patterns
inside mixed messages (e.g., a legitimate OTP header followed by a scam call
to action). It:
- Never modifies `src.preprocessing.preprocess_sms()`.
- Supports both diacritic and accent-free Vietnamese text.
- Uses contextual combinations rather than single isolated keywords.
- Filters out negated security advisories (e.g., "không chia sẻ OTP").
- Never accesses external URLs or writes user SMS data anywhere.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List

from src.preprocessing import extract_sms_entities

# Split text into sentence/clause units without breaking decimals (5.000.000) or URLs
SENTENCE_SPLIT_RE = re.compile(r"(?<=[!?\n])|(?<=\.)\s+")
WHITESPACE_RE = re.compile(r"\s+")

# Security advisory / negation filter so valid warnings are not flagged
# Exclude conditional threat phrases such as "nếu không chuyển tiền..."
SECURITY_ADVISORY_RE = re.compile(
    r"(?:"
    r"(?<!\bneu )(?<!\bneu nhu )\b(?:tuyet doi )?khong (?:duoc |nen |bao gio )?"
    r"(?:chia se|cung cap|gui|doc|nhap|tiet lo|chuyen tien|chuyen khoan|nop tien|dong phi|bam vao|nhan vao|truy cap)\b"
    r"|\bkhuyen cao\b.*\bkhong\b"
    r"|\bse mat tien\b.*\bneu cung cap\b"
    r"|\bkhong goi dien(?: thoai)?(?: de)? yeu cau\b"
    r"|\bkhong yeu cau\b.*\b(?:otp|mat khau|chuyen tien|nop phat)\b"
    r")"
)

# Group A: Transfer money / pay fee to receive reward or gift
TRANSFER_ACTION_RE = re.compile(
    r"(?:"
    r"\b(?:chuyen|gui|nop|dong|thanh toan|dat coc|nap)"
    r"(?:\s+them|\s+truoc|\s+ngay|\s+gap){0,2}"
    r"(?:\s+[a-z0-9.,]+){0,3}\s+"
    r"(?:tien|khoan|phi|le phi|coc|vnd|dong|trieu|nghin|ngan|usd|d)\b"
    r"|\b(?:chuyen|gui|nop|dong|thanh toan|dat coc)\s+(?:them\s+)?(?:\d[\d.,]*\s*(?:d|vnd|k|tr|trieu|nghin|ngan|usd)?|\[money\])"
    r"|\b(?:nop|dong|thanh toan)\s+(?:phi|le phi|tien)\b"
    r"|\b(?:chuyen|gui)\s+(?:them\s+)?(?:tien|khoan)\b"
    r")"
)
REWARD_PURPOSE_RE = re.compile(
    r"(?:"
    r"\b(?:de|nham|moi)\s+(?:duoc\s+)?(?:nhan|kich hoat|lay|mo khoa|rut|hoan tat|xac nhan)"
    r"(?:\s+[a-z0-9]+){0,2}\s+"
    r"(?:qua|phan qua|qua tang|thuong|phan thuong|tien thuong|giai|giai thuong|voucher)\b"
    r"|\b(?:nhan|kich hoat|lay)\s+(?:qua|phan qua|qua tang|thuong|phan thuong|tien thuong|giai thuong)\b"
    r"|\b(?:trung thuong|trung giai)\b.*\b(?:nop|dong|thanh toan|chuyen)\b"
    r")"
)

# Group B: Explicit request to disclose OTP / password / card / secret info
SECRET_TARGET_RE = re.compile(
    r"\b(?:ma otp|otp|mat khau|password|ma pin|pin|cvv|so the|thong tin the|thong tin tai khoan|ma xac thuc|ma xac nhan)\b"
)
SECRET_REQUEST_VERB_RE = re.compile(
    r"(?:"
    r"\b(?:gui|nhap|doc|cung cap|chup|dien|chia se|tra loi|soan|chuyen)\b"
    r"|\b(?:vui long|hay|de nghi|yeu cau|can)\b.*\b(?:otp|mat khau|password|pin|cvv|thong tin the|ma xac thuc)\b"
    r")"
)
SECRET_CHANNEL_OR_URGENCY_RE = re.compile(
    r"\b(?:cho nhan vien|nhan vien|zalo|telegram|qua link|duong link|lien ket|tai day|ngay|gap|khan cap|de huy|de mo khoa|de xac minh|de nhan)\b"
)

# Group C: URL combined with suspicious action/context
URL_HIGH_CONTEXT_RE = re.compile(
    r"(?:"
    r"\b(?:tai khoan|the|tk)\b.*\b(?:bi khoa|tam khoa|tam ngung|het hieu luc|bi chan|dang nhap tren thiet bi khac|giao dich la|nuoc ngoai|xam nhap)\b"
    r"|\b(?:trung giai|trung thuong|nhan qua|qua tri an|nhan thuong|phan thuong)\b"
    r"|\b(?:nhap|cung cap|xac minh|doi|sua doi)\b.*\b(?:otp|mat khau|password|ma pin|thong tin the)\b"
    r"|\b(?:nop phi|dong phi|thanh toan phi|huy giao dich|mo khoa tai khoan|hoan tra)\b"
    r")"
)
URL_MEDIUM_ACTION_RE = re.compile(
    r"\b(?:truy cap ngay|dang nhap ngay|xac nhan ngay|xac minh ngay|bam ngay|cap nhat gap|click ngay)\b"
)
TRUSTED_PROMO_CONTEXT_RE = re.compile(
    r"\b(?:viettel\.vn|vinaphone\.com\.vn|mobifone\.vn|vietnamobile\.com\.vn|momo\.vn|dichvucong\.gov\.vn|dichvucong\.bocongan\.gov\.vn)\b"
)

# Group D: Legal/account threat combined with payment demand
THREAT_RE = re.compile(
    r"\b(?:"
    r"cong an|phong phap ly|co quan chuc nang|toa an|khoi to|trieu tap|"
    r"niem phong|chiem doat tai san|blhs|bo hinh su|canh cao lan cuoi|"
    r"toan bo danh ba|thong bao.*danh ba|no xau|xu ly phap luat|"
    r"tam giu|bi bat|dong bang tai khoan|khoa tai khoan|thu hoi tai khoan"
    r")\b"
)
PAYMENT_DEMAND_RE = re.compile(
    r"\b(?:"
    r"thanh toan gap|thanh toan hom nay|thanh toan ngay|thanh toan trong|"
    r"nop phat|nop tien|chuyen tien|chuyen gap|chuyen khoan|dong tien|"
    r"chuyen vao stk|vao stk|vao tk|tra no|lo viec gap"
    r")\b"
)


def _strip_accents(text: str) -> str:
    """Convert Vietnamese text to accent-free lowercase for rule matching only."""
    nfc = unicodedata.normalize("NFC", str(text))
    nfd = unicodedata.normalize("NFD", nfc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    no_marks = no_marks.replace("đ", "d").replace("Đ", "D")
    return WHITESPACE_RE.sub(" ", no_marks.lower()).strip()


def _split_clauses(text: str) -> List[str]:
    nfc = unicodedata.normalize("NFC", str(text))
    parts = [WHITESPACE_RE.sub(" ", p).strip() for p in SENTENCE_SPLIT_RE.split(nfc)]
    return [p for p in parts if p]


def _is_security_advisory(norm_clause: str) -> bool:
    return bool(SECURITY_ADVISORY_RE.search(norm_clause))


def _trim_excerpt(clause: str, max_len: int = 180) -> str:
    s = clause.strip()
    return s if len(s) <= max_len else s[: max_len - 3].rstrip() + "..."


def analyze_risk(raw_sms: Any) -> Dict[str, Any]:
    """Analyze a raw Vietnamese SMS for contextual scam/risk indicators.

    Returns a dictionary containing `risk_level` ("high" | "medium" | "none"),
    counts, detailed `findings`, and an honest `disclaimer`.
    """
    if raw_sms is None or not str(raw_sms).strip():
        return {
            "risk_level": "none",
            "high_risk_count": 0,
            "medium_risk_count": 0,
            "findings": [],
            "disclaimer": (
                "Bộ quy tắc ngữ cảnh chỉ bổ sung phát hiện các tổ hợp rủi ro phổ biến, "
                "không thể bao quát toàn bộ mọi hình thức lừa đảo."
            ),
        }

    raw_text = str(raw_sms)
    clauses = _split_clauses(raw_text)
    entities = extract_sms_entities(raw_text)
    urls = entities.get("urls", [])

    findings: List[Dict[str, str]] = []
    seen_groups = set()

    def _add_finding(
        group_code: str,
        group_name: str,
        severity: str,
        reason: str,
        excerpt: str,
    ) -> None:
        if group_code in seen_groups:
            return
        seen_groups.add(group_code)
        findings.append(
            {
                "group_code": group_code,
                "group_name": group_name,
                "severity": severity,
                "reason": reason,
                "matched_excerpt": _trim_excerpt(excerpt),
            }
        )

    non_advisory_norm_clauses: List[str] = []
    non_advisory_raw_clauses: List[str] = []

    for clause in clauses:
        norm = _strip_accents(clause)
        advisory = _is_security_advisory(norm)

        # Group A: Transfer money / pay fee to receive reward or gift
        if not advisory and TRANSFER_ACTION_RE.search(norm) and REWARD_PURPOSE_RE.search(norm):
            _add_finding(
                group_code="transfer_for_reward",
                group_name="Yêu cầu chuyển tiền để nhận thưởng/quà",
                severity="high",
                reason="Phát hiện tổ hợp yêu cầu chuyển tiền, nộp hoặc thanh toán phí để nhận quà/tiền thưởng.",
                excerpt=clause,
            )

        if advisory:
            continue

        non_advisory_norm_clauses.append(norm)
        non_advisory_raw_clauses.append(clause)

        # Group B: Explicit request to provide secret info (OTP, password, PIN, card)
        if (
            SECRET_TARGET_RE.search(norm)
            and SECRET_REQUEST_VERB_RE.search(norm)
            and SECRET_CHANNEL_OR_URGENCY_RE.search(norm)
        ):
            _add_finding(
                group_code="secret_info_request",
                group_name="Yêu cầu cung cấp thông tin bí mật",
                severity="high",
                reason="Phát hiện dấu hiệu yêu cầu đọc, gửi hoặc nhập OTP/mật khẩu/thông tin thẻ qua kênh hoặc tình huống khẩn cấp.",
                excerpt=clause,
            )

    # Group D: Legal/account threat combined with payment demand across non-advisory text
    combined_norm = " ".join(non_advisory_norm_clauses)
    if combined_norm and THREAT_RE.search(combined_norm) and PAYMENT_DEMAND_RE.search(combined_norm):
        matched_clause = next(
            (c for c, n in zip(non_advisory_raw_clauses, non_advisory_norm_clauses) if PAYMENT_DEMAND_RE.search(n) or THREAT_RE.search(n)),
            raw_text,
        )
        _add_finding(
            group_code="threat_with_payment",
            group_name="Đe dọa pháp lý hoặc khóa tài khoản kèm yêu cầu thanh toán",
            severity="high",
            reason="Phát hiện tổ hợp ngôn từ đe dọa pháp lý/công an/khóa tài khoản đi kèm yêu cầu chuyển tiền hoặc thanh toán gấp.",
            excerpt=matched_clause,
        )

    # Group C: URL combined with suspicious behavior/context (never just URL alone)
    if urls and non_advisory_norm_clauses:
        full_norm = _strip_accents(raw_text)
        has_trusted_domain = bool(TRUSTED_PROMO_CONTEXT_RE.search(full_norm))
        url_clause = next(
            (c for c, n in zip(non_advisory_raw_clauses, non_advisory_norm_clauses) if URL_HIGH_CONTEXT_RE.search(n) or URL_MEDIUM_ACTION_RE.search(n)),
            raw_text,
        )
        if URL_HIGH_CONTEXT_RE.search(combined_norm) and not has_trusted_domain:
            _add_finding(
                group_code="url_with_action_combo",
                group_name="Đường dẫn kèm yêu cầu rủi ro cao",
                severity="high",
                reason="Phát hiện đường dẫn đi kèm yêu cầu đăng nhập/xác minh thông tin, khóa tài khoản, trúng thưởng hoặc đóng phí.",
                excerpt=url_clause,
            )
        elif URL_MEDIUM_ACTION_RE.search(combined_norm) and not has_trusted_domain:
            _add_finding(
                group_code="url_with_action_combo",
                group_name="Đường dẫn kèm yêu cầu hành động khẩn cấp",
                severity="medium",
                reason="Phát hiện đường dẫn đi kèm lời kêu gọi thao tác gấp; nên kiểm tra tên miền chính thức trước khi mở.",
                excerpt=url_clause,
            )

    high_count = sum(1 for f in findings if f["severity"] == "high")
    medium_count = sum(1 for f in findings if f["severity"] == "medium")

    if high_count > 0:
        risk_level = "high"
    elif medium_count > 0:
        risk_level = "medium"
    else:
        risk_level = "none"

    return {
        "risk_level": risk_level,
        "high_risk_count": high_count,
        "medium_risk_count": medium_count,
        "findings": findings,
        "disclaimer": (
            "Bộ quy tắc ngữ cảnh chỉ bổ sung phát hiện các tổ hợp rủi ro phổ biến, "
            "không thể bao quát toàn bộ mọi hình thức lừa đảo."
        ),
    }
