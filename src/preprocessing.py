"""Text normalization and preprocessing utilities for Vietnamese SMS messages.

This module intentionally separates:
1. `normalize_for_matching`: lightweight normalization (NFC + lower + whitespace)
   used exclusively to detect exact/normalized duplicates and label conflicts.
2. `preprocess_sms`: full feature-oriented text normalization (preserving Vietnamese
   diacritics, existing placeholders, and meaningful short numbers/keywords)
   shared identically across model training and Streamlit inference.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, List

# Match existing uppercase bracket placeholders already present in the dataset,
# e.g., [MONEY], [NUMBER], [TIME], [DATE], [URL], [TB], [QC], [NAME], [POINT].
EXISTING_PLACEHOLDER_RE = re.compile(r"\[[A-Z][A-Z0-9_]*\]")

# Match URLs (http/https, www.*, and bare domains with common TLDs; excludes emails).
URL_RE = re.compile(
    r"(?:"
    r"https?://[^\s<>\"'\)\]\x00]+"
    r"|\bwww\.[^\s<>\"'\)\]\x00]+"
    r"|(?<![@\w/.-])(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+"
    r"(?:vn|com|net|org|edu|gov|io|top|xyz|info|biz|site|online|vip|club|shop|link|me|cc|co|app|pro|asia|store)"
    r"(?:/[^\s<>\"'\)\]\x00]*)?(?![\w@.-])"
    r")",
    flags=re.IGNORECASE,
)
BARE_SENTENCE_JOIN_RE = re.compile(r"[a-z]\.[A-Z][a-z]+$")

# Match currency amounts while avoiding package names such as ST30K / ST15K / ST5K.
MONEY_DOLLAR_RE = re.compile(
    r"(?<![A-Za-z0-9_])\$\s*\d+(?:[.,]\d+)*(?![A-Za-z0-9_])"
)
MONEY_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)*\s*"
    r"(?:vnđ|vnd|đồng|dong|đ|triệu|trieu|tr|tỷ|ty|nghìn|nghin|ngàn|ngan|k|usd)"
    r"(?![A-Za-zÀ-ỹ0-9])",
    flags=re.IGNORECASE,
)
MONEY_THOUSANDS_D_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d{1,3}(?:[.,]\d{3})+d(?![A-Za-zÀ-ỹ0-9])",
    flags=re.IGNORECASE,
)
MONEY_PER_UNIT_D_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)?d(?=/(?:ngay|ngày|thang|tháng|phut|phút|sms|tin))",
    flags=re.IGNORECASE,
)

# Match unambiguous dates: full dd/mm/yyyy (or -, .), ISO yyyy-mm-dd, and contextual dd/mm.
DATE_FULL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:0?[1-9]|[12]\d|3[01])[/.-](?:0?[1-9]|1[0-2])[/.-](?:19|20)\d{2}(?![A-Za-z0-9_])"
)
DATE_ISO_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:19|20)\d{2}[/-](?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01])(?![A-Za-z0-9_])"
)
DATE_CONTEXT_SHORT_RE = re.compile(
    r"\b(ngày|ngay|hạn|han|trước|truoc|đến|den|từ|tu)\s+"
    r"(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2])(?![A-Za-z0-9_/-]|\.\d)",
    flags=re.IGNORECASE,
)

# Match unambiguous times: HH:MM(:SS) or HHhMM (does not match standalone '24h').
TIME_COLON_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?![A-Za-z0-9_])"
)
TIME_H_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[01]?\d|2[0-3])h[0-5]\d(?![A-Za-zÀ-ỹ0-9_])",
    flags=re.IGNORECASE,
)

# Match Vietnamese phone numbers, 1800/1900 hotlines, and standalone >=6-digit IDs/OTPs.
PHONE_VN_RE = re.compile(
    r"(?<![A-Za-z0-9_+])(?:\(\+84\)|(?:\+|00)?84|0)(?:[\s.-]?\d){8,10}(?![A-Za-z0-9_])"
)
HOTLINE_RE = re.compile(
    r"(?<![A-Za-z0-9_])1[89]00(?:[\s.-]?\d){4,6}(?![A-Za-z0-9_])"
)
LONG_DIGITS_RE = re.compile(
    r"(?<![A-Za-z0-9_*])\d{6,}(?![A-Za-z0-9_#])"
)

WHITESPACE_RE = re.compile(r"\s+")
URL_TRAILING_PUNCT = ".,;!?):]"


def _is_missing(text: Any) -> bool:
    if text is None:
        return True
    if isinstance(text, float) and math.isnan(text):
        return True
    return str(text).lower() == "nan" and isinstance(text, float)


def normalize_for_matching(text: Any) -> str:
    """Normalize SMS text using only Unicode NFC, lowercasing, and collapsed whitespace.

    Use this function strictly for duplicate detection and cross-split overlap checks.
    Do NOT replace URLs, phone numbers, or currency entities here.
    """
    if _is_missing(text):
        return ""
    normalized = unicodedata.normalize("NFC", str(text))
    normalized = normalized.lower()
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def _stash_token(stash: List[str], value: str) -> str:
    idx = len(stash)
    stash.append(value)
    return f"\x00ph_{idx}\x00"


def _preprocess_with_counts(text: Any) -> tuple[str, Dict[str, int]]:
    """Run SMS preprocessing and return both cleaned text and entity replacement counts."""
    counts = {"[URL]": 0, "[MONEY]": 0, "[DATE]": 0, "[TIME]": 0, "[NUMBER]": 0}
    if _is_missing(text):
        return "", counts

    # 1. Normalize Unicode to NFC and collapse line breaks / repeated whitespace.
    cleaned = unicodedata.normalize("NFC", str(text))
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return "", counts

    stash: List[str] = []

    # 2. Protect existing dataset placeholders such as [MONEY], [NUMBER], [TB], [QC].
    def _protect_existing(match: re.Match[str]) -> str:
        return _stash_token(stash, match.group(0))

    cleaned = EXISTING_PLACEHOLDER_RE.sub(_protect_existing, cleaned)

    # 3a. Replace URLs with [URL], preserving trailing sentence punctuation.
    def _replace_url(match: re.Match[str]) -> str:
        raw_url = match.group(0)
        stripped = raw_url.rstrip(URL_TRAILING_PUNCT)
        trailing = raw_url[len(stripped):]
        if not stripped:
            return raw_url
        # Avoid false positives like "tri.Co" (missing space after a period before a capitalized word)
        lower_stripped = stripped.lower()
        if (
            not lower_stripped.startswith(("http://", "https://", "www."))
            and "/" not in stripped
            and BARE_SENTENCE_JOIN_RE.search(stripped)
        ):
            return raw_url
        counts["[URL]"] += 1
        return _stash_token(stash, "[URL]") + trailing

    cleaned = URL_RE.sub(_replace_url, cleaned)

    # 3b. Replace currency expressions with [MONEY].
    def _replace_money(match: re.Match[str]) -> str:
        counts["[MONEY]"] += 1
        return _stash_token(stash, "[MONEY]")

    for pattern in (MONEY_DOLLAR_RE, MONEY_UNIT_RE, MONEY_THOUSANDS_D_RE, MONEY_PER_UNIT_D_RE):
        cleaned = pattern.sub(_replace_money, cleaned)

    # 3c. Replace unambiguous dates with [DATE].
    def _replace_date(match: re.Match[str]) -> str:
        counts["[DATE]"] += 1
        return _stash_token(stash, "[DATE]")

    def _replace_context_date(match: re.Match[str]) -> str:
        counts["[DATE]"] += 1
        keyword = match.group(1)
        return f"{keyword} {_stash_token(stash, '[DATE]')}"

    cleaned = DATE_FULL_RE.sub(_replace_date, cleaned)
    cleaned = DATE_ISO_RE.sub(_replace_date, cleaned)
    cleaned = DATE_CONTEXT_SHORT_RE.sub(_replace_context_date, cleaned)

    # 3d. Replace unambiguous times with [TIME].
    def _replace_time(match: re.Match[str]) -> str:
        counts["[TIME]"] += 1
        return _stash_token(stash, "[TIME]")

    cleaned = TIME_COLON_RE.sub(_replace_time, cleaned)
    cleaned = TIME_H_RE.sub(_replace_time, cleaned)

    # 3e. Replace phone numbers, 1800/1900 hotlines, and >=6-digit sequences with [NUMBER].
    def _replace_number(match: re.Match[str]) -> str:
        counts["[NUMBER]"] += 1
        return _stash_token(stash, "[NUMBER]")

    cleaned = PHONE_VN_RE.sub(_replace_number, cleaned)
    cleaned = HOTLINE_RE.sub(_replace_number, cleaned)
    cleaned = LONG_DIGITS_RE.sub(_replace_number, cleaned)

    # 4. Lowercase remaining natural-language Vietnamese text while keeping diacritics.
    cleaned = cleaned.lower()

    # 5. Restore protected uppercase placeholders and normalize final whitespace.
    for idx, token_value in enumerate(stash):
        cleaned = cleaned.replace(f"\x00ph_{idx}\x00", token_value)

    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned, counts


def preprocess_sms(text: Any) -> str:
    """Preprocess a Vietnamese SMS message consistently for ML training and inference.

    Steps:
    1. Normalize Unicode to NFC and collapse newlines/extra whitespace.
    2. Preserve existing uppercase placeholders (e.g., [MONEY], [NUMBER], [TB]).
    3. Normalize URLs -> [URL], currency -> [MONEY], unambiguous dates -> [DATE],
       unambiguous times -> [TIME], and phone numbers / >=6-digit sequences -> [NUMBER].
    4. Lowercase text while preserving Vietnamese diacritics, punctuation, and
       meaningful short numbers/codes (e.g., 198, 191, ST30K, 3GB, 20%, 24h).
    """
    cleaned, _ = _preprocess_with_counts(text)
    return cleaned


def count_entity_replacements(text: Any) -> Dict[str, int]:
    """Count entity placeholder replacements performed by `preprocess_sms` on `text`."""
    _, counts = _preprocess_with_counts(text)
    return counts


def extract_sms_entities(raw_sms: Any) -> Dict[str, Any]:
    """Extract URLs, phone numbers, money amounts, and cleaned text from a raw SMS.

    Reuses the exact Regex definitions from this module in read-only mode without
    modifying `preprocess_sms()` behavior or accessing external URLs.
    """
    if _is_missing(raw_sms):
        return {
            "urls": [],
            "phone_numbers": [],
            "money_amounts": [],
            "cleaned_message": "",
        }

    normalized = unicodedata.normalize("NFC", str(raw_sms))
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    if not normalized:
        return {
            "urls": [],
            "phone_numbers": [],
            "money_amounts": [],
            "cleaned_message": "",
        }

    # Mask existing dataset placeholders so regex extraction does not hit inside [TAG]
    working = EXISTING_PLACEHOLDER_RE.sub(lambda m: f"\x00ph_{len(m.group(0))}\x00", normalized)

    urls: List[str] = []

    def _collect_url(match: re.Match[str]) -> str:
        raw_url = match.group(0)
        stripped = raw_url.rstrip(URL_TRAILING_PUNCT)
        trailing = raw_url[len(stripped):]
        if not stripped:
            return raw_url
        lower_stripped = stripped.lower()
        if (
            not lower_stripped.startswith(("http://", "https://", "www."))
            and "/" not in stripped
            and BARE_SENTENCE_JOIN_RE.search(stripped)
        ):
            return raw_url
        urls.append(stripped)
        return "\x00url\x00" + trailing

    working = URL_RE.sub(_collect_url, working)

    money_matches: List[tuple[int, str]] = []
    for pattern in (MONEY_DOLLAR_RE, MONEY_UNIT_RE, MONEY_THOUSANDS_D_RE, MONEY_PER_UNIT_D_RE):
        def _collect_money(match: re.Match[str], collected: List[tuple[int, str]] = money_matches) -> str:
            val = match.group(0).strip()
            collected.append((match.start(), val))
            return " " * len(match.group(0))

        working = pattern.sub(_collect_money, working)

    money_amounts = [
        val for _, val in sorted(money_matches, key=lambda item: item[0])
    ]

    phone_matches: List[tuple[int, str]] = []
    for pattern in (PHONE_VN_RE, HOTLINE_RE):
        def _collect_phone(match: re.Match[str], collected: List[tuple[int, str]] = phone_matches) -> str:
            val = match.group(0).strip()
            collected.append((match.start(), val))
            return " " * len(match.group(0))

        working = pattern.sub(_collect_phone, working)

    phone_numbers = [
        val for _, val in sorted(phone_matches, key=lambda item: item[0])
    ]

    return {
        "urls": list(dict.fromkeys(urls)),
        "phone_numbers": list(dict.fromkeys(phone_numbers)),
        "money_amounts": list(dict.fromkeys(money_amounts)),
        "cleaned_message": preprocess_sms(raw_sms),
    }
