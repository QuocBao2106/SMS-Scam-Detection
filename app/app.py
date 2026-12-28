"""SMS Guard v2 — Trợ lý kiểm tra tin nhắn SMS tiếng Việt đáng ngờ (100% xử lý cục bộ)."""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictor import SAMPLE_SMS_MESSAGES, SMSPredictor, load_predictor

st.set_page_config(
    page_title="SMS Guard – Trợ lý kiểm tra tin nhắn đáng ngờ",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="36" height="36" rx="9" fill="#0F172A"/>
  <path d="M18 6.5L8.5 10.7V17.4C8.5 23.1 12.55 28.4 18 29.8C23.45 28.4 27.5 23.1 27.5 17.4V10.7L18 6.5Z" stroke="#60A5FA" stroke-width="2" fill="#1E293B"/>
  <path d="M14.2 18.2L16.9 20.9L22.2 15.2" stroke="#F8FAFC" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

STATUS_ICONS = {
    "suspicious": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#B91C1C" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "review": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#B45309" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/>'
        '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    ),
    "normal": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#15803D" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="M9 12l2 2 4-4"/></svg>'
    ),
}

READY_SVG = """
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#1D4ED8" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
  <path d="M9.5 12l1.8 1.8 3.4-3.6"/>
</svg>
"""


@st.cache_resource
def get_predictor() -> SMSPredictor:
    """Load the trained SMS model Pipeline once into memory (no SMS data cached)."""
    return load_predictor()


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        /* Ẩn sidebar và header/toolbar mặc định của Streamlit */
        section[data-testid="stSidebar"],
        div[data-testid="stSidebarCollapsedControl"],
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"] {
            display: none !important;
        }
        #MainMenu, footer {
            visibility: hidden;
        }
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #0F172A;
        }
        .stApp {
            background-color: #F4F6FA;
        }
        .block-container {
            max-width: 1160px !important;
            padding-top: 1.05rem !important;
            padding-bottom: 1.75rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            margin: 0 auto !important;
        }

        /* Compact Modern SaaS Header */
        .sg-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.72rem 1.15rem;
            margin-bottom: 1rem;
        }
        .sg-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            min-width: 0;
        }
        .sg-brand-text {
            display: flex;
            flex-direction: column;
            min-width: 0;
        }
        .sg-brand-name {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            letter-spacing: -0.01em;
        }
        .sg-brand-desc {
            font-size: 0.83rem;
            color: #475569;
            line-height: 1.25;
        }
        .sg-privacy-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.78rem;
            font-weight: 500;
            color: #1E3A8A;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.28rem 0.72rem;
            white-space: nowrap;
        }
        .sg-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #15803D;
            display: inline-block;
            flex-shrink: 0;
        }

        /* Column headers */
        .sg-pane-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.45rem;
        }
        .sg-pane-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.005em;
        }
        .sg-pane-hint {
            font-size: 0.8rem;
            color: #64748B;
        }
        .sg-char-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.8rem;
            color: #64748B;
            margin-top: -0.35rem;
            margin-bottom: 0.55rem;
        }
        .sg-samples-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #475569;
            margin: 0.55rem 0 0.25rem 0;
        }

        /* Input styling */
        div[data-testid="stTextArea"] textarea {
            background: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
            font-size: 0.92rem !important;
            line-height: 1.5 !important;
            color: #0F172A !important;
            padding: 0.75rem 0.85rem !important;
        }
        div[data-testid="stTextArea"] textarea:focus {
            border-color: #1D4ED8 !important;
            box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.14) !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
            color: #FFFFFF;
            font-weight: 600;
            font-size: 0.9rem;
            border-radius: 9px;
            padding: 0.45rem 0.9rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1E40AF;
            border-color: #1E40AF;
        }
        div.stButton > button[kind="secondary"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            color: #1E293B;
            font-weight: 500;
            font-size: 0.84rem;
            border-radius: 9px;
            padding: 0.36rem 0.7rem;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #94A3B8;
            background-color: #F8FAFC;
        }

        /* Right pane: Ready state */
        .sg-ready-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.35rem 1.3rem;
        }
        .sg-ready-top {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.65rem;
        }
        .sg-ready-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
        }
        .sg-ready-desc {
            font-size: 0.88rem;
            color: #475569;
            line-height: 1.5;
            margin: 0 0 0.85rem 0;
        }
        .sg-step-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.6rem;
        }
        .sg-step-item {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 9px;
            padding: 0.65rem 0.75rem;
        }
        .sg-step-kicker {
            font-size: 0.73rem;
            font-weight: 700;
            color: #1D4ED8;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.15rem;
        }
        .sg-step-body {
            font-size: 0.82rem;
            color: #334155;
            line-height: 1.4;
        }

        /* Right pane: Result state */
        .sg-result-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            overflow: hidden;
        }
        .sg-verdict-banner {
            display: flex;
            align-items: flex-start;
            gap: 0.65rem;
            padding: 0.85rem 1.05rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .sg-verdict-suspicious {
            background: #FEF2F2;
            border-bottom-color: #FECACA;
        }
        .sg-verdict-review {
            background: #FFFBEB;
            border-bottom-color: #FDE68A;
        }
        .sg-verdict-normal {
            background: #F0FDF4;
            border-bottom-color: #BBF7D0;
        }
        .sg-verdict-title {
            font-size: 1.06rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0 0 0.2rem 0;
        }
        .sg-txt-suspicious { color: #B91C1C; }
        .sg-txt-review { color: #B45309; }
        .sg-txt-normal { color: #15803D; }
        .sg-verdict-reason {
            font-size: 0.83rem;
            color: #334155;
            line-height: 1.42;
            margin: 0;
        }
        .sg-result-body {
            padding: 0.85rem 1.05rem;
        }
        .sg-sources-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.6rem;
            margin-bottom: 0.7rem;
        }
        .sg-source-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 9px;
            padding: 0.6rem 0.75rem;
        }
        .sg-source-box-warn {
            background: #FFFBEB;
            border-color: #FDE68A;
        }
        .sg-source-label {
            font-size: 0.72rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.2rem;
        }
        .sg-source-val {
            font-size: 0.86rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.3;
            margin-bottom: 0.15rem;
        }
        .sg-source-sub {
            font-size: 0.78rem;
            color: #475569;
            line-height: 1.35;
        }
        .sg-findings-list {
            margin: 0 0 0.7rem 0;
            padding: 0;
        }
        .sg-finding-item {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 3.5px solid #B91C1C;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.42rem;
            font-size: 0.82rem;
            color: #1E293B;
            line-height: 1.42;
        }
        .sg-finding-med {
            background: #FFFBEB;
            border-color: #FDE68A;
            border-left-color: #D97706;
        }
        .sg-finding-excerpt {
            display: block;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.76rem;
            color: #475569;
            margin-top: 0.2rem;
            word-break: break-word;
        }
        .sg-rec-title {
            font-size: 0.76rem;
            font-weight: 700;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin: 0.25rem 0 0.3rem 0;
        }
        .sg-rec-list {
            margin: 0;
            padding-left: 1.1rem;
            font-size: 0.82rem;
            color: #334155;
            line-height: 1.45;
        }
        .sg-rec-list li {
            margin-bottom: 0.24rem;
        }
        .sg-disagree-pill {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 600;
            color: #92400E;
            background: #FEF3C7;
            border: 1px solid #FCD34D;
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            margin-bottom: 0.35rem;
        }

        /* Bottom section: extracted entities */
        .sg-divider {
            border-top: 1px solid #E2E8F0;
            margin: 0.95rem 0 0.75rem 0;
        }
        .sg-sub-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.5rem;
        }
        .sg-entity-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.72rem 0.9rem;
            height: 100%;
            margin-bottom: 0.5rem;
        }
        .sg-entity-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 0.35rem;
        }
        .sg-entity-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .sg-entity-note {
            font-size: 0.73rem;
            color: #64748B;
        }
        .sg-entity-empty {
            font-size: 0.84rem;
            color: #94A3B8;
            font-style: italic;
        }
        .sg-entity-static {
            display: block;
            background: #F1F5F9;
            color: #0F172A;
            border: 1px solid #E2E8F0;
            border-radius: 7px;
            padding: 0.3rem 0.5rem;
            margin-bottom: 0.28rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82rem;
            word-break: break-all;
            white-space: pre-wrap;
        }
        .sg-clean-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82rem;
            color: #1E293B;
            word-break: break-word;
            white-space: pre-wrap;
            margin-bottom: 0.55rem;
        }
        .sg-footer {
            margin-top: 1.15rem;
            padding-top: 0.65rem;
            border-top: 1px solid #E2E8F0;
            font-size: 0.79rem;
            color: #64748B;
            text-align: center;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.75rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }
            .sg-topbar {
                flex-direction: column;
                align-items: flex-start;
                gap: 0.55rem;
                padding: 0.75rem 0.9rem;
            }
            .sg-privacy-badge {
                white-space: normal;
                font-size: 0.76rem;
            }
            .sg-step-grid,
            .sg-sources-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    if "sms_input" not in st.session_state:
        st.session_state["sms_input"] = ""
    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None
    if "validation_warning" not in st.session_state:
        st.session_state["validation_warning"] = ""


def _run_analysis(raw_sms: str) -> None:
    if not raw_sms or not raw_sms.strip():
        st.session_state["analysis_result"] = None
        st.session_state["validation_warning"] = (
            "Vui lòng nhập hoặc dán nội dung tin nhắn SMS trước khi kiểm tra."
        )
        return
    predictor = get_predictor()
    try:
        st.session_state["analysis_result"] = predictor.predict_one(raw_sms)
        st.session_state["validation_warning"] = ""
    except ValueError as err:
        st.session_state["analysis_result"] = None
        st.session_state["validation_warning"] = str(err)


def _select_sample_callback(sample_text: str) -> None:
    st.session_state["sms_input"] = sample_text
    _run_analysis(sample_text)


def _clear_callback() -> None:
    st.session_state["sms_input"] = ""
    st.session_state["analysis_result"] = None
    st.session_state["validation_warning"] = ""


def _render_entity_card(title: str, items: List[str], note: str = "") -> str:
    note_html = f'<span class="sg-entity-note">{html.escape(note)}</span>' if note else ""
    if items:
        body_html = "".join(
            f'<code class="sg-entity-static">{html.escape(item)}</code>' for item in items
        )
    else:
        body_html = '<div class="sg-entity-empty">Không phát hiện</div>'
    return (
        '<div class="sg-entity-card">'
        f'<div class="sg-entity-head"><span class="sg-entity-title">{html.escape(title)}</span>{note_html}</div>'
        f"{body_html}"
        "</div>"
    )


def _render_left_column() -> None:
    st.markdown(
        '<div class="sg-pane-head">'
        '<span class="sg-pane-title">Nhập tin nhắn SMS</span>'
        '<span class="sg-pane-hint">Dán toàn bộ nội dung nhận được</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.text_area(
        label="Nội dung tin nhắn SMS cần kiểm tra",
        key="sms_input",
        height=155,
        placeholder="Sao chép và dán nội dung tin nhắn SMS tiếng Việt (có dấu hoặc không dấu) tại đây...",
        label_visibility="collapsed",
    )

    char_count = len(st.session_state.get("sms_input", ""))
    st.markdown(
        '<div class="sg-char-row">'
        "<span>Hỗ trợ tiếng Việt có dấu và không dấu</span>"
        f"<span>Số ký tự: {char_count}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    act_col1, act_col2 = st.columns([2.6, 1.2], gap="small")
    with act_col1:
        check_clicked = st.button(
            "Kiểm tra tin nhắn",
            type="primary",
            use_container_width=True,
        )
    with act_col2:
        st.button(
            "Xóa nội dung",
            type="secondary",
            use_container_width=True,
            on_click=_clear_callback,
        )

    if check_clicked:
        _run_analysis(st.session_state.get("sms_input", ""))

    if st.session_state.get("validation_warning"):
        st.warning(st.session_state["validation_warning"])

    st.markdown('<div class="sg-samples-label">Tin nhắn mẫu thử nhanh</div>', unsafe_allow_html=True)
    r1 = st.columns(2, gap="small")
    r2 = st.columns(2, gap="small")
    for col, sample in zip([r1[0], r1[1], r2[0], r2[1]], SAMPLE_SMS_MESSAGES):
        with col:
            st.button(
                sample["button_label"],
                key=f"sample_{sample['id']}",
                use_container_width=True,
                on_click=_select_sample_callback,
                args=(sample["text"],),
            )


def _render_right_column(result: Dict[str, Any] | None) -> None:
    st.markdown(
        '<div class="sg-pane-head">'
        '<span class="sg-pane-title">Kết quả phân tích</span>'
        '<span class="sg-pane-hint">Mô hình học máy + Phân tích dấu hiệu rủi ro</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    if result is None:
        st.markdown(
            '<div class="sg-ready-card">'
            f'<div class="sg-ready-top">{READY_SVG}<span class="sg-ready-title">Sẵn sàng kiểm tra tin nhắn</span></div>'
            '<p class="sg-ready-desc">'
            "Dán tin nhắn ở cột bên trái hoặc chọn một tin nhắn mẫu để hệ thống đánh giá theo hai lớp "
            "độc lập và hiển thị khuyến nghị ngay tại đây."
            "</p>"
            '<div class="sg-step-grid">'
            '<div class="sg-step-item">'
            '<div class="sg-step-kicker">Lớp 1 • Học máy</div>'
            '<div class="sg-step-body">Phân loại văn bản bằng TF-IDF ký tự kết hợp LinearSVC đã kiểm định.</div>'
            "</div>"
            '<div class="sg-step-item">'
            '<div class="sg-step-kicker">Lớp 2 • Ngữ cảnh</div>'
            '<div class="sg-step-body">Rà soát các tổ hợp rủi ro trong tin nhắn hỗn hợp (chuyển tiền nhận quà, đòi OTP, đe dọa...).</div>'
            "</div>"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    status_key = result["combined_status_key"]
    status_text = result["combined_status_text"]
    reason_text = result["combined_reason"]
    icon_svg = STATUS_ICONS.get(status_key, STATUS_ICONS["review"])

    ml_status = result.get("ml_status_text", result["ui_status_text"])
    margin_band = result.get("margin_band")
    ml_sub = f"Khoảng cách đến ranh giới phân loại: {margin_band['label']}" if margin_band else ""

    risk = result.get("risk_analysis", {})
    risk_level = risk.get("risk_level", "none")
    findings = risk.get("findings", [])
    if risk_level == "high":
        risk_val = f"Phát hiện {risk.get('high_risk_count', 0)} dấu hiệu rủi ro cao"
        risk_sub = "Các tổ hợp đáng ngờ được liệt kê bên dưới."
        risk_box_cls = "sg-source-box sg-source-box-warn"
    elif risk_level == "medium":
        risk_val = f"Phát hiện {risk.get('medium_risk_count', 0)} dấu hiệu cần lưu ý"
        risk_sub = "Nên kiểm tra kỹ nguồn gửi trước khi thao tác."
        risk_box_cls = "sg-source-box sg-source-box-warn"
    else:
        risk_val = "Không phát hiện tổ hợp rủi ro"
        risk_sub = "Không thấy mẫu cảnh báo trong 4 nhóm quy tắc."
        risk_box_cls = "sg-source-box"

    disagree_html = (
        '<span class="sg-disagree-pill">Hai nguồn đánh giá chưa thống nhất</span><br/>'
        if result.get("sources_disagree")
        else ""
    )

    findings_html = ""
    if findings:
        items = []
        for f in findings:
            item_cls = "sg-finding-item sg-finding-med" if f["severity"] == "medium" else "sg-finding-item"
            items.append(
                f'<div class="{item_cls}">'
                f'<strong>{html.escape(f["group_name"])}</strong>'
                f'<span class="sg-finding-excerpt">“{html.escape(f["matched_excerpt"])}”</span>'
                "</div>"
            )
        findings_html = f'<div class="sg-findings-list">{"".join(items)}</div>'

    recs = result.get("safety_recommendations", [])[:4]
    recs_html = "".join(f"<li>{html.escape(r)}</li>" for r in recs)

    st.markdown(
        '<div class="sg-result-panel">'
        f'<div class="sg-verdict-banner sg-verdict-{status_key}">'
        f'<div style="flex-shrink:0;margin-top:2px;">{icon_svg}</div>'
        '<div>'
        f"{disagree_html}"
        f'<div class="sg-verdict-title sg-txt-{status_key}">{html.escape(status_text)}</div>'
        f'<p class="sg-verdict-reason">{html.escape(reason_text)}</p>'
        "</div>"
        "</div>"
        '<div class="sg-result-body">'
        '<div class="sg-sources-grid">'
        '<div class="sg-source-box">'
        '<div class="sg-source-label">Kết quả mô hình học máy</div>'
        f'<div class="sg-source-val">{html.escape(ml_status)}</div>'
        f'<div class="sg-source-sub">{html.escape(ml_sub)}</div>'
        "</div>"
        f'<div class="{risk_box_cls}">'
        '<div class="sg-source-label">Phân tích dấu hiệu rủi ro</div>'
        f'<div class="sg-source-val">{html.escape(risk_val)}</div>'
        f'<div class="sg-source-sub">{html.escape(risk_sub)}</div>'
        "</div>"
        "</div>"
        f"{findings_html}"
        '<div class="sg-rec-title">Khuyến nghị xử lý an toàn</div>'
        f'<ul class="sg-rec-list">{recs_html}</ul>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_lower_details(result: Dict[str, Any]) -> None:
    st.markdown('<div class="sg-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sg-sub-title">Thông tin được trích xuất trực tiếp từ tin nhắn</div>',
        unsafe_allow_html=True,
    )

    entities = result.get("entities", {})
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            _render_entity_card("Đường dẫn (URL)", entities.get("urls", []), note="Văn bản tĩnh"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _render_entity_card("Số điện thoại", entities.get("phone_numbers", []), note="Di động / 1800-1900"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _render_entity_card("Số tiền", entities.get("money_amounts", []), note="Tiền tệ nhận diện"),
            unsafe_allow_html=True,
        )

    extra_recs = result.get("safety_recommendations", [])[4:]
    with st.expander("Chi tiết kỹ thuật & lưu ý bổ sung"):
        st.markdown(f"**Mô hình đang sử dụng:** `{result['model_name']}`")
        st.markdown("**Nội dung SMS sau chuẩn hóa:**")
        st.markdown(
            f'<div class="sg-clean-box">{html.escape(result["cleaned_message"])}</div>',
            unsafe_allow_html=True,
        )
        score_val = float(result["score"])
        st.markdown(f"**Decision Score:** `{score_val:+.4f}`")
        st.caption(
            "LinearSVC.decision_function() trả về điểm quyết định có dấu. Dấu của điểm xác định phía phân loại: "
            "giá trị ≥ 0 tương ứng nhóm Có dấu hiệu đáng ngờ, < 0 tương ứng nhóm Chưa phát hiện dấu hiệu đáng ngờ. "
            "Độ lớn tuyệt đối của điểm được dùng để chia thành các nhóm tham khảo theo thang điểm của mô hình; "
            "đây không phải xác suất và cũng không phải khoảng cách hình học đã chuẩn hóa. Các ngưỡng < 0.30, "
            "0.30–0.80 và ≥ 0.80 được quan sát trên Unseen Test, không bảo đảm tỷ lệ chính xác tương ứng cho SMS mới."
        )
        if result.get("risk_analysis", {}).get("disclaimer"):
            st.caption(f"Giới hạn bộ quy tắc ngữ cảnh: {result['risk_analysis']['disclaimer']}")
        if extra_recs:
            st.markdown("**Lưu ý bổ sung theo nội dung tin nhắn:**")
            for rec in extra_recs:
                st.markdown(f"- {rec}")


def main() -> None:
    _inject_styles()
    _init_session_state()

    st.markdown(
        '<div class="sg-topbar">'
        '<div class="sg-brand">'
        f"{LOGO_SVG}"
        '<div class="sg-brand-text">'
        '<span class="sg-brand-name">SMS Guard</span>'
        '<span class="sg-brand-desc">Trợ lý kiểm tra tin nhắn SMS tiếng Việt có dấu hiệu đáng ngờ</span>'
        "</div>"
        "</div>"
        '<div class="sg-privacy-badge">'
        '<span class="sg-dot"></span>'
        "Xử lý cục bộ • Không lưu SMS • Không gọi API ngoài"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.02, 1.0], gap="large")
    with left_col:
        _render_left_column()

    result = st.session_state.get("analysis_result")
    with right_col:
        _render_right_column(result)

    if result is not None:
        _render_lower_details(result)

    st.markdown(
        '<div class="sg-footer">'
        "Quyền riêng tư: Nội dung SMS chỉ xử lý tạm thời trong phiên làm việc trên thiết bị của bạn, "
        "không gửi qua mạng và không lưu vào tệp hay cơ sở dữ liệu. Không tự động truy cập đường dẫn trong SMS."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
