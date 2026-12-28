"""Prediction wrapper for loading the trained SMS Pipeline and classifying new messages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from src.config import MODELS_DIR
from src.evaluate import get_positive_scores
from src.preprocessing import extract_sms_entities, preprocess_sms
from src.risk_analyzer import analyze_risk

LABEL_TEXT_MAP: Dict[int, str] = {
    0: "Tin nhắn hợp lệ",
    1: "Tin nhắn rác hoặc có dấu hiệu lừa đảo",
}

UI_STATUS_MAP: Dict[int, str] = {
    0: "Chưa phát hiện dấu hiệu đáng ngờ",
    1: "Có dấu hiệu đáng ngờ",
}

COMBINED_STATUS_MAP: Dict[str, str] = {
    "suspicious": "CÓ DẤU HIỆU ĐÁNG NGỜ",
    "review": "CẦN KIỂM TRA THÊM",
    "normal": "CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ",
}

SAMPLE_SMS_MESSAGES: List[Dict[str, str]] = [
    {
        "id": "bank_phishing",
        "button_label": "Giả mạo ngân hàng",
        "text": (
            "VCB Thong bao: Tai khoan cua quy khach phat sinh giao dich 5.000.000d tai nuoc ngoai. "
            "Neu khong phai ban, vui long truy cap https://vcb-xacthuc.vip hoac goi 0912345678 "
            "de huy giao dich ngay."
        ),
    },
    {
        "id": "prize_scam",
        "button_label": "Trúng thưởng đáng ngờ",
        "text": (
            "Chuc mung thue bao quy khach da trung giai dac biet 1 xe may SH va 50 trieu dong. "
            "Vui long lien he Zalo 0987654321 hoac truy cap http://nhanqua-tri-an.vip "
            "de lam thu tuc nhan thuong."
        ),
    },
    {
        "id": "valid_otp",
        "button_label": "Mã OTP hợp lệ",
        "text": (
            "Ma OTP xac thuc GD la 482910, hieu luc 3 phut. Chi tiet GD: Chuyen khoan nhanh qua so TK, "
            "so tien 500.000 VND tren kenh Mobile cua dich vu VCB Digibank. "
            "Quy khach khong chia se OTP cho bat ky ai."
        ),
    },
    {
        "id": "valid_telecom",
        "button_label": "Thông báo nhà mạng",
        "text": (
            "[TB] Viettel tang 20% gia tri tat ca the nap trong ngay 20/11. "
            "Tien KM su dung noi mang den het 30/11. Nap the online tai https://viettel.vn/pay/tt . "
            "Chi tiet LH 198 (mien phi). Tran trong."
        ),
    },
]


def classify_margin_band(score: float) -> Dict[str, str]:
    """Categorize LinearSVC |decision_score| into three empirical reference bands.

    These thresholds are empirical reference groupings observed on Unseen Test only
    and do NOT represent probabilities or guarantee accuracy on new SMS messages.
    """
    abs_score = abs(float(score))
    if abs_score < 0.30:
        return {
            "key": "near",
            "label": "Gần ranh giới phân loại",
            "note": (
                "Khoảng cách đến ranh giới phân loại ở mức gần (|score| < 0.30). "
                "Bạn nên tự kiểm tra kỹ thông tin qua kênh chính thức."
            ),
        }
    if abs_score < 0.80:
        return {
            "key": "moderate",
            "label": "Cách ranh giới ở mức vừa",
            "note": (
                "Khoảng cách đến ranh giới phân loại ở mức vừa (0.30 ≤ |score| < 0.80). "
                "Kết quả chỉ mang tính tham khảo."
            ),
        }
    return {
        "key": "far",
        "label": "Xa ranh giới phân loại",
        "note": (
            "Khoảng cách đến ranh giới phân loại ở mức xa (|score| ≥ 0.80). "
            "Đây là phân nhóm tham khảo từ thực nghiệm trên tập Unseen Test, "
            "không bảo đảm tỷ lệ chính xác tương ứng cho tin nhắn mới."
        ),
    }


def aggregate_verdict(
    ml_label: int,
    ml_score: float,
    score_type: str,
    risk_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    """Combine ML model prediction and contextual Risk Analyzer into 3 transparent statuses."""
    risk_level = risk_analysis.get("risk_level", "none")
    near_boundary = score_type == "decision_score" and abs(float(ml_score)) < 0.30

    sources_disagree = int(ml_label) == 0 and risk_level in ("high", "medium")

    if int(ml_label) == 1 and risk_level == "high":
        key = "suspicious"
        reason = (
            "Cả mô hình học máy và bộ phân tích dấu hiệu rủi ro đều ghi nhận tín hiệu đáng ngờ trong tin nhắn."
        )
    elif int(ml_label) == 1:
        key = "suspicious"
        reason = (
            "Mô hình học máy phân loại tin nhắn vào nhóm Có dấu hiệu đáng ngờ dựa trên đặc trưng văn bản đã học."
        )
    elif risk_level == "high":
        key = "suspicious"
        reason = (
            "Hai nguồn đánh giá chưa thống nhất: mô hình học máy dự đoán Chưa phát hiện dấu hiệu đáng ngờ "
            "(có thể do phần nội dung hợp lệ chiếm tỷ trọng lớn), nhưng bộ phân tích dấu hiệu rủi ro "
            "đã phát hiện tổ hợp rủi ro cao. Hệ thống ưu tiên cảnh báo để bạn tự xác minh."
        )
    elif risk_level == "medium":
        key = "review"
        reason = (
            "Mô hình học máy chưa xếp vào nhóm đáng ngờ, nhưng bộ phân tích bổ sung ghi nhận dấu hiệu cần lưu ý "
            "(đường dẫn kèm yêu cầu hành động khẩn cấp). Bạn nên kiểm tra kỹ trước khi thao tác."
        )
    elif near_boundary:
        key = "review"
        reason = (
            "Mô hình học máy xếp lớp hợp lệ nhưng điểm số nằm gần ranh giới phân loại (|score| < 0.30). "
            "Bạn nên tự xác minh thêm qua kênh chính thức."
        )
    else:
        key = "normal"
        reason = (
            "Mô hình học máy chưa phát hiện dấu hiệu đáng ngờ và bộ quy tắc ngữ cảnh không ghi nhận "
            "tổ hợp rủi ro nổi bật nào."
        )

    return {
        "combined_status_key": key,
        "combined_status_text": COMBINED_STATUS_MAP[key],
        "combined_reason": reason,
        "sources_disagree": sources_disagree,
    }


def build_safety_recommendations(
    label: int,
    entities: Dict[str, Any],
    risk_analysis: Optional[Dict[str, Any]] = None,
    combined_status_key: Optional[str] = None,
) -> List[str]:
    """Build concise, practical safety recommendations tailored to detected SMS entities & risks."""
    recommendations: List[str] = [
        "Không chia sẻ mã OTP, mật khẩu, mã PIN hoặc thông tin thẻ ngân hàng cho bất kỳ ai.",
        "Không nhấn vào đường dẫn không rõ nguồn gốc; hãy tự mở ứng dụng hoặc gõ trực tiếp địa chỉ website chính thức.",
        "Không chuyển tiền hoặc đóng phí (phí nhận thưởng, phí hồ sơ, phí giải ngân) khi chưa xác minh.",
        "Liên hệ trực tiếp tổng đài chính thức in trên thẻ ngân hàng, hóa đơn hoặc website chính thức nếu còn nghi ngờ.",
    ]

    findings = (risk_analysis or {}).get("findings", [])
    triggered = {f["group_code"] for f in findings}
    if "transfer_for_reward" in triggered:
        recommendations.insert(
            0,
            "Cảnh báo ưu tiên: Tuyệt đối không chuyển tiền hoặc nộp phí để nhận quà, tiền thưởng hoặc giải thưởng từ tin nhắn lạ.",
        )
    elif "secret_info_request" in triggered:
        recommendations.insert(
            0,
            "Cảnh báo ưu tiên: Không gửi hoặc nhập mã OTP, mật khẩu theo yêu cầu trong tin nhắn.",
        )
    elif "threat_with_payment" in triggered:
        recommendations.insert(
            0,
            "Cảnh báo ưu tiên: Không vội chuyển tiền khi bị đe dọa pháp lý hoặc khóa tài khoản qua SMS; hãy kiểm tra trực tiếp với ngân hàng/cơ quan có thẩm quyền.",
        )

    if entities.get("urls"):
        recommendations.append(
            "Tin nhắn có chứa đường dẫn: kiểm tra kỹ tên miền trước khi truy cập, tránh các tên miền lạ giả mạo thương hiệu."
        )
    if entities.get("phone_numbers"):
        recommendations.append(
            "Tin nhắn có số điện thoại liên hệ: không vội gọi lại hoặc nhắn Zalo/Telegram khi chưa đối chiếu tổng đài chính thức."
        )
    if entities.get("money_amounts"):
        recommendations.append(
            "Tin nhắn có đề cập số tiền: kiểm tra biến động số dư trực tiếp trong ứng dụng ngân hàng/ví điện tử chính thức."
        )

    status_key = combined_status_key or ("suspicious" if int(label) == 1 else "normal")
    if status_key == "normal":
        recommendations.append(
            "Lưu ý: Kết quả chưa phát hiện dấu hiệu đáng ngờ không đồng nghĩa tin nhắn chắc chắn an toàn; luôn cảnh giác với yêu cầu khẩn cấp hoặc liên kết lạ."
        )

    return recommendations


class SMSPredictor:
    """Loads the persisted scikit-learn Pipeline and runs inference on raw Vietnamese SMS."""

    def __init__(
        self,
        model_path: Path = MODELS_DIR / "best_model.joblib",
        metadata_path: Path = MODELS_DIR / "metadata.json",
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained model artifact not found: {self.model_path}")

        self.pipeline = joblib.load(self.model_path)
        self.metadata: Dict[str, Any] = {}
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    @property
    def model_name(self) -> str:
        primary = self.metadata.get("primary_model", {})
        return str(primary.get("experiment_label", type(self.pipeline.named_steps["clf"]).__name__))

    def predict_one(self, raw_sms: str) -> Dict[str, Any]:
        """Classify a single raw Vietnamese SMS message.

        The raw string is passed directly into the Pipeline so `TfidfVectorizer`
        applies `preprocess_sms()` identically to training.
        """
        if raw_sms is None or not str(raw_sms).strip():
            raise ValueError("Nội dung tin nhắn không được để trống.")

        raw_text = str(raw_sms)
        cleaned_text = preprocess_sms(raw_text)
        if not cleaned_text:
            raise ValueError("Nội dung tin nhắn không hợp lệ sau khi chuẩn hóa.")

        pred_label = int(self.pipeline.predict([raw_text])[0])
        scores, score_type = get_positive_scores(self.pipeline, [raw_text])
        score_val = float(scores[0])

        probabilities: Optional[Dict[str, float]] = None
        if score_type == "probability" and hasattr(self.pipeline, "predict_proba"):
            proba_row = self.pipeline.predict_proba([raw_text])[0]
            classes = [int(c) for c in self.pipeline.classes_]
            probabilities = {str(cls): round(float(p), 6) for cls, p in zip(classes, proba_row)}

        entities = extract_sms_entities(raw_text)
        risk_analysis = analyze_risk(raw_text)
        margin_band = classify_margin_band(score_val) if score_type == "decision_score" else None
        verdict = aggregate_verdict(pred_label, score_val, score_type, risk_analysis)
        safety_recommendations = build_safety_recommendations(
            pred_label,
            entities,
            risk_analysis=risk_analysis,
            combined_status_key=verdict["combined_status_key"],
        )

        return {
            "raw_message": raw_text,
            "cleaned_message": cleaned_text,
            "label": pred_label,
            "label_text": LABEL_TEXT_MAP.get(pred_label, str(pred_label)),
            "ui_status_text": UI_STATUS_MAP.get(pred_label, str(pred_label)),
            "ml_status_text": UI_STATUS_MAP.get(pred_label, str(pred_label)),
            "score_type": score_type,
            "score": round(score_val, 6),
            "probabilities": probabilities,
            "margin_band": margin_band,
            "entities": entities,
            "risk_analysis": risk_analysis,
            "combined_status_key": verdict["combined_status_key"],
            "combined_status_text": verdict["combined_status_text"],
            "combined_reason": verdict["combined_reason"],
            "sources_disagree": verdict["sources_disagree"],
            "safety_recommendations": safety_recommendations,
            "model_name": self.model_name,
        }

    def predict_batch(self, messages: List[str]) -> List[Dict[str, Any]]:
        """Classify a list of raw Vietnamese SMS messages."""
        return [self.predict_one(msg) for msg in messages]


def load_predictor(
    model_path: Path = MODELS_DIR / "best_model.joblib",
    metadata_path: Path = MODELS_DIR / "metadata.json",
) -> SMSPredictor:
    """Convenience factory to initialize an SMSPredictor."""
    return SMSPredictor(model_path=model_path, metadata_path=metadata_path)
