import json
import unicodedata
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"
DOCTORS_PATH = DATA_DIR / "doctors.json"
SCHEDULES_PATH = DATA_DIR / "schedules.json"


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _read_json(path, default):
    if not path.exists():
        _write_json(path, default)
        return default

    try:
        with path.open("r", encoding="utf-8") as file:
            content = file.read().strip()
            if not content:
                return default
            return json.loads(content)
    except (OSError, json.JSONDecodeError):
        return default


def normalize_text(value):
    """Chuan hoa chuoi de so khop thanh pho/chuyen khoa it bi lech dau tieng Viet."""
    if value is None:
        return ""

    text = str(value).strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return text.replace("đ", "d")


def normalize_consultation_type(value):
    """Quy ve online/offline de loc bac si ho tro kham truc tuyen."""
    normalized = normalize_text(value)

    if not normalized:
        return None
    if "online" in normalized or "truc tuyen" in normalized:
        return "online"
    if (
        "offline" in normalized
        or "phong kham" in normalized
        or "truc tiep" in normalized
        or "benh vien" in normalized
    ):
        return "offline"

    return normalized


def get_all_doctors():
    return _read_json(DOCTORS_PATH, [])


def get_all_schedules():
    return _read_json(SCHEDULES_PATH, [])


def get_doctor_by_id(doctor_id):
    for doctor in get_all_doctors():
        if doctor.get("id") == doctor_id:
            return doctor
    return None


def get_available_slots(doctor_id):
    """Lay cac lich con trong cua mot bac si."""
    return [
        slot
        for slot in get_all_schedules()
        if slot.get("doctor_id") == doctor_id and not slot.get("is_booked", False)
    ]


def recommend_doctors_from_info(collected_info):
    """Loc bac si tu thong tin hoi thoai va kem danh sach lich con trong."""
    specialties = set(collected_info.get("specialties") or [])
    location = collected_info.get("location")
    consultation_type = normalize_consultation_type(
        collected_info.get("consultation_type")
    )
    doctors = get_all_doctors()
    recommendations = []

    for doctor in doctors:
        if not doctor.get("active", False):
            continue

        if specialties and doctor.get("specialty") not in specialties:
            continue

        if location and normalize_text(doctor.get("city")) != normalize_text(location):
            continue

        if consultation_type == "online" and not doctor.get("supports_online", False):
            continue

        slots = get_available_slots(doctor.get("id"))
        if not slots:
            continue

        recommendations.append({
            **doctor,
            "available_slots": slots
        })

    return recommendations


def recommend_doctors(normalized):
    """Giu API cu: loc bac si theo ket qua normalized cua AI."""
    return recommend_doctors_from_info(normalized)


def get_missing_recommendation_fields(normalized):
    """Kiem tra thong tin toi thieu truoc khi goi y bac si."""
    missing_fields = []

    if not normalized.get("location"):
        missing_fields.append("location")
    if not normalized.get("consultation_type"):
        missing_fields.append("consultation_type")
    if not normalized.get("specialties"):
        missing_fields.append("specialties")

    return missing_fields


def build_missing_info_message(missing_fields):
    if "location" in missing_fields:
        return "Bạn muốn khám ở tỉnh/thành phố nào?"
    if "consultation_type" in missing_fields:
        return "Bạn muốn khám online hay tại phòng khám?"
    if "specialties" in missing_fields:
        return "Bạn đang gặp triệu chứng gì hoặc muốn khám chuyên khoa nào?"

    return "Bạn vui lòng cung cấp thêm thông tin để mình gợi ý bác sĩ phù hợp."
