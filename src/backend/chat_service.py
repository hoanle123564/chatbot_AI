import json
import re
from enum import Enum
from pathlib import Path

from backend.ai_service import get_ai_service
from backend.booking_service import create_booking
from backend.doctor_service import (
    get_all_doctors,
    get_available_slots,
    normalize_consultation_type,
    normalize_text,
    recommend_doctors_from_info,
)


DATA_DIR = Path(__file__).resolve().parent / "data"
CHAT_SESSIONS_PATH = DATA_DIR / "chat_sessions.json"

ACTIONABLE_INTENTS = {"FIND_DOCTOR", "BOOK_APPOINTMENT"}


class ChatState(str, Enum):
    START = "START"
    ASK_LOCATION = "ASK_LOCATION"
    ASK_CONSULTATION_TYPE = "ASK_CONSULTATION_TYPE"
    SHOW_DOCTORS = "SHOW_DOCTORS"
    WAIT_SELECT_DOCTOR = "WAIT_SELECT_DOCTOR"
    SHOW_SLOTS = "SHOW_SLOTS"
    WAIT_SELECT_SLOT = "WAIT_SELECT_SLOT"
    ASK_PATIENT_NAME = "ASK_PATIENT_NAME"
    ASK_PATIENT_PHONE = "ASK_PATIENT_PHONE"
    CONFIRM_BOOKING = "CONFIRM_BOOKING"
    BOOKING_CREATED = "BOOKING_CREATED"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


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


def load_sessions():
    """Đọc session hội thoại; tự tạo file JSON rỗng nếu chưa có."""
    sessions = _read_json(CHAT_SESSIONS_PATH, {})
    if isinstance(sessions, dict):
        return sessions
    return {}


def save_sessions(sessions):
    _write_json(CHAT_SESSIONS_PATH, sessions)


def _new_collected_info():
    return {
        "symptoms": [],
        "duration": None,
        "consultation_type": None,
        "location": None,
        "specialties": [],
        "specialty": None,
    }


def _new_session():
    return {
        "state": ChatState.START.value,
        "collected_info": _new_collected_info(),
        "recommended_doctors": [],
        "available_slots": [],
        "selected_doctor": None,
        "selected_slot": None,
        "patient_name": None,
        "patient_phone": None,
        "reason": None,
        "booking": None,
    }


def _normalize_session(session):
    if not isinstance(session, dict):
        return _new_session()

    normalized = _new_session()
    normalized.update(session)

    if "collected_info" not in session and isinstance(session.get("normalized"), dict):
        normalized["collected_info"] = _collected_info_from_normalized(
            session.get("normalized")
        )
    else:
        collected_info = _new_collected_info()
        if isinstance(session.get("collected_info"), dict):
            collected_info.update(session["collected_info"])
        normalized["collected_info"] = collected_info

    normalized["recommended_doctors"] = (
        session.get("recommended_doctors")
        or session.get("doctors")
        or []
    )
    normalized["available_slots"] = session.get("available_slots") or session.get("slots") or []

    return normalized


def _clean_session(session):
    return {
        key: value
        for key, value in session.items()
        if not key.startswith("_")
    }


def get_or_create_session(session_id):
    sessions = load_sessions()
    session = _normalize_session(sessions.get(session_id))

    if session_id not in sessions:
        sessions[session_id] = session
        save_sessions(sessions)

    return session


def reset_session(session_id):
    sessions = load_sessions()
    session = _new_session()
    sessions[session_id] = session
    save_sessions(sessions)
    return session


def _set_state(session, state):
    session["state"] = state.value if isinstance(state, ChatState) else state


def _session_id(session):
    return session.get("_session_id", "")


def _ensure_list(value):
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    return [value]


def _collected_info_from_normalized(normalized):
    normalized = normalized or {}
    consultation_type = normalize_consultation_type(
        normalized.get("consultation_type")
    )

    if consultation_type not in {"online", "offline"}:
        consultation_type = normalized.get("consultation_type")

    return {
        "symptoms": _ensure_list(normalized.get("symptoms")),
        "duration": normalized.get("duration"),
        "consultation_type": consultation_type,
        "location": normalized.get("location"),
        "specialties": _ensure_list(normalized.get("specialties")),
        "specialty": normalized.get("specialty"),
    }


def _merge_collected_info(current, incoming):
    merged = _new_collected_info()
    merged.update(current or {})

    for key, value in (incoming or {}).items():
        if value is None or value == "" or value == []:
            continue
        if key in {"symptoms", "specialties"}:
            merged[key] = _ensure_list(value)
        else:
            merged[key] = value

    return merged


def _extract_consultation_type(message):
    consultation_type = normalize_consultation_type(message)
    if consultation_type in {"online", "offline"}:
        return consultation_type
    return None


def _extract_location(message, allow_free_text=False):
    text = (message or "").strip()
    normalized = normalize_text(text)

    if not text:
        return None

    for doctor in get_all_doctors():
        city = doctor.get("city")
        if city and normalize_text(city) in normalized:
            return city

    # Nếu câu trả lời chỉ nói về hình thức khám thì không lưu nhầm thành location.
    if _extract_consultation_type(text) and len(normalized.split()) <= 4:
        return None

    if allow_free_text:
        return text

    return None


def _build_reason(collected_info, fallback_message=None):
    symptoms = collected_info.get("symptoms") or []
    duration = collected_info.get("duration")
    parts = []

    if symptoms:
        parts.append(", ".join(symptoms))
    if duration:
        parts.append(str(duration))

    if parts:
        return " ".join(parts)
    if collected_info.get("specialty"):
        return str(collected_info["specialty"])
    if fallback_message:
        return fallback_message.strip()
    return None


def _index_slots(slots):
    indexed_slots = []

    for index, slot in enumerate(slots or [], start=1):
        indexed_slot = dict(slot)
        indexed_slot["index"] = index
        indexed_slots.append(indexed_slot)

    return indexed_slots


def _index_doctors(doctors):
    indexed_doctors = []

    for index, doctor in enumerate(doctors or [], start=1):
        indexed_doctor = dict(doctor)
        indexed_doctor["index"] = index
        indexed_doctor["available_slots"] = _index_slots(
            doctor.get("available_slots") or []
        )
        indexed_doctors.append(indexed_doctor)

    return indexed_doctors


def _response(session, reply, success=True, data=None, state=None):
    response_data = {
        "collected_info": session.get("collected_info") or _new_collected_info(),
        "doctors": _index_doctors(session.get("recommended_doctors") or []),
        "slots": _index_slots(session.get("available_slots") or []),
        "booking": session.get("booking"),
    }

    if session.get("selected_doctor"):
        response_data["selected_doctor"] = session["selected_doctor"]
    if session.get("selected_slot"):
        response_data["selected_slot"] = session["selected_slot"]

    if data:
        response_data.update(data)

    return {
        "success": success,
        "session_id": _session_id(session),
        "state": state or session.get("state", ChatState.START.value),
        "reply": reply,
        "data": response_data,
    }


def get_missing_fields(collected_info):
    missing_fields = []
    specialties = collected_info.get("specialties") or []
    symptoms = collected_info.get("symptoms") or []
    specialty = collected_info.get("specialty")

    if not specialties and not symptoms and not specialty:
        missing_fields.append("specialties")
    if not collected_info.get("location"):
        missing_fields.append("location")
    if not collected_info.get("consultation_type"):
        missing_fields.append("consultation_type")

    return missing_fields


def _ask_for_next_missing_field(session):
    missing_fields = get_missing_fields(session.get("collected_info") or {})
    if not missing_fields:
        return None

    first_missing = missing_fields[0]

    if first_missing == "specialties":
        _set_state(session, ChatState.START)
        return _response(
            session,
            "Bạn muốn khám chuyên khoa nào hoặc đang gặp triệu chứng gì ạ?",
        )

    if first_missing == "location":
        _set_state(session, ChatState.ASK_LOCATION)
        return _response(session, "Bạn muốn khám ở tỉnh/thành phố nào ạ?")

    _set_state(session, ChatState.ASK_CONSULTATION_TYPE)
    return _response(session, "Bạn muốn khám online hay tại phòng khám ạ?")


def format_doctors_reply(doctors):
    lines = [f"Tôi tìm thấy {len(doctors)} bác sĩ phù hợp:"]

    for index, doctor in enumerate(doctors, start=1):
        doctor_index = doctor.get("index", index)
        consultation = "Online" if doctor.get("supports_online") else "Tại phòng khám"

        lines.extend([
            "",
            f"{doctor_index}. {doctor.get('name')}",
            f"   * Chuyên khoa: {doctor.get('specialty')}",
            f"   * Thành phố: {doctor.get('city')}",
            f"   * Hình thức: {consultation}",
            f"   * Giá khám: {doctor.get('price')}",
        ])

    lines.extend(["", "Bạn muốn chọn bác sĩ số mấy ạ?"])
    return "\n".join(lines)


def format_slots_reply(slots, doctor):
    lines = [f"Bác sĩ {doctor.get('name')} còn các lịch trống:"]

    for index, slot in enumerate(slots, start=1):
        slot_index = slot.get("index", index)
        lines.append(
            f"{slot_index}. {slot.get('date')}, "
            f"{slot.get('start_time')} - {slot.get('end_time')}"
        )

    lines.append("")
    lines.append("Bạn muốn chọn lịch số mấy ạ?")
    return "\n".join(lines)


def format_confirm_reply(session):
    doctor = session.get("selected_doctor") or {}
    slot = session.get("selected_slot") or {}
    collected_info = session.get("collected_info") or {}

    consultation_type = collected_info.get("consultation_type")
    if consultation_type == "online":
        consultation_label = "Online"
    elif consultation_type == "offline":
        consultation_label = "Tại phòng khám"
    else:
        consultation_label = "Chưa rõ"

    return "\n".join([
        "Bạn vui lòng kiểm tra lại thông tin đặt lịch:",
        f"* Bác sĩ: {doctor.get('name')}",
        f"* Chuyên khoa: {doctor.get('specialty')}",
        f"* Ngày khám: {slot.get('date')}",
        f"* Giờ khám: {slot.get('start_time')} - {slot.get('end_time')}",
        f"* Hình thức khám: {consultation_label}",
        f"* Tên bệnh nhân: {session.get('patient_name')}",
        f"* Số điện thoại: {session.get('patient_phone')}",
        f"* Lý do khám: {session.get('reason')}",
        "Bạn xác nhận đặt lịch này không? Vui lòng trả lời có hoặc không.",
    ])


def find_and_store_doctors(session):
    doctors = recommend_doctors_from_info(session.get("collected_info") or {})
    indexed_doctors = _index_doctors(doctors)
    session["recommended_doctors"] = indexed_doctors
    session["available_slots"] = []
    session["selected_doctor"] = None
    session["selected_slot"] = None

    if not indexed_doctors:
        _set_state(session, ChatState.START)
        return _response(
            session,
            "Hiện tại chưa tìm thấy bác sĩ phù hợp với thông tin của bạn.",
            data={"doctors": []},
        )

    _set_state(session, ChatState.WAIT_SELECT_DOCTOR)
    return _response(
        session,
        format_doctors_reply(indexed_doctors),
        data={"doctors": indexed_doctors},
    )


def _continue_after_collected_info(session):
    missing_response = _ask_for_next_missing_field(session)
    if missing_response is not None:
        return missing_response

    return find_and_store_doctors(session)


def handle_start(session, message):
    ai_result = get_ai_service().predict(message, debug=False)
    normalized = ai_result.get("normalized") or {}
    intent = normalized.get("intent")

    if intent == "CANCEL_APPOINTMENT":
        _set_state(session, ChatState.START)
        return _response(
            session,
            "Bạn muốn hủy lịch khám nào ạ? Chức năng hủy lịch sẽ được hỗ trợ sau.",
        )

    if intent not in ACTIONABLE_INTENTS:
        _set_state(session, ChatState.START)
        return _response(
            session,
            "Tôi có thể hỗ trợ bạn tìm bác sĩ và đặt lịch khám. "
            "Bạn vui lòng mô tả triệu chứng hoặc nhu cầu khám.",
        )

    incoming_info = _collected_info_from_normalized(normalized)
    consultation_type = _extract_consultation_type(message)
    location = _extract_location(message)

    if consultation_type:
        incoming_info["consultation_type"] = consultation_type
    if location:
        incoming_info["location"] = location

    session["collected_info"] = _merge_collected_info(
        session.get("collected_info"),
        incoming_info,
    )
    session["reason"] = _build_reason(session["collected_info"], message)

    return _continue_after_collected_info(session)


def handle_ask_location(session, message):
    location = _extract_location(message, allow_free_text=True)
    if not location:
        _set_state(session, ChatState.ASK_LOCATION)
        return _response(session, "Bạn muốn khám ở tỉnh/thành phố nào ạ?")

    collected_info = session.get("collected_info") or _new_collected_info()
    collected_info["location"] = location

    consultation_type = _extract_consultation_type(message)
    if consultation_type:
        collected_info["consultation_type"] = consultation_type

    session["collected_info"] = collected_info
    return _continue_after_collected_info(session)


def handle_ask_consultation_type(session, message):
    consultation_type = _extract_consultation_type(message)
    if not consultation_type:
        _set_state(session, ChatState.ASK_CONSULTATION_TYPE)
        return _response(session, "Bạn muốn khám online hay tại phòng khám ạ?")

    collected_info = session.get("collected_info") or _new_collected_info()
    collected_info["consultation_type"] = consultation_type

    location = _extract_location(message)
    if location:
        collected_info["location"] = location

    session["collected_info"] = collected_info
    return _continue_after_collected_info(session)


def parse_selection_number(message):
    match = re.search(r"\d+", message or "")
    if not match:
        return None
    return int(match.group())


def handle_wait_select_doctor(session, message):
    doctors = session.get("recommended_doctors") or []
    selected_number = parse_selection_number(message)

    if (
        selected_number is None
        or selected_number < 1
        or selected_number > len(doctors)
    ):
        _set_state(session, ChatState.WAIT_SELECT_DOCTOR)
        return _response(
            session,
            "Bạn vui lòng chọn số trong danh sách tôi vừa gửi ạ.",
            data={"doctors": doctors},
        )

    selected_doctor = doctors[selected_number - 1]
    slots = _index_slots(get_available_slots(selected_doctor.get("id")))

    if not slots:
        session["available_slots"] = []
        _set_state(session, ChatState.WAIT_SELECT_DOCTOR)
        return _response(
            session,
            "Bác sĩ này hiện chưa có lịch trống. "
            "Bạn có muốn chọn bác sĩ khác không?",
            data={"doctors": doctors, "slots": []},
        )

    session["selected_doctor"] = selected_doctor
    session["selected_slot"] = None
    session["available_slots"] = slots
    _set_state(session, ChatState.WAIT_SELECT_SLOT)

    return _response(
        session,
        format_slots_reply(slots, selected_doctor),
        data={"doctor": selected_doctor, "slots": slots},
    )


def handle_wait_select_slot(session, message):
    slots = session.get("available_slots") or []
    selected_number = parse_selection_number(message)

    if (
        selected_number is None
        or selected_number < 1
        or selected_number > len(slots)
    ):
        _set_state(session, ChatState.WAIT_SELECT_SLOT)
        return _response(
            session,
            "Bạn vui lòng chọn số trong danh sách tôi vừa gửi ạ.",
            data={"slots": slots},
        )

    session["selected_slot"] = slots[selected_number - 1]
    _set_state(session, ChatState.ASK_PATIENT_NAME)
    return _response(session, "Bạn vui lòng cho biết họ tên bệnh nhân ạ.")


def handle_ask_patient_name(session, message):
    patient_name = (message or "").strip()
    if not patient_name:
        _set_state(session, ChatState.ASK_PATIENT_NAME)
        return _response(session, "Bạn vui lòng cho biết họ tên bệnh nhân ạ.")

    session["patient_name"] = patient_name
    _set_state(session, ChatState.ASK_PATIENT_PHONE)
    return _response(session, "Bạn vui lòng cho biết số điện thoại liên hệ ạ.")


def normalize_phone(message):
    return "".join(re.findall(r"\d", message or ""))


def is_valid_phone(phone):
    return bool(phone and phone.isdigit() and 9 <= len(phone) <= 11)


def handle_ask_patient_phone(session, message):
    phone = normalize_phone(message)

    if not is_valid_phone(phone):
        _set_state(session, ChatState.ASK_PATIENT_PHONE)
        return _response(
            session,
            "Số điện thoại chưa hợp lệ, bạn vui lòng nhập lại ạ.",
        )

    session["patient_phone"] = phone
    _set_state(session, ChatState.CONFIRM_BOOKING)
    return _response(
        session,
        format_confirm_reply(session),
        data={
            "doctor": session.get("selected_doctor"),
            "slot": session.get("selected_slot"),
            "patient_name": session.get("patient_name"),
            "patient_phone": session.get("patient_phone"),
            "reason": session.get("reason"),
        },
    )


def is_cancel_message(message):
    normalized = normalize_text(message)
    if normalized in {"khong", "huy", "cancel", "thoi", "khong dat nua"}:
        return True

    cancel_patterns = (
        r"\bhuy\b",
        r"\bcancel\b",
        r"\bkhong dat nua\b",
    )
    return any(re.search(pattern, normalized) for pattern in cancel_patterns)


def is_confirm_message(message):
    normalized = normalize_text(message)
    if is_cancel_message(message):
        return False

    if normalized in {"co", "dong y", "xac nhan", "ok", "oke", "dat", "dat lich", "yes"}:
        return True

    confirm_patterns = (
        r"\bdong y\b",
        r"\bxac nhan\b",
        r"\bdat lich\b",
        r"\bok\b",
        r"\boke\b",
        r"\byes\b",
    )
    return any(re.search(pattern, normalized) for pattern in confirm_patterns)


def _cancel_session(session):
    _set_state(session, ChatState.CANCELLED)
    session["recommended_doctors"] = []
    session["available_slots"] = []
    session["selected_doctor"] = None
    session["selected_slot"] = None
    session["booking"] = None

    return _response(
        session,
        "Lịch đặt đã được hủy. Khi cần đặt lịch mới, bạn có thể gửi triệu chứng cho tôi.",
    )


def handle_confirm_booking(session, message):
    if is_cancel_message(message):
        return _cancel_session(session)

    if not is_confirm_message(message):
        _set_state(session, ChatState.CONFIRM_BOOKING)
        return _response(
            session,
            "Bạn xác nhận đặt lịch này không? Vui lòng trả lời có hoặc không.",
        )

    doctor = session.get("selected_doctor") or {}
    slot = session.get("selected_slot") or {}
    payload = {
        "doctor_id": doctor.get("id"),
        "slot_id": slot.get("id"),
        "patient_name": session.get("patient_name"),
        "patient_phone": session.get("patient_phone"),
        "reason": session.get("reason"),
    }

    success, message_text, booking = create_booking(payload)

    if success:
        session["booking"] = booking
        _set_state(session, ChatState.BOOKING_CREATED)
        return _response(
            session,
            f"Đặt lịch thành công. Mã lịch hẹn của bạn là {booking.get('id')}.",
            data={"booking": booking},
        )

    normalized_error = normalize_text(message_text)
    if "da duoc dat" in normalized_error or "da duoc nguoi khac dat" in normalized_error:
        doctor_id = doctor.get("id")
        slots = _index_slots(get_available_slots(doctor_id)) if doctor_id else []
        session["available_slots"] = slots
        _set_state(
            session,
            ChatState.WAIT_SELECT_SLOT if slots else ChatState.WAIT_SELECT_DOCTOR,
        )
        return _response(
            session,
            "Rất tiếc, lịch này vừa được người khác đặt. "
            "Bạn vui lòng chọn lịch khác.",
            data={"slots": slots},
        )

    _set_state(session, ChatState.ERROR)
    return _response(
        session,
        "Có lỗi xảy ra, vui lòng thử lại.",
        success=False,
        data={"booking_error": message_text},
    )


def _dispatch_message(session, message):
    state = session.get("state", ChatState.START.value)

    if state in {ChatState.BOOKING_CREATED.value, ChatState.CANCELLED.value, ChatState.ERROR.value}:
        current_session_id = _session_id(session)
        session.clear()
        session.update(_new_session())
        session["_session_id"] = current_session_id
        state = ChatState.START.value

    if state == ChatState.START.value:
        return handle_start(session, message)

    if state == ChatState.ASK_LOCATION.value:
        return handle_ask_location(session, message)

    if state == ChatState.ASK_CONSULTATION_TYPE.value:
        return handle_ask_consultation_type(session, message)

    if state in {ChatState.SHOW_DOCTORS.value, ChatState.WAIT_SELECT_DOCTOR.value}:
        return handle_wait_select_doctor(session, message)

    if state in {ChatState.SHOW_SLOTS.value, ChatState.WAIT_SELECT_SLOT.value}:
        return handle_wait_select_slot(session, message)

    if state == ChatState.ASK_PATIENT_NAME.value:
        return handle_ask_patient_name(session, message)

    if state == ChatState.ASK_PATIENT_PHONE.value:
        return handle_ask_patient_phone(session, message)

    if state == ChatState.CONFIRM_BOOKING.value:
        return handle_confirm_booking(session, message)

    _set_state(session, ChatState.START)
    return handle_start(session, message)


def handle_chat_message(session_id, message):
    """Điều phối một message qua state machine và lưu session sau mỗi bước."""
    sessions = load_sessions()
    session = _normalize_session(sessions.get(session_id))
    session["_session_id"] = session_id
    message = (message or "").strip()

    if not message:
        return _response(
            session,
            "Bạn vui lòng nhập nội dung tin nhắn.",
            success=False,
        )

    try:
        if is_cancel_message(message):
            response = _cancel_session(session)
        else:
            response = _dispatch_message(session, message)

        sessions[session_id] = _clean_session(session)
        save_sessions(sessions)
        return response
    except Exception:
        _set_state(session, ChatState.ERROR)
        sessions[session_id] = _clean_session(session)
        save_sessions(sessions)
        return {
            "success": False,
            "session_id": session_id,
            "state": ChatState.ERROR.value,
            "reply": "Có lỗi xảy ra, vui lòng thử lại.",
            "data": {},
        }
