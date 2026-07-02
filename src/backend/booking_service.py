import json
from datetime import datetime
from pathlib import Path

from backend.doctor_service import get_all_doctors, get_all_schedules


DATA_DIR = Path(__file__).resolve().parent / "data"
BOOKINGS_PATH = DATA_DIR / "bookings.json"
SCHEDULES_PATH = DATA_DIR / "schedules.json"


def _read_json(path, default):
    if not path.exists():
        return default

    with path.open("r", encoding="utf-8") as file:
        content = file.read().strip()
        if not content:
            return default
        return json.loads(content)


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def get_all_bookings():
    return _read_json(BOOKINGS_PATH, [])


def _find_doctor(doctors, doctor_id):
    return next((doctor for doctor in doctors if doctor.get("id") == doctor_id), None)


def _find_slot(schedules, slot_id):
    return next((slot for slot in schedules if slot.get("id") == slot_id), None)


def create_booking(payload):
    """Tao booking va cap nhat lich JSON theo dung cac dieu kien MVP."""
    doctors = get_all_doctors()
    schedules = get_all_schedules()
    bookings = get_all_bookings()

    doctor_id = payload["doctor_id"]
    slot_id = payload["slot_id"]
    doctor = _find_doctor(doctors, doctor_id)

    if doctor is None:
        return False, "Không tìm thấy bác sĩ", None

    slot = _find_slot(schedules, slot_id)
    if slot is None:
        return False, "Không tìm thấy lịch khám", None

    if slot.get("doctor_id") != doctor_id:
        return False, "Lịch khám không thuộc bác sĩ đã chọn", None

    if slot.get("is_booked", False):
        return False, "Lịch khám đã được đặt", None

    next_id = max((booking.get("id", 0) for booking in bookings), default=0) + 1
    booking = {
        "id": next_id,
        "doctor_id": doctor_id,
        "doctor_name": doctor.get("name"),
        "slot_id": slot_id,
        "date": slot.get("date"),
        "start_time": slot.get("start_time"),
        "end_time": slot.get("end_time"),
        "patient_name": payload["patient_name"],
        "patient_phone": payload["patient_phone"],
        "reason": payload.get("reason"),
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"
    }

    slot["is_booked"] = True
    bookings.append(booking)

    _write_json(SCHEDULES_PATH, schedules)
    _write_json(BOOKINGS_PATH, bookings)

    return True, "Đặt lịch thành công", booking
