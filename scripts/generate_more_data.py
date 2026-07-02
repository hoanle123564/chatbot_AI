import argparse
import json
import random
import shutil
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
LABELS_PATH = DATA_DIR / "labels.json"

TARGET_ADDITIONS = {
    "train": 800,
    "dev": 100,
    "test": 100,
}

RANDOM_SEED = 20260701


SPECIALTY_SYMPTOMS = [
    {
        "specialties": ["TAI_MUI_HONG", "HO_HAP"],
        "symptoms": [["ho"], ["sốt"], ["đau", "họng"], ["sổ", "mũi"], ["nghẹt", "mũi"], ["khàn", "tiếng"]],
    },
    {
        "specialties": ["THAN_KINH", "NOI_TONG_QUAT"],
        "symptoms": [["đau", "đầu"], ["chóng", "mặt"], ["mất", "ngủ"], ["tê", "tay"], ["đau", "nửa", "đầu"]],
    },
    {
        "specialties": ["TIEU_HOA", "NOI_TONG_QUAT"],
        "symptoms": [["đau", "bụng"], ["tiêu", "chảy"], ["buồn", "nôn"], ["ợ", "nóng"], ["đầy", "hơi"]],
    },
    {
        "specialties": ["RANG_HAM_MAT"],
        "symptoms": [["đau", "răng"], ["sưng", "lợi"], ["chảy", "máu", "chân", "răng"], ["viêm", "lợi"], ["ê", "buốt", "răng"]],
    },
    {
        "specialties": ["DA_LIEU"],
        "symptoms": [["nổi", "mẩn"], ["ngứa"], ["mụn"], ["dị", "ứng"], ["phát", "ban"], ["da", "bong", "tróc"]],
    },
    {
        "specialties": ["TIM_MACH"],
        "symptoms": [["đau", "ngực"], ["hồi", "hộp"], ["tim", "đập", "nhanh"], ["khó", "thở"], ["phù", "chân"]],
    },
    {
        "specialties": ["CO_XUONG_KHOP"],
        "symptoms": [["đau", "lưng"], ["đau", "vai", "gáy"], ["đau", "khớp"], ["tê", "chân"], ["cứng", "khớp"]],
    },
    {
        "specialties": ["SAN_PHU_KHOA"],
        "symptoms": [["đau", "bụng", "dưới"], ["rối", "loạn", "kinh", "nguyệt"], ["khí", "hư", "bất", "thường"], ["trễ", "kinh"]],
    },
    {
        "specialties": ["NHI_KHOA"],
        "symptoms": [["bé", "sốt"], ["bé", "ho"], ["trẻ", "tiêu", "chảy"], ["bé", "biếng", "ăn"], ["trẻ", "phát", "ban"]],
    },
    {
        "specialties": ["MAT"],
        "symptoms": [["đỏ", "mắt"], ["mờ", "mắt"], ["đau", "mắt"], ["chảy", "nước", "mắt"], ["cộm", "mắt"]],
    },
    {
        "specialties": ["TAI_MUI_HONG"],
        "symptoms": [["ù", "tai"], ["đau", "tai"], ["viêm", "xoang"], ["nghẹt", "mũi"], ["chảy", "máu", "cam"]],
    },
    {
        "specialties": ["TAM_LY_TAM_THAN"],
        "symptoms": [["stress"], ["lo", "âu"], ["mất", "ngủ"], ["buồn", "bã"], ["căng", "thẳng"]],
    },
    {
        "specialties": ["TIET_NIEU"],
        "symptoms": [["tiểu", "buốt"], ["tiểu", "rắt"], ["đau", "hông", "lưng"], ["nước", "tiểu", "đục"]],
    },
]

DOCTORS = [
    {"tokens": ["Nguyễn", "Văn", "An"], "specialty": "TAI_MUI_HONG", "city": ["TP.HCM"], "online": True},
    {"tokens": ["Trần", "Thị", "Bình"], "specialty": "DA_LIEU", "city": ["Hà", "Nội"], "online": True},
    {"tokens": ["Lê", "Minh", "Khoa"], "specialty": "TIM_MACH", "city": ["Đà", "Nẵng"], "online": False},
    {"tokens": ["Phạm", "Hoài", "Nam"], "specialty": "TIEU_HOA", "city": ["TP.HCM"], "online": True},
    {"tokens": ["Vũ", "Thu", "Hà"], "specialty": "SAN_PHU_KHOA", "city": ["Hà", "Nội"], "online": False},
    {"tokens": ["Đỗ", "Quang", "Huy"], "specialty": "NHI_KHOA", "city": ["Đà", "Nẵng"], "online": True},
    {"tokens": ["Hoàng", "Mai", "Linh"], "specialty": "TAM_LY_TAM_THAN", "city": ["Cần", "Thơ"], "online": True},
    {"tokens": ["Bùi", "Đức", "Long"], "specialty": "CO_XUONG_KHOP", "city": ["Hải", "Phòng"], "online": False},
    {"tokens": ["Ngô", "Lan", "Anh"], "specialty": "MAT", "city": ["TP.HCM"], "online": True},
    {"tokens": ["Đặng", "Gia", "Bảo"], "specialty": "RANG_HAM_MAT", "city": ["Hà", "Nội"], "online": False},
]

CITIES = [["TP.HCM"], ["Hà", "Nội"], ["Đà", "Nẵng"], ["Cần", "Thơ"], ["Hải", "Phòng"], ["Huế"], ["Nha", "Trang"]]
DURATIONS = [["2", "ngày"], ["3", "ngày"], ["1", "tuần"], ["từ", "sáng", "nay"], ["gần", "một", "tháng"]]
DATES = [["hôm", "nay"], ["ngày", "mai"], ["thứ", "hai"], ["cuối", "tuần"], ["sáng", "mai"], ["chiều", "nay"]]
TIMES = [["8h"], ["9h", "sáng"], ["10h30"], ["14h"], ["15h", "chiều"], ["19h", "tối"]]
CONSULT_TYPES = [["online"], ["trực", "tiếp"], ["khám", "online"], ["khám", "tại", "phòng", "khám"]]

SPECIALTY_WORDS = {
    "NOI_TONG_QUAT": ["nội", "tổng", "quát"],
    "TAI_MUI_HONG": ["tai", "mũi", "họng"],
    "HO_HAP": ["hô", "hấp"],
    "DA_LIEU": ["da", "liễu"],
    "TIEU_HOA": ["tiêu", "hóa"],
    "TIM_MACH": ["tim", "mạch"],
    "THAN_KINH": ["thần", "kinh"],
    "CO_XUONG_KHOP": ["cơ", "xương", "khớp"],
    "SAN_PHU_KHOA": ["sản", "phụ", "khoa"],
    "NHI_KHOA": ["nhi", "khoa"],
    "RANG_HAM_MAT": ["răng", "hàm", "mặt"],
    "MAT": ["mắt"],
    "TAM_LY_TAM_THAN": ["tâm", "lý"],
    "TIET_NIEU": ["tiết", "niệu"],
}

EMERGENCY_SYMPTOMS = [
    [["đau", "ngực", "dữ", "dội"], ["khó", "thở", "nặng"], ["TIM_MACH", "HO_HAP"]],
    [["ngất"], ["vã", "mồ", "hôi"], ["TIM_MACH", "THAN_KINH"]],
    [["co", "giật"], ["mất", "ý", "thức"], ["THAN_KINH"]],
    [["chảy", "máu", "nhiều"], ["choáng"], ["NOI_TONG_QUAT"]],
    [["đau", "bụng", "dữ", "dội"], ["nôn", "liên", "tục"], ["TIEU_HOA"]],
    [["khó", "thở"], ["môi", "tím"], ["HO_HAP", "TIM_MACH"]],
]

# Đọc danh sách nhãn intent, chuyên khoa và NER từ data/labels.json.
def load_labels():
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)

# Đọc một file JSONL, bỏ qua dòng rỗng và báo lỗi rõ dòng JSON hỏng.
def load_jsonl(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} không parse được JSON: {exc}") from exc
    return rows

# Tạo danh sách nhãn BIO cho nhiều cụm entity theo vị trí đã biết.
def bio_tags(length, prefix, phrase_lengths):
    tags = ["O"] * length
    for start, phrase_len in phrase_lengths:
        tags[start] = f"B-{prefix}"
        for index in range(start + 1, start + phrase_len):
            tags[index] = f"I-{prefix}"
    return tags

# Gắn nhãn BIO trực tiếp vào mảng tags cho một cụm entity.
def mark_phrase(tags, start, phrase_len, label):
    tags[start] = f"B-{label}"
    for index in range(start + 1, start + phrase_len):
        tags[index] = f"I-{label}"

# Đóng gói một mẫu dữ liệu đúng schema train: tokens, intent, specialties, ner_tags.
def make_row(tokens, intent, specialties, tags):
    return {
        "tokens": tokens,
        "intent": intent,
        "specialties": specialties,
        "ner_tags": tags,
    }

# Sinh câu bệnh nhân mô tả triệu chứng và muốn tìm bác sĩ/chuyên khoa phù hợp.
def find_doctor_sample(rng):
    group = rng.choice(SPECIALTY_SYMPTOMS)
    symptom_phrases = rng.sample(group["symptoms"], k=rng.randint(1, min(3, len(group["symptoms"]))))
    city = rng.choice(CITIES)
    duration = rng.choice(DURATIONS)
    consult = rng.choice(CONSULT_TYPES)
    opener = rng.choice([
        ["Tôi", "bị"],
        ["Mình", "đang", "bị"],
        ["Em", "có", "triệu", "chứng"],
        ["Người", "nhà", "tôi", "bị"],
    ])
    joiner = rng.choice([["và"], ["kèm"], ["thêm"], [","]])

    tokens = list(opener)
    symptom_spans = []
    for index, phrase in enumerate(symptom_phrases):
        if index > 0:
            tokens.extend(joiner)
        start = len(tokens)
        tokens.extend(phrase)
        symptom_spans.append((start, len(phrase)))

    extras = rng.choice([
        [["đã"], duration, ["muốn", "tìm", "bác", "sĩ"], consult, ["ở"], city],
        [["kéo", "dài"], duration, ["cần", "khám"], consult, ["tại"], city],
        [["muốn", "gợi", "ý", "chuyên", "khoa", "phù", "hợp", "ở"], city],
        [["cần", "bác", "sĩ", "cùng", "thành", "phố"], city],
    ])

    tags = ["O"] * len(tokens)
    for start, phrase_len in symptom_spans:
        mark_phrase(tags, start, phrase_len, "SYMPTOM")

    for part in extras:
        start = len(tokens)
        tokens.extend(part)
        tags.extend(["O"] * len(part))
        if part == duration:
            mark_phrase(tags, start, len(part), "DURATION")
        elif part == consult:
            mark_phrase(tags, start, len(part), "CONSULTATION_TYPE")
        elif part == city:
            mark_phrase(tags, start, len(part), "LOCATION")

    return make_row(tokens, "FIND_DOCTOR", group["specialties"], tags)

# Sinh câu bệnh nhân yêu cầu khám trực tiếp theo tên chuyên khoa.
def specialty_request_sample(rng):
    specialty = rng.choice(list(SPECIALTY_WORDS))
    specialty_words = SPECIALTY_WORDS[specialty]
    city = rng.choice(CITIES)
    consult = rng.choice(CONSULT_TYPES)
    tokens = rng.choice([
        ["Tôi", "muốn", "khám"],
        ["Cho", "tôi", "tìm", "bác", "sĩ"],
        ["Có", "bác", "sĩ"],
        ["Tôi", "cần", "đặt", "lịch", "khoa"],
    ])
    tags = ["O"] * len(tokens)
    start = len(tokens)
    tokens.extend(specialty_words)
    tags.extend(["O"] * len(specialty_words))
    mark_phrase(tags, start, len(specialty_words), "SPECIALTY")

    tail = rng.choice([[consult, ["ở"], city], [["gần"], city], [["khám", "cho", "tôi", "vào"], rng.choice(DATES)]])
    for part in tail:
        start = len(tokens)
        tokens.extend(part)
        tags.extend(["O"] * len(part))
        if part == consult:
            mark_phrase(tags, start, len(part), "CONSULTATION_TYPE")
        elif part == city:
            mark_phrase(tags, start, len(part), "LOCATION")
        elif part in DATES:
            mark_phrase(tags, start, len(part), "DATE")

    return make_row(tokens, "FIND_DOCTOR", [specialty], tags)

# Sinh câu bệnh nhân muốn tìm hoặc đặt lịch với một bác sĩ cụ thể.
def doctor_preference_sample(rng):
    doctor = rng.choice(DOCTORS)
    city = rng.choice(CITIES)
    consult = ["online"] if doctor["online"] and rng.random() < 0.7 else rng.choice(CONSULT_TYPES)
    tokens = rng.choice([
        ["Tôi", "muốn", "khám", "với", "bác", "sĩ"],
        ["Đặt", "giúp", "tôi", "lịch", "bác", "sĩ"],
        ["Bác", "sĩ"],
    ])
    tags = ["O"] * len(tokens)
    start = len(tokens)
    tokens.extend(doctor["tokens"])
    tags.extend(["O"] * len(doctor["tokens"]))
    mark_phrase(tags, start, len(doctor["tokens"]), "DOCTOR_NAME")

    doctor_city_tail = [consult, ["ở"], city]
    doctor_date_tail = [["cho"], rng.choice(DATES), rng.choice(TIMES)]
    doctor_consult_tail = [["khám"], consult]
    for part in rng.choice([doctor_city_tail, doctor_date_tail, doctor_consult_tail]):
        start = len(tokens)
        tokens.extend(part)
        tags.extend(["O"] * len(part))
        if part == consult:
            mark_phrase(tags, start, len(part), "CONSULTATION_TYPE")
        elif part == city:
            mark_phrase(tags, start, len(part), "LOCATION")
        elif part in DATES:
            mark_phrase(tags, start, len(part), "DATE")
        elif part in TIMES:
            mark_phrase(tags, start, len(part), "TIME")

    return make_row(tokens, "FIND_DOCTOR", [doctor["specialty"]], tags)

# Sinh câu hỏi về lịch trống/khung giờ khám còn khả dụng.
def ask_slot_sample(rng):
    doctor = rng.choice(DOCTORS)
    date = rng.choice(DATES)
    city = rng.choice(CITIES)
    templates = [
        [["Ngày"], date, ["bác", "sĩ", "còn", "lịch", "không"]],
        [["Bác", "sĩ"], doctor["tokens"], ["còn", "lịch", "khám"], date],
        [["Ở"], city, ["còn", "lịch", "khám"], rng.choice(TIMES), ["không"]],
        [["Có", "slot"], rng.choice(TIMES), date, ["không"]],
    ]
    parts = rng.choice(templates)
    tokens = []
    tags = []
    for part in parts:
        start = len(tokens)
        tokens.extend(part)
        tags.extend(["O"] * len(part))
        if part == doctor["tokens"]:
            mark_phrase(tags, start, len(part), "DOCTOR_NAME")
        elif part == date:
            mark_phrase(tags, start, len(part), "DATE")
        elif part == city:
            mark_phrase(tags, start, len(part), "LOCATION")
        elif part in TIMES:
            mark_phrase(tags, start, len(part), "TIME")
    return make_row(tokens, "ASK_AVAILABLE_SLOT", ["NO_SPECIALTY"], tags)

# Sinh câu bệnh nhân chọn ngày giờ và loại hình khám để đặt lịch.
def book_sample(rng):
    date = rng.choice(DATES)
    time = rng.choice(TIMES)
    consult = rng.choice(CONSULT_TYPES)
    tokens = rng.choice([
        ["Tôi", "chọn"],
        ["Đặt", "cho", "tôi"],
        ["Giữ", "lịch", "giúp", "tôi"],
        ["Tôi", "muốn", "đặt"],
    ])
    tags = ["O"] * len(tokens)
    for part in rng.choice([[time, date], [date, time, consult], [consult, date, time]]):
        start = len(tokens)
        tokens.extend(part)
        tags.extend(["O"] * len(part))
        if part == date:
            mark_phrase(tags, start, len(part), "DATE")
        elif part == time:
            mark_phrase(tags, start, len(part), "TIME")
        elif part == consult:
            mark_phrase(tags, start, len(part), "CONSULTATION_TYPE")
    return make_row(tokens, "BOOK_APPOINTMENT", ["NO_SPECIALTY"], tags)

# Sinh câu bệnh nhân bổ sung thông tin còn thiếu như thành phố, triệu chứng, thời gian bị.
def provide_info_sample(rng):
    city = rng.choice(CITIES)
    duration = rng.choice(DURATIONS)
    tokens = rng.choice([
        ["Tôi", "ở"],
        ["Bệnh", "nhân", "đang", "tại"],
        ["Em", "muốn", "khám", "ở"],
    ])
    tags = ["O"] * len(tokens)
    start = len(tokens)
    tokens.extend(city)
    tags.extend(["O"] * len(city))
    mark_phrase(tags, start, len(city), "LOCATION")

    if rng.random() < 0.6:
        tokens.extend(["bị"])
        tags.extend(["O"])
        symptom = rng.choice(rng.choice(SPECIALTY_SYMPTOMS)["symptoms"])
        start = len(tokens)
        tokens.extend(symptom)
        tags.extend(["O"] * len(symptom))
        mark_phrase(tags, start, len(symptom), "SYMPTOM")
    if rng.random() < 0.5:
        start = len(tokens)
        tokens.extend(duration)
        tags.extend(["O"] * len(duration))
        mark_phrase(tags, start, len(duration), "DURATION")
    return make_row(tokens, "PROVIDE_INFO", ["NO_SPECIALTY"], tags)

# Sinh câu mô tả dấu hiệu nguy hiểm để model học intent EMERGENCY.
def emergency_sample(rng):
    symptom_a, symptom_b, specialties = rng.choice(EMERGENCY_SYMPTOMS)
    tokens = rng.choice([
        ["Tôi", "bị"],
        ["Người", "nhà", "tôi", "đang"],
        ["Bệnh", "nhân", "có"],
        ["Cấp", "cứu", "tôi", "bị"],
    ])
    tags = ["O"] * len(tokens)
    for part in [symptom_a, rng.choice([["và"], ["kèm"], ["thêm"]]), symptom_b]:
        start = len(tokens)
        tokens.extend(part)
        tags.extend(["O"] * len(part))
        if part in [symptom_a, symptom_b]:
            mark_phrase(tags, start, len(part), "SYMPTOM")
    return make_row(tokens, "EMERGENCY", specialties, tags)

# Sinh các câu ngắn cho intent đơn giản như chào hỏi, xác nhận, hủy lịch, ngoài phạm vi.
def simple_intent_sample(rng, intent):
    pools = {
        "GREETING": [
            ["Xin", "chào"],
            ["Chào", "bác", "sĩ"],
            ["Alo", "cho", "tôi", "hỏi"],
            ["Chào", "phòng", "khám"],
        ],
        "CONFIRM_BOOKING": [
            ["Tôi", "xác", "nhận", "đặt", "lịch"],
            ["Đúng", "rồi", "giữ", "lịch", "đó", "giúp", "tôi"],
            ["Tôi", "đồng", "ý", "với", "lịch", "này"],
            ["Xác", "nhận", "giúp", "tôi"],
        ],
        "CANCEL_BOOKING": [
            ["Tôi", "muốn", "hủy", "lịch", "khám"],
            ["Hủy", "giúp", "tôi", "cuộc", "hẹn"],
            ["Tôi", "bận", "nên", "không", "đến", "được"],
            ["Cho", "tôi", "hủy", "lịch", "ngày", "mai"],
        ],
        "OUT_OF_SCOPE": [
            ["Bạn", "dự", "báo", "thời", "tiết", "được", "không"],
            ["Tôi", "muốn", "hỏi", "giá", "vé", "máy", "bay"],
            ["Kể", "cho", "tôi", "một", "câu", "chuyện"],
            ["Tư", "vấn", "mua", "điện", "thoại", "giúp", "tôi"],
        ],
    }
    tokens = rng.choice(pools[intent])
    tags = ["O"] * len(tokens)
    return make_row(tokens, intent, ["NO_SPECIALTY"], tags)


GENERATORS = [
    (find_doctor_sample, 42),
    (specialty_request_sample, 14),
    (doctor_preference_sample, 12),
    (ask_slot_sample, 8),
    (book_sample, 8),
    (provide_info_sample, 5),
    (emergency_sample, 6),
    (lambda rng: simple_intent_sample(rng, "GREETING"), 1),
    (lambda rng: simple_intent_sample(rng, "CONFIRM_BOOKING"), 1),
    (lambda rng: simple_intent_sample(rng, "CANCEL_BOOKING"), 2),
    (lambda rng: simple_intent_sample(rng, "OUT_OF_SCOPE"), 1),
]

# Kiểm tra một mẫu có đủ field, đúng kiểu dữ liệu và dùng nhãn hợp lệ.
def validate_row(row, labels):
    required = {"tokens", "intent", "specialties", "ner_tags"}
    missing = required - set(row)
    if missing:
        raise ValueError(f"Thiếu field: {sorted(missing)}")
    if not all(isinstance(token, str) for token in row["tokens"]):
        raise ValueError(f"tokens phải là list string, phát hiện token không hợp lệ: {row}")
    if not all(isinstance(tag, str) for tag in row["ner_tags"]):
        raise ValueError(f"ner_tags phải là list string: {row}")
    if len(row["tokens"]) != len(row["ner_tags"]):
        raise ValueError(f"tokens/ner_tags lệch độ dài: {row}")
    if row["intent"] not in labels["intent_labels"]:
        raise ValueError(f"Intent không hợp lệ: {row['intent']}")
    for specialty in row["specialties"]:
        if specialty not in labels["specialty_labels"]:
            raise ValueError(f"Specialty không hợp lệ: {specialty}")
    for tag in row["ner_tags"]:
        if tag not in labels["ner_labels"]:
            raise ValueError(f"NER tag không hợp lệ: {tag}")

# Tạo khóa ổn định cho một mẫu để phát hiện trùng lặp chính xác.
def row_key(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True)

# Sinh đủ số mẫu mới, loại bỏ mẫu trùng với dữ liệu cũ và mẫu đã sinh.
def generate_unique_rows(count, existing_keys, labels, seed_offset):
    rng = random.Random(RANDOM_SEED + seed_offset)
    rows = []
    weighted_generators = []
    for generator, weight in GENERATORS:
        weighted_generators.extend([generator] * weight)

    attempts = 0
    max_attempts = count * 200
    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        row = rng.choice(weighted_generators)(rng)
        validate_row(row, labels)
        key = row_key(row)
        if key in existing_keys:
            continue
        existing_keys.add(key)
        rows.append(row)

    if len(rows) != count:
        raise RuntimeError(f"Chỉ sinh được {len(rows)}/{count} mẫu không trùng.")
    return rows

# Tạo file backup .bak nếu chưa tồn tại để bảo toàn dữ liệu gốc.
def backup_file(path):
    backup_path = path.with_suffix(path.suffix + ".bak")
    if not backup_path.exists():
        shutil.copy2(path, backup_path)
    return backup_path

# Ghi danh sách mẫu ra JSONL UTF-8, mỗi dòng là một object JSON.
def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

# Điều phối toàn bộ quá trình đọc dữ liệu, backup, sinh thêm mẫu và in thống kê.
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Generate more Vietnamese medical chatbot NLU data.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print stats without writing files.")
    parser.add_argument("--force-add", action="store_true", help="Append another generated batch even if target additions already exist.")
    args = parser.parse_args()

    labels = load_labels()
    files = {split: DATA_DIR / f"{split}.jsonl" for split in TARGET_ADDITIONS}
    old_rows = {split: load_jsonl(path) for split, path in files.items()}

    backup_rows = {}
    backups_available = True
    for split, path in files.items():
        backup_path = path.with_suffix(path.suffix + ".bak")
        if backup_path.exists():
            backup_rows[split] = load_jsonl(backup_path)
        else:
            backups_available = False

    if backups_available and not args.force_add:
        already_has_target = all(
            len(old_rows[split]) >= len(backup_rows[split]) + TARGET_ADDITIONS[split]
            for split in TARGET_ADDITIONS
        )
        if already_has_target:
            print("Các file hiện tại đã có đủ số mẫu mục tiêu, không append thêm.")
            for split in TARGET_ADDITIONS:
                old_count = len(backup_rows[split])
                current_count = len(old_rows[split])
                print(f"- {split}: cũ={old_count}, đã thêm={current_count - old_count}, tổng={current_count}")
            print("- Dùng --force-add nếu thật sự muốn sinh thêm một batch mới.")
            return

    existing_keys = set()
    for split_rows in old_rows.values():
        for row in split_rows:
            validate_row(row, labels)
            existing_keys.add(row_key(row))

    additions = {}
    for seed_offset, (split, count) in enumerate(TARGET_ADDITIONS.items(), start=1):
        additions[split] = generate_unique_rows(count, existing_keys, labels, seed_offset)

    if not args.dry_run:
        for path in files.values():
            backup_file(path)
        for split, path in files.items():
            write_jsonl(path, old_rows[split] + additions[split])

    print("Thống kê sinh dữ liệu")
    for split in TARGET_ADDITIONS:
        old_count = len(old_rows[split])
        added_count = len(additions[split])
        print(f"- {split}: cũ={old_count}, thêm={added_count}, tổng={old_count + added_count}")
    print(f"- Tổng thêm: {sum(len(rows) for rows in additions.values())}")
    print(f"- Chế độ: {'dry-run' if args.dry_run else 'đã ghi file và backup'}")


if __name__ == "__main__":
    main()
