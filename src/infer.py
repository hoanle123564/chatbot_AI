import os
import json
import re
import unicodedata

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import torch
from transformers import AutoTokenizer
from postprocess import merge_entities
from model import ViHealthBertMultiTask


SAVE_DIR = "saved_model"
BASE_MODEL = "demdecuong/vihealthbert-base-syllable"
MAX_LENGTH = 128

SPECIALTY_THRESHOLD = 0.5
SPECIALTY_FALLBACK_THRESHOLD = 0.0
TOP_K_SPECIALTY_FALLBACK = 3

ACTIONABLE_SPECIALTY_INTENTS = {"FIND_DOCTOR", "BOOK_APPOINTMENT"}
NO_FILTER_SPECIALTY_LABELS = {"NO_SPECIALTY"}

SPECIALTY_TEXT_ALIASES = {
    "noi tong quat": "NOI_TONG_QUAT",
    "tai mui hong": "TAI_MUI_HONG",
    "ho hap": "HO_HAP",
    "da lieu": "DA_LIEU",
    "tieu hoa": "TIEU_HOA",
    "tim mach": "TIM_MACH",
    "than kinh": "THAN_KINH",
    "co xuong khop": "CO_XUONG_KHOP",
    "san phu khoa": "SAN_PHU_KHOA",
    "nhi khoa": "NHI_KHOA",
    "rang ham mat": "RANG_HAM_MAT",
    "mat": "MAT",
    "tam ly": "TAM_LY_TAM_THAN",
    "tam than": "TAM_LY_TAM_THAN",
    "tiet nieu": "TIET_NIEU",
}

SYMPTOM_SPECIALTY_HINTS = [
    (("ho", "dau hong", "khan tieng", "nghet mui", "so mui", "u tai", "dau tai"), ["TAI_MUI_HONG", "HO_HAP"]),
    (("kho tho", "hen", "dau nguc"), ["HO_HAP", "TIM_MACH"]),
    (("dau bung", "buon non", "tieu chay", "day hoi", "o nong"), ["TIEU_HOA", "NOI_TONG_QUAT"]),
    (("noi man", "man ngua", "ngua", "phat ban", "di ung", "mun"), ["DA_LIEU"]),
    (("dau rang", "viem loi", "chay mau chan rang", "rang"), ["RANG_HAM_MAT"]),
    (("sot cao", "be sot", "tre sot"), ["NHI_KHOA"]),
    (("mo mat", "do mat", "chay nuoc mat", "dau mat"), ["MAT"]),
    ((
        "dau vai",
        "dau co vai gay",
        "dau khop vai",
        "dau lung",
        "dau goi",
        "dau khop",
        "dau co",
        "cang co",
        "bong gan",
        "chan thuong the thao",
        "choi the thao bi dau",
        "sau khi choi the thao",
        "cung khop",
        "te tay",
        "te chan",
    ), ["CO_XUONG_KHOP", "NOI_TONG_QUAT"]),
    (("dau dau", "mat ngu", "chong mat", "co giat"), ["THAN_KINH", "NOI_TONG_QUAT"]),
    (("stress", "lo au", "buon ba", "cang thang"), ["TAM_LY_TAM_THAN"]),
    (("tieu buot", "dau hong lung"), ["TIET_NIEU"]),
    (("tre kinh", "dau bung duoi", "khi hu"), ["SAN_PHU_KHOA"]),
]


def resolve_save_dir(save_dir=SAVE_DIR):
    if os.path.isabs(save_dir) and os.path.exists(save_dir):
        return save_dir

    cwd_save_dir = os.path.abspath(save_dir)
    if os.path.exists(cwd_save_dir):
        return cwd_save_dir

    file_dir = os.path.dirname(os.path.abspath(__file__))
    project_save_dir = os.path.abspath(os.path.join(file_dir, "..", save_dir))
    if os.path.exists(project_save_dir):
        return project_save_dir

    raise FileNotFoundError(
        "Không tìm thấy thư mục saved_model. "
        f"Đã thử: {cwd_save_dir} và {project_save_dir}"
    )


# Đọc labels.json và tạo ánh xạ id sang tên nhãn để giải mã kết quả dự đoán.
def load_labels(path, debug=False):
    with open(path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    labels["id2intent"] = {i: label for i, label in enumerate(labels["intent_labels"])}
    labels["id2specialty"] = {i: label for i, label in enumerate(labels["specialty_labels"])}
    labels["id2ner"] = {i: label for i, label in enumerate(labels["ner_labels"])}

    if debug:
        print("[labels] specialty_labels:")
        print(json.dumps(labels["specialty_labels"], ensure_ascii=False, indent=2))

    return labels


# Mã hóa câu nhập vào thành tensor và lưu mapping subword về word gốc để đọc NER.
def encode_text_for_inference(text, tokenizer, max_length=128):
    words = text.split()

    subword_input_ids = []
    subword_to_word_id = []

    for word_id, word in enumerate(words):
        sub_tokens = tokenizer.tokenize(word)

        if len(sub_tokens) == 0:
            sub_tokens = [tokenizer.unk_token]

        sub_token_ids = tokenizer.convert_tokens_to_ids(sub_tokens)

        for sub_token_id in sub_token_ids:
            subword_input_ids.append(sub_token_id)
            subword_to_word_id.append(word_id)

    num_special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    max_subword_length = max_length - num_special_tokens

    subword_input_ids = subword_input_ids[:max_subword_length]
    subword_to_word_id = subword_to_word_id[:max_subword_length]

    input_ids = tokenizer.build_inputs_with_special_tokens(subword_input_ids)

    special_tokens_mask = tokenizer.get_special_tokens_mask(
        subword_input_ids,
        already_has_special_tokens=False
    )

    final_word_ids = []
    idx = 0

    for is_special in special_tokens_mask:
        if is_special == 1:
            final_word_ids.append(None)
        else:
            final_word_ids.append(subword_to_word_id[idx])
            idx += 1

    attention_mask = [1] * len(input_ids)

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = 0

    padding_length = max_length - len(input_ids)

    if padding_length > 0:
        input_ids = input_ids + [pad_token_id] * padding_length
        attention_mask = attention_mask + [0] * padding_length
        final_word_ids = final_word_ids + [None] * padding_length
    else:
        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        final_word_ids = final_word_ids[:max_length]

    return {
        "words": words,
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
        "word_ids": final_word_ids
    }


def build_specialty_scores(specialty_probs, labels):
    scores = []

    for i, score in enumerate(specialty_probs):
        scores.append({
            "label": labels["id2specialty"][i],
            "score": score.item()
        })

    return scores


def print_specialty_scores(specialty_scores):
    print("[specialty] scores_after_sigmoid:")
    for item in specialty_scores:
        print(f"  {item['label']}: {item['score']:.4f}")


def normalize_vietnamese_text(text):
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    normalized = "".join(
        char
        for char in text
        if unicodedata.category(char) != "Mn"
    )
    return normalized.replace("\u0111", "d")


def append_unique(items, value):
    if value not in items:
        items.append(value)


def contains_phrase(text, phrase):
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def specialty_hints_from_text(text, entities):
    hints = []
    normalized_text = normalize_vietnamese_text(text)
    specialty_entity = entities.get("specialty")

    if specialty_entity:
        normalized_specialty = normalize_vietnamese_text(specialty_entity)
        for phrase, label in SPECIALTY_TEXT_ALIASES.items():
            if phrase in normalized_specialty:
                append_unique(hints, label)

    symptom_text = " ".join(entities.get("symptoms", []))
    normalized_symptoms = normalize_vietnamese_text(symptom_text)
    search_text = f"{normalized_text} {normalized_symptoms}"

    for phrases, labels in SYMPTOM_SPECIALTY_HINTS:
        if any(contains_phrase(search_text, phrase) for phrase in phrases):
            for label in labels:
                append_unique(hints, label)

    return hints


def normalize_consultation_type(value):
    normalized = normalize_vietnamese_text(value or "")

    if "online" in normalized or "truc tuyen" in normalized:
        return "online"
    if (
        "offline" in normalized
        or "phong kham" in normalized
        or "truc tiep" in normalized
        or "benh vien" in normalized
    ):
        return "offline"

    return value


def is_filterable_specialty(label):
    return label not in NO_FILTER_SPECIALTY_LABELS


def round_specialty(item, source):
    return {
        "label": item["label"],
        "score": round(item["score"], 4),
        "source": source
    }


def select_specialties(specialty_scores, intent_label, hinted_labels=None, debug=False):
    hinted_labels = hinted_labels or []
    score_by_label = {
        item["label"]: item
        for item in specialty_scores
    }

    threshold_candidates = [
        item
        for item in specialty_scores
        if is_filterable_specialty(item["label"]) and item["score"] >= SPECIALTY_THRESHOLD
    ]

    if intent_label not in ACTIONABLE_SPECIALTY_INTENTS:
        if threshold_candidates:
            threshold_candidates.sort(key=lambda item: item["score"], reverse=True)
            return [
                round_specialty(item, "threshold")
                for item in threshold_candidates
            ]
        return []

    if debug and hinted_labels:
        print("[specialty] fallback_hints:", hinted_labels)

    selected = []
    selected_labels = set()

    for label in hinted_labels:
        item = score_by_label.get(label)
        if (
            item
            and is_filterable_specialty(label)
            and item["score"] >= SPECIALTY_FALLBACK_THRESHOLD
        ):
            selected.append(round_specialty(item, "fallback_top_k"))
            selected_labels.add(label)

    if threshold_candidates:
        threshold_candidates.sort(key=lambda item: item["score"], reverse=True)
        for item in threshold_candidates:
            if item["label"] not in selected_labels:
                selected.append(round_specialty(item, "threshold"))
                selected_labels.add(item["label"])
        return selected

    fallback_candidates = [
        item
        for item in specialty_scores
        if is_filterable_specialty(item["label"])
        and item["score"] >= SPECIALTY_FALLBACK_THRESHOLD
        and item["label"] not in selected_labels
    ]

    # Trường hợp cấu hình label chỉ có NO_SPECIALTY, vẫn giữ đúng cam kết không rỗng
    # cho intent cần lọc bác sĩ nếu model có score đầu ra.
    if not fallback_candidates:
        fallback_candidates = [
            item
            for item in specialty_scores
            if item["score"] >= SPECIALTY_FALLBACK_THRESHOLD
        ]

    fallback_candidates.sort(key=lambda item: item["score"], reverse=True)

    for item in fallback_candidates:
        if len(selected) >= TOP_K_SPECIALTY_FALLBACK:
            break
        selected.append(round_specialty(item, "fallback_top_k"))

    return selected


class AIService:
    def __init__(
        self,
        save_dir=SAVE_DIR,
        base_model=BASE_MODEL,
        max_length=MAX_LENGTH,
        device=None,
        debug=False
    ):
        self.save_dir = resolve_save_dir(save_dir)
        self.base_model = base_model
        self.max_length = max_length
        self.debug = debug
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        labels_path = os.path.join(self.save_dir, "labels.json")
        model_path = os.path.join(self.save_dir, "model.pt")

        self.labels = load_labels(labels_path, debug=self.debug)
        self.tokenizer = AutoTokenizer.from_pretrained(self.save_dir)

        self.model = ViHealthBertMultiTask(
            model_name=self.base_model,
            num_intents=len(self.labels["intent_labels"]),
            num_specialties=len(self.labels["specialty_labels"]),
            num_ner_labels=len(self.labels["ner_labels"])
        )

        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        print("AIService loaded model once.")
        print(f"Save dir: {self.save_dir}")
        print(f"Device: {self.device}")

    def predict(self, text, debug=None):
        debug = self.debug if debug is None else debug

        encoded = encode_text_for_inference(
            text=text,
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        intent_probs = torch.softmax(outputs["intent_logits"], dim=-1)
        intent_id = torch.argmax(intent_probs, dim=-1).item()
        intent_label = self.labels["id2intent"][intent_id]
        intent_score = intent_probs[0][intent_id].item()

        specialty_probs = torch.sigmoid(outputs["specialty_logits"])[0]
        specialty_scores = build_specialty_scores(specialty_probs, self.labels)

        if debug:
            print_specialty_scores(specialty_scores)

        ner_pred_ids = torch.argmax(outputs["ner_logits"], dim=-1)[0].tolist()

        entities_raw = []
        previous_word_id = None

        for token_index, word_id in enumerate(encoded["word_ids"]):
            if word_id is None:
                continue

            # Chỉ lấy nhãn ở sub-token đầu tiên của mỗi word.
            if word_id == previous_word_id:
                continue

            label_id = ner_pred_ids[token_index]
            label = self.labels["id2ner"][label_id]

            if label != "O":
                entities_raw.append({
                    "token": encoded["words"][word_id],
                    "label": label
                })

            previous_word_id = word_id

        entities = merge_entities(entities_raw)
        consultation_type = normalize_consultation_type(
            entities.get("consultation_type")
        )
        hinted_specialties = specialty_hints_from_text(text, entities)
        selected_specialties = select_specialties(
            specialty_scores=specialty_scores,
            intent_label=intent_label,
            hinted_labels=hinted_specialties,
            debug=debug
        )
        normalized_specialties = [item["label"] for item in selected_specialties]

        return {
            "text": text,
            "intent": {
                "label": intent_label,
                "score": round(intent_score, 4)
            },
            "specialties": selected_specialties,
            "entities_raw": entities_raw,
            "entities": entities,
            "normalized": {
                "intent": intent_label,
                "intent_score": round(intent_score, 4),
                "symptoms": entities.get("symptoms", []),
                "duration": entities.get("duration"),
                "consultation_type": consultation_type,
                "location": entities.get("location"),
                "specialties": normalized_specialties
            }
        }


_ai_service = None


def get_ai_service(debug=False):
    """Tao singleton AIService de model/tokenizer/labels chi load mot lan."""
    global _ai_service

    if _ai_service is None:
        _ai_service = AIService(debug=debug)

    return _ai_service


def predict(text, debug=False):
    return get_ai_service(debug=debug).predict(text, debug=debug)


if __name__ == "__main__":
    test_texts = [
        "Tôi bị ho đau họng 3 ngày muốn khám online ở Đà Nẵng",
        "Tôi bị đau bụng muốn khám tại Hà Nội",
        "Bé nhà tôi bị sốt cao 2 ngày",
        "Tôi bị nổi mẩn ngứa muốn khám da liễu",
        "Tôi đau răng muốn đặt lịch khám"
    ]

    for text in test_texts:
        result = predict(text)
        print(json.dumps(result, ensure_ascii=False, indent=2))
