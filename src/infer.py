import os
import json
import torch
from transformers import AutoTokenizer

from model import ViHealthBertMultiTask


def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    labels["id2intent"] = {i: label for i, label in enumerate(labels["intent_labels"])}
    labels["id2specialty"] = {i: label for i, label in enumerate(labels["specialty_labels"])}
    labels["id2ner"] = {i: label for i, label in enumerate(labels["ner_labels"])}

    return labels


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


def predict(text):
    SAVE_DIR = "saved_model"
    BASE_MODEL = "demdecuong/vihealthbert-base-syllable"
    MAX_LENGTH = 128

    labels = load_labels(os.path.join(SAVE_DIR, "labels.json"))

    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)

    model = ViHealthBertMultiTask(
        model_name=BASE_MODEL,
        num_intents=len(labels["intent_labels"]),
        num_specialties=len(labels["specialty_labels"]),
        num_ner_labels=len(labels["ner_labels"])
    )

    model.load_state_dict(
        torch.load(os.path.join(SAVE_DIR, "model.pt"), map_location="cpu")
    )

    model.eval()

    encoded = encode_text_for_inference(
        text=text,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )

    with torch.no_grad():
        outputs = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"]
        )

    intent_probs = torch.softmax(outputs["intent_logits"], dim=-1)
    intent_id = torch.argmax(intent_probs, dim=-1).item()

    specialty_probs = torch.sigmoid(outputs["specialty_logits"])[0]

    selected_specialties = []

    for i, score in enumerate(specialty_probs):
        if score.item() >= 0.5:
            selected_specialties.append({
                "label": labels["id2specialty"][i],
                "score": round(score.item(), 4)
            })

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
        label = labels["id2ner"][label_id]

        if label != "O":
            entities_raw.append({
                "token": encoded["words"][word_id],
                "label": label
            })

        previous_word_id = word_id

    result = {
        "intent": {
            "label": labels["id2intent"][intent_id],
            "score": round(intent_probs[0][intent_id].item(), 4)
        },
        "specialties": selected_specialties,
        "entities_raw": entities_raw
    }

    return result


if __name__ == "__main__":
    text = "Tôi bị ho đau họng 3 ngày muốn khám online ở Đà Nẵng"
    result = predict(text)

    print(json.dumps(result, ensure_ascii=False, indent=2))