import json
import torch
from torch.utils.data import Dataset

# Dataset đọc dữ liệu JSONL và chuyển từng mẫu thành tensor cho model multi-task.
class MedicalChatbotDataset(Dataset):
    
    # Khởi tạo dataset, nạp dữ liệu và tạo bảng ánh xạ nhãn sang id.
    def __init__(self, data_path, tokenizer, labels, max_length=128):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.intent2id = {label: i for i, label in enumerate(labels["intent_labels"])}
        self.specialty2id = {label: i for i, label in enumerate(labels["specialty_labels"])}
        self.ner2id = {label: i for i, label in enumerate(labels["ner_labels"])}

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))

    # Trả về số lượng mẫu hiện có trong dataset.
    def __len__(self):
        return len(self.samples)

    # Tokenize từng word thành subword và căn chỉnh nhãn NER theo subword.
    def tokenize_and_align_labels(self, tokens, ner_tags):
        if len(tokens) != len(ner_tags):
            raise ValueError(
                f"Số lượng tokens và ner_tags không khớp: "
                f"{len(tokens)} tokens nhưng có {len(ner_tags)} ner_tags"
            )

        subword_input_ids = []
        subword_ner_labels = []

        for word, tag in zip(tokens, ner_tags):
            sub_tokens = self.tokenizer.tokenize(word)

            if len(sub_tokens) == 0:
                sub_tokens = [self.tokenizer.unk_token]

            sub_token_ids = self.tokenizer.convert_tokens_to_ids(sub_tokens)

            subword_input_ids.extend(sub_token_ids)

            # Gán nhãn cho sub-token đầu tiên.
            # Các sub-token còn lại dùng -100 để CrossEntropyLoss bỏ qua.
            subword_ner_labels.append(self.ner2id[tag])

            for _ in sub_tokens[1:]:
                subword_ner_labels.append(-100)

        num_special_tokens = self.tokenizer.num_special_tokens_to_add(pair=False)
        max_subword_length = self.max_length - num_special_tokens

        subword_input_ids = subword_input_ids[:max_subword_length]
        subword_ner_labels = subword_ner_labels[:max_subword_length]

        input_ids = self.tokenizer.build_inputs_with_special_tokens(subword_input_ids)

        special_tokens_mask = self.tokenizer.get_special_tokens_mask(
            subword_input_ids,
            already_has_special_tokens=False
        )

        ner_labels = []
        label_index = 0

        for is_special in special_tokens_mask:
            if is_special == 1:
                ner_labels.append(-100)
            else:
                ner_labels.append(subword_ner_labels[label_index])
                label_index += 1

        attention_mask = [1] * len(input_ids)

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = 0

        padding_length = self.max_length - len(input_ids)

        if padding_length > 0:
            input_ids = input_ids + [pad_token_id] * padding_length
            attention_mask = attention_mask + [0] * padding_length
            ner_labels = ner_labels + [-100] * padding_length
        else:
            input_ids = input_ids[:self.max_length]
            attention_mask = attention_mask[:self.max_length]
            ner_labels = ner_labels[:self.max_length]

        return input_ids, attention_mask, ner_labels

    # Lấy một mẫu theo index và trả về các tensor đầu vào/nhãn cho DataLoader.
    def __getitem__(self, idx):
        item = self.samples[idx]

        tokens = item["tokens"]
        intent = item["intent"]
        specialties = item["specialties"]
        ner_tags = item["ner_tags"]

        input_ids, attention_mask, ner_label_ids = self.tokenize_and_align_labels(
            tokens=tokens,
            ner_tags=ner_tags
        )

        specialty_vector = torch.zeros(len(self.specialty2id), dtype=torch.float)

        for sp in specialties:
            specialty_vector[self.specialty2id[sp]] = 1.0

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "intent_labels": torch.tensor(self.intent2id[intent], dtype=torch.long),
            "specialty_labels": specialty_vector,
            "ner_labels": torch.tensor(ner_label_ids, dtype=torch.long)
        }