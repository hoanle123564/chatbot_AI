import os
import json
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm

from model import ViHealthBertMultiTask
from dataset import MedicalChatbotDataset


def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train():
    MODEL_NAME = "demdecuong/vihealthbert-base-syllable"

    DATA_DIR = "data"
    SAVE_DIR = "saved_model"

    os.makedirs(SAVE_DIR, exist_ok=True)

    labels = load_labels(os.path.join(DATA_DIR, "labels.json"))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    train_dataset = MedicalChatbotDataset(
        data_path=os.path.join(DATA_DIR, "train.jsonl"),
        tokenizer=tokenizer,
        labels=labels,
        max_length=128
    )

    dev_dataset = MedicalChatbotDataset(
        data_path=os.path.join(DATA_DIR, "dev.jsonl"),
        tokenizer=tokenizer,
        labels=labels,
        max_length=128
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=8,
        shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = ViHealthBertMultiTask(
        model_name=MODEL_NAME,
        num_intents=len(labels["intent_labels"]),
        num_specialties=len(labels["specialty_labels"]),
        num_ner_labels=len(labels["ner_labels"])
    )

    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    epochs = 5
    total_steps = len(train_loader) * epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    best_dev_loss = float("inf")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        model.train()
        total_train_loss = 0

        for batch in tqdm(train_loader):
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            intent_labels = batch["intent_labels"].to(device)
            specialty_labels = batch["specialty_labels"].to(device)
            ner_labels = batch["ner_labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                intent_labels=intent_labels,
                specialty_labels=specialty_labels,
                ner_labels=ner_labels
            )

            loss = outputs["loss"]
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        print("Train loss:", avg_train_loss)

        model.eval()
        total_dev_loss = 0

        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                intent_labels = batch["intent_labels"].to(device)
                specialty_labels = batch["specialty_labels"].to(device)
                ner_labels = batch["ner_labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    intent_labels=intent_labels,
                    specialty_labels=specialty_labels,
                    ner_labels=ner_labels
                )

                total_dev_loss += outputs["loss"].item()

    if len(dev_loader) > 0:
        avg_dev_loss = total_dev_loss / len(dev_loader)
        print("Dev loss:", avg_dev_loss)

        if avg_dev_loss < best_dev_loss:
            best_dev_loss = avg_dev_loss

            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model.pt"))
            tokenizer.save_pretrained(SAVE_DIR)

            with open(os.path.join(SAVE_DIR, "labels.json"), "w", encoding="utf-8") as f:
                json.dump(labels, f, ensure_ascii=False, indent=2)

            print("Saved best model!")
    else:
        print("Dev dataset is empty. Saving model from current epoch.")

        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model.pt"))
        tokenizer.save_pretrained(SAVE_DIR)

        with open(os.path.join(SAVE_DIR, "labels.json"), "w", encoding="utf-8") as f:
            json.dump(labels, f, ensure_ascii=False, indent=2)

        print("Training done.")


if __name__ == "__main__":
    train()