import torch
import torch.nn as nn
from transformers import AutoModel


class ViHealthBertMultiTask(nn.Module):
    def __init__(self, model_name, num_intents, num_specialties, num_ner_labels):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(0.2)

        self.intent_head = nn.Linear(hidden_size, num_intents)
        self.specialty_head = nn.Linear(hidden_size, num_specialties)
        self.ner_head = nn.Linear(hidden_size, num_ner_labels)

    def forward(
        self,
        input_ids,
        attention_mask,
        intent_labels=None,
        specialty_labels=None,
        ner_labels=None
    ):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        sequence_output = outputs.last_hidden_state
        cls_output = sequence_output[:, 0, :]

        cls_output = self.dropout(cls_output)
        sequence_output = self.dropout(sequence_output)

        intent_logits = self.intent_head(cls_output)
        specialty_logits = self.specialty_head(cls_output)
        ner_logits = self.ner_head(sequence_output)

        loss = None

        if intent_labels is not None and specialty_labels is not None and ner_labels is not None:
            intent_loss_fn = nn.CrossEntropyLoss()
            specialty_loss_fn = nn.BCEWithLogitsLoss()
            ner_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

            intent_loss = intent_loss_fn(intent_logits, intent_labels)

            specialty_loss = specialty_loss_fn(
                specialty_logits,
                specialty_labels.float()
            )

            ner_loss = ner_loss_fn(
                ner_logits.view(-1, ner_logits.shape[-1]),
                ner_labels.view(-1)
            )

            loss = intent_loss + specialty_loss + ner_loss

        return {
            "loss": loss,
            "intent_logits": intent_logits,
            "specialty_logits": specialty_logits,
            "ner_logits": ner_logits
        }