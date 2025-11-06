# train.py
import os
import random
import inspect
import numpy as np
import torch
import transformers
import datasets
import evaluate
from datasets import load_dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)
from sklearn.metrics import accuracy_score, f1_score

# local config
from configs.training_args import TRAINING_ARGS_MODERN, TRAINING_ARGS_LEGACY, RANDOM_SEED

# Disable wandb if present in environment (often helpful for local runs)
os.environ["WANDB_DISABLED"] = "true"

# Reproducibility
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

print("transformers version:", transformers.__version__)
print("datasets version:", datasets.__version__)
print("evaluate version:", evaluate.__version__)

# --- 1) Load dataset
dataset = load_dataset("dair-ai/emotion")
print("Dataset splits:", dataset.keys())
print("Example row:", dataset["train"][0])

# --- 2) Label mapping
label2id = {
    "sadness": 0,
    "joy":     1,
    "love":    2,
    "anger":   3,
    "fear":    4,
    "surprise":5,
}
id2label = {v: k for k, v in label2id.items()}
num_labels = len(label2id)
print("num_labels:", num_labels)
print("id2label:", id2label)

# --- 3) Tokenizer & tokenization
tokenizer_name = "distilbert-base-uncased"
tokenizer = DistilBertTokenizerFast.from_pretrained(tokenizer_name)
max_length = 128

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )

tokenized = dataset.map(tokenize_function, batched=True)

# Keep only input columns & label
columns_to_keep = ["input_ids", "attention_mask", "label"]
for split in tokenized.keys():
    cols = tokenized[split].column_names
    drop_cols = [c for c in cols if c not in columns_to_keep]
    if drop_cols:
        tokenized[split] = tokenized[split].remove_columns(drop_cols)

def rename_label(batch):
    batch["labels"] = batch["label"]
    del batch["label"]
    return batch

tokenized = tokenized.map(rename_label, batched=True)
tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# --- 4) Model loading
model_name = "distilbert-base-uncased"
model = DistilBertForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)

print("\n*** NOTE: seeing 'newly initialized weights' for classifier is normal. The head will be trained. ***\n")

# --- 5) TrainingArguments with fallback
ta_signature = inspect.signature(TrainingArguments.__init__)
supports_modern = "evaluation_strategy" in ta_signature.parameters

if supports_modern:
    print("TrainingArguments supports 'evaluation_strategy' — using modern arguments.")
    training_args = TrainingArguments(**TRAINING_ARGS_MODERN)
else:
    print("TrainingArguments does NOT support 'evaluation_strategy' — falling back to legacy-compatible arguments.")
    print("Note: with this older API, automatic evaluation at epoch end may not run. We'll explicitly evaluate after training.")
    training_args = TrainingArguments(**TRAINING_ARGS_LEGACY)

# --- 6) compute_metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1_macro": f1_macro}

# --- 7) Trainer init
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# --- 8) Train
train_result = trainer.train()
trainer.save_model(training_args.output_dir)

# If legacy TrainingArguments, run evaluation explicitly
if not supports_modern:
    print("\nLegacy TrainingArguments detected — calling explicit evaluation on validation set now...")
    val_metrics = trainer.evaluate(eval_dataset=tokenized["validation"])
    print("Validation metrics (explicit):", val_metrics)

# --- 9) Evaluate on test set
test_metrics = trainer.evaluate(eval_dataset=tokenized["test"])
print("\nTest metrics:")
for k, v in test_metrics.items():
    print(f"{k}: {v:.4f}")

# --- 10) Save tokenizer (useful for inference)
tokenizer.save_pretrained(training_args.output_dir)

# --- 11) (Optional) create a local pipeline for immediate demo
device_arg = 0 if torch.cuda.is_available() else -1
emotion_pipeline = pipeline(
    "text-classification",
    model=trainer.model,
    tokenizer=tokenizer,
    device=device_arg,
    return_all_scores=False,
)

def predict_emotion(text):
    out = emotion_pipeline(text)[0]
    label_str = out["label"]
    score = float(out["score"])
    # try to get label id from model config
    cfg_id2label = getattr(trainer.model.config, "id2label", None)
    label_id = None
    if cfg_id2label:
        for k, v in cfg_id2label.items():
            if str(v).lower() == str(label_str).lower():
                try:
                    label_id = int(k)
                except:
                    label_id = k
                break
    if label_id is None:
        label_id = next((i for i, n in id2label.items() if n.lower() == label_str.lower()), None)
    return {"label": label_str, "label_id": label_id, "score": score}

# Demo sentences
demo_sentences = [
    "I am so excited about my birthday party!",
    "I can't stop crying, I miss them so much.",
    "I love this song — it makes me smile.",
    "Why did you do that? I'm furious!",
    "I'm scared to walk alone at night.",
    "Oh wow, that was an unexpected surprise!"
]

print("\nDemo predictions:")
for s in demo_sentences:
    p = predict_emotion(s)
    print(f"Text: {s}\n -> {p}\n")
