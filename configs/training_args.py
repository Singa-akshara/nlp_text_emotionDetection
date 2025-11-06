# configs/training_args.py
# CPU-friendly TrainingArguments settings for local training (Windows/global Python)
# - Small batch sizes to avoid RAM/OOM on CPU
# - dataloader_num_workers=0 recommended for Windows/CPU to avoid multiprocess overhead
# - report_to="none" silences wandb deprecation messages
# - Use TRAINING_ARGS_MODERN if your transformers TrainingArguments supports evaluation_strategy,
#   otherwise the script will fall back to TRAINING_ARGS_LEGACY.

RANDOM_SEED = 42

# Modern training args (for newer transformers with evaluation_strategy / save_strategy)
TRAINING_ARGS_MODERN = dict(
    output_dir="./nlp-aat-demo",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,    # smaller on CPU for lower memory usage
    per_device_eval_batch_size=8,
    num_train_epochs=1,               # quick smoke-test; increase to 2+ for real training
    weight_decay=0.01,
    logging_steps=100,
    seed=RANDOM_SEED,
    load_best_model_at_end=False,
    report_to="none",                 # disable external reporting (wandb/others)
    dataloader_num_workers=0,         # Windows + CPU: use 0 to avoid multiprocessing overhead
    fp16=False,                       # no mixed precision on CPU
)

# Legacy-friendly args (for older TrainingArguments signatures)
# NOTE: do not include evaluation_strategy/save_strategy if the older API doesn't accept them.
TRAINING_ARGS_LEGACY = dict(
    output_dir="./nlp-aat-demo",
    learning_rate=2e-5,
    per_device_train_batch_size=4,   # keep the same conservative value for CPU
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=100,
    seed=RANDOM_SEED,
    # extra fields that Trainer may accept (safe to include in many older versions),
    # but if you still get signature errors then remove them from the legacy dict.
    dataloader_num_workers=0,
    fp16=False,
)
