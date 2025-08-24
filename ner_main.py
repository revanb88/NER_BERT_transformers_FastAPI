'''
import required libraries
'''

import argparse
import logging
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
import torch

# save training logs 
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def read_csv_to_sentences(csv_path: str, encoding: str = None):

    '''
    read input dataset in csv format
    used encoding="cp1252"

    '''
    
    if encoding is None:
        try:
            df = pd.read_csv(csv_path)
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding="cp1252")
    else:
        df = pd.read_csv(csv_path, encoding=encoding)

    cols = {c.lower(): c for c in df.columns}
    word_col = cols.get("word") or cols.get("token") or cols.get("words")
    tag_col = cols.get("tag") or cols.get("ner") or cols.get("label")
    sent_col = None
    for name in ("sentence #", "sentence", "sent_id", "sentence_id"):
        if name in cols:
            sent_col = cols[name]
            break

    if word_col is None or tag_col is None:
        raise ValueError(f"Could not find word/tag columns in CSV. Found: {list(df.columns)}")

    if sent_col:
        df[sent_col] = df[sent_col].ffill()
        sentences = []
        for _, g in df.groupby(sent_col):
            tokens = list(g[word_col].astype(str))
            tags = list(g[tag_col].astype(str))
            sentences.append((tokens, tags))
        return sentences

    sentences = []
    tokens, tags = [], []
    for _, row in df.iterrows():
        w = row[word_col]
        t = row[tag_col]
        if pd.isna(w) or str(w).strip() == "":
            if tokens:
                sentences.append((tokens, tags))
                tokens, tags = [], []
            continue
        tokens.append(str(w))
        tags.append(str(t))
    if tokens:
        sentences.append((tokens, tags))
    return sentences


def build_label_maps(train_labels):

    '''
    label mapping
    '''
    
    unique = sorted(set(tag for doc in train_labels for tag in doc))
    if "O" in unique:
        unique.remove("O")
        unique = ["O"] + unique
    label_to_id = {l: i for i, l in enumerate(unique)}
    id_to_label = {i: l for l, i in label_to_id.items()}
    return label_to_id, id_to_label, unique


def tokenize_and_align_labels(examples, tokenizer, label_all_tokens, label_to_id, max_length):
    
    '''
    tokenization and label alignments
    ner_tags
    '''
    
    tokenized_inputs = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )
    all_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])
            else:
                label_ids.append(labels[word_idx] if label_all_tokens else -100)
            previous_word_idx = word_idx
        all_labels.append(label_ids)
    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


def compute_metrics(preds, labels, id_to_label):

    '''
    performance metric computation
    precision, recall, f1-score
    '''

    predictions = np.argmax(preds, axis=2)

    true_labels = []
    true_predictions = []
    for prediction, label in zip(predictions, labels):
        curr_preds = []
        curr_labels = []
        for p, l in zip(prediction, label):
            if l == -100:
                continue
            curr_preds.append(id_to_label[p])
            curr_labels.append(id_to_label[l])
        true_predictions.append(curr_preds)
        true_labels.append(curr_labels)

    precision = precision_score(true_labels, true_predictions)
    recall = recall_score(true_labels, true_predictions)
    f1 = f1_score(true_labels, true_predictions)
    report = classification_report(true_labels, true_predictions)
    return {"precision": precision, "recall": recall, "f1": f1, "report": report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--model_name_or_path", type=str, default="bert-base-cased")
    parser.add_argument("--output_dir", type=str, default="./ner_model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--label_all_tokens", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Detect device
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    logger.info("Loading CSV: %s", args.csv)
    sentences = read_csv_to_sentences(args.csv)
    logger.info("Loaded %d sentences", len(sentences))
    tokens_list = [s for s, t in sentences]
    tags_list = [t for s, t in sentences]

    train_tokens, temp_tokens, train_tags, temp_tags = train_test_split(
        tokens_list, tags_list, test_size=0.4, random_state=args.seed
    )
    val_tokens, test_tokens, val_tags, test_tags = train_test_split(
        temp_tokens, temp_tags, test_size=0.5, random_state=args.seed
    )
    logger.info("Train/Val/Test sizes: %d / %d / %d", len(train_tokens), len(val_tokens), len(test_tokens))

    label_to_id, id_to_label, label_list = build_label_maps(train_tags)
    logger.info("Labels (%d): %s", len(label_list), label_list)

    train_ds = Dataset.from_dict({"tokens": train_tokens, "ner_tags": [[label_to_id[l] for l in doc] for doc in train_tags]})
    val_ds = Dataset.from_dict({"tokens": val_tokens, "ner_tags": [[label_to_id[l] for l in doc] for doc in val_tags]})
    test_ds = Dataset.from_dict({"tokens": test_tokens, "ner_tags": [[label_to_id[l] for l in doc] for doc in test_tags]})
    dataset_dict = DatasetDict({"train": train_ds, "validation": val_ds, "test": test_ds})

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    tokenized = dataset_dict.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer, args.label_all_tokens, label_to_id, args.max_length),
        batched=True,
        remove_columns=["tokens", "ner_tags"],
    )

    config = AutoConfig.from_pretrained(
        args.model_name_or_path, num_labels=len(label_list), id2label=id_to_label, label2id=label_to_id
    )
    model = AutoModelForTokenClassification.from_pretrained(args.model_name_or_path, config=config)
    model.to(device)  # ensure model is on the correct device

    data_collator = DataCollatorForTokenClassification(tokenizer)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    def hf_compute_metrics(eval_pred):
        logits, labels = eval_pred
        return compute_metrics(logits, labels, id_to_label)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=hf_compute_metrics,
    )

    trainer.train()
    logger.info("Validation results:")
    print(trainer.evaluate(tokenized["validation"]))
    logger.info("Test results:")
    print(trainer.evaluate(tokenized["test"]))

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Saved model and tokenizer to %s", args.output_dir)


if __name__ == "__main__":
    main()
