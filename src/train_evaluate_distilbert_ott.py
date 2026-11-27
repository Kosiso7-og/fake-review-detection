
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "distilbert-base-uncased"

OTT_PATH = BASE_DIR / "data/raw/deceptive-reviews.csv"

MAIDE_PATH = BASE_DIR / "data/processed/maide_english.csv"

OUTPUT_DIR = BASE_DIR / "models/distilbert-ott"

RESULTS_DIR = BASE_DIR / "results"

MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 42


# ---------------------------------------------------------
# 2. Evaluation metrics
# ---------------------------------------------------------

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy_score(
            labels,
            predictions,
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ---------------------------------------------------------
# 3. Dataset preparation helper
# ---------------------------------------------------------

def prepare_dataset(dataframe, tokenizer):

    dataset = Dataset.from_pandas(
        dataframe[["text", "label"]],
        preserve_index=False,
    )

    def tokenize_function(batch):

        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    dataset = dataset.map(
        tokenize_function,
        batched=True,
    )

    dataset = dataset.remove_columns(["text"])

    return dataset


# ---------------------------------------------------------
# 4. Final evaluation helper
# ---------------------------------------------------------

def evaluate_model(
    trainer,
    dataset,
    class_names,
    evaluation_name,
    dataset_name,
    file_prefix,
    training_samples,
):

    print("\n" + "=" * 70)
    print(evaluation_name.upper())
    print("=" * 70)

    prediction_output = trainer.predict(dataset)

    predictions = np.argmax(
        prediction_output.predictions,
        axis=-1,
    )

    labels = prediction_output.label_ids

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    print(f"\nAccuracy: {accuracy:.2%}")

    print("\nClassification Report:")

    print(
        classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=class_names,
            zero_division=0,
        )
    )

    print("\nConfusion Matrix:")
    print(matrix)

    # Save classification report

    report_path = (
        RESULTS_DIR / f"{file_prefix}_report.csv"
    )

    pd.DataFrame(report).transpose().to_csv(
        report_path
    )

    # Save confusion matrix visualization

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(
        f"DistilBERT - {evaluation_name}"
    )

    ax.set_ylabel("Actual class")
    ax.set_xlabel("Predicted class")

    if evaluation_name == "Cross-Task Transfer":
        ax.set_xlabel("Mapped source prediction")

    plt.tight_layout()

    matrix_path = (
        RESULTS_DIR
        / f"{file_prefix}_confusion_matrix.png"
    )

    plt.savefig(matrix_path, dpi=300)

    plt.close(fig)

    return {
        "model": "DistilBERT",
        "training_dataset": "Ott",
        "evaluation_dataset": dataset_name,
        "evaluation": evaluation_name,
        "positive_class": class_names[1],
        "training_samples": training_samples,
        "testing_samples": len(labels),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "macro_f1": macro_f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ---------------------------------------------------------
# 5. Main experiment
# ---------------------------------------------------------

def main():

    set_seed(SEED)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Protect previously trained model files

    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):
        raise FileExistsError(
            f"Model directory already contains files: "
            f"{OUTPUT_DIR}. "
            "Inspect the existing files before "
            "starting another training run."
        )

    print("=" * 70)
    print("DISTILBERT TRADITIONAL DECEPTION")
    print("AND CROSS-TASK GENERALIZATION")
    print("=" * 70)

    print(f"\nPyTorch version: {torch.__version__}")

    print(
        f"CUDA available: "
        f"{torch.cuda.is_available()}"
    )

    if torch.cuda.is_available():

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    else:

        print("Device: CPU")


    # -----------------------------------------------------
    # 6. Load datasets
    # -----------------------------------------------------

    ott = pd.read_csv(OTT_PATH)

    maide = pd.read_csv(MAIDE_PATH)

    ott = ott[
        ["text", "deceptive"]
    ].dropna().copy()

    maide = maide[
        ["review_text", "label"]
    ].dropna().copy()

    ott["text"] = ott["text"].astype(str)

    ott["label"] = ott["deceptive"].map({
        "truthful": 0,
        "deceptive": 1,
    })

    assert ott["label"].notna().all()

    ott["label"] = ott["label"].astype(int)

    ott = ott[["text", "label"]]

    maide = maide.rename(
        columns={"review_text": "text"}
    )

    maide["text"] = maide["text"].astype(str)

    assert set(maide["label"].unique()) == {0, 1}

    maide["label"] = maide["label"].astype(int)

    assert len(ott) == 1600

    assert len(maide) == 2000

    print("\nOtt class distribution:")

    print(
        ott["label"].value_counts().sort_index()
    )

    print("\nMAiDE-up class distribution:")

    print(
        maide["label"].value_counts().sort_index()
    )


    # -----------------------------------------------------
    # 7. Reproduce the original internal test split
    # -----------------------------------------------------

    development_df, test_df = train_test_split(
        ott,
        test_size=0.20,
        random_state=SEED,
        stratify=ott["label"],
    )

    # Divide the development partition into
    # training and validation datasets

    train_df, validation_df = train_test_split(
        development_df,
        test_size=0.20,
        random_state=SEED,
        stratify=development_df["label"],
    )

    assert len(train_df) == 1024

    assert len(validation_df) == 256

    assert len(test_df) == 320

    # Check source partition separation

    assert not (
        set(train_df.index)
        & set(validation_df.index)
    )

    assert not (
        set(train_df.index)
        & set(test_df.index)
    )

    assert not (
        set(validation_df.index)
        & set(test_df.index)
    )

    print("\nDataset partitions:")

    print(f"Training reviews: {len(train_df)}")

    print(
        f"Validation reviews: {len(validation_df)}"
    )

    print(
        f"Internal test reviews: {len(test_df)}"
    )

    print(
        f"Cross-task test reviews: {len(maide)}"
    )


    # -----------------------------------------------------
    # 8. Check source-target text overlap
    # -----------------------------------------------------

    def normalize_text(text):

        return " ".join(text.lower().split())

    development_texts = {
        normalize_text(text)
        for text in development_df["text"]
    }

    overlap_count = sum(
        normalize_text(text) in development_texts
        for text in maide["text"]
    )

    print(
        "\nExact normalized development-target "
        f"text overlap: {overlap_count}"
    )

    assert overlap_count == 0, (
        "Source-target text overlap detected."
    )

    # Save aggregate partition information

    partition_rows = []

    for name, frame in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        partition_rows.append({
            "split": name,
            "reviews": len(frame),
            "truthful_reviews": int(
                (frame["label"] == 0).sum()
            ),
            "deceptive_reviews": int(
                (frame["label"] == 1).sum()
            ),
        })

    pd.DataFrame(partition_rows).to_csv(
        RESULTS_DIR / "distilbert_ott_split_summary.csv",
        index=False,
    )


    # -----------------------------------------------------
    # 9. Load original pretrained tokenizer
    # -----------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("\nTokenizing training partition...")

    train_dataset = prepare_dataset(
        train_df,
        tokenizer,
    )

    print("\nTokenizing validation partition...")

    validation_dataset = prepare_dataset(
        validation_df,
        tokenizer,
    )


    # -----------------------------------------------------
    # 10. Initialize a fresh classification model
    # -----------------------------------------------------

    print("\nLoading original pretrained DistilBERT...")

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=2,
            id2label={
                0: "Truthful",
                1: "Deceptive",
            },
            label2id={
                "Truthful": 0,
                "Deceptive": 1,
            },
        )
    )


    # -----------------------------------------------------
    # 11. Training configuration
    # -----------------------------------------------------

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),

        num_train_epochs=EPOCHS,

        per_device_train_batch_size=BATCH_SIZE,

        per_device_eval_batch_size=BATCH_SIZE,

        learning_rate=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="f1",

        greater_is_better=True,

        save_total_limit=2,

        logging_strategy="steps",

        logging_steps=50,

        report_to="none",

        seed=SEED,

        dataloader_pin_memory=False,
    )


    # -----------------------------------------------------
    # 12. Create Trainer
    # -----------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=compute_metrics,
    )


    # -----------------------------------------------------
    # 13. Train once
    # -----------------------------------------------------

    print("\nStarting DistilBERT training...")

    trainer.train()

    print("\nEvaluating best validation checkpoint...")

    validation_results = trainer.evaluate()

    print(validation_results)

    print(
        "\nBest checkpoint:",
        trainer.state.best_model_checkpoint,
    )

    # Save training history

    pd.DataFrame(
        trainer.state.log_history
    ).to_csv(
        RESULTS_DIR
        / "distilbert_ott_training_history.csv",
        index=False,
    )

    # Save the selected model and tokenizer

    trainer.save_model(str(OUTPUT_DIR))

    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"\nModel saved to: {OUTPUT_DIR}")


    # -----------------------------------------------------
    # 14. Prepare final evaluation datasets
    # -----------------------------------------------------

    print("\nTokenizing internal test partition...")

    test_dataset = prepare_dataset(
        test_df,
        tokenizer,
    )

    print("\nTokenizing cross-task target dataset...")

    cross_task_dataset = prepare_dataset(
        maide,
        tokenizer,
    )


    # -----------------------------------------------------
    # 15. Internal traditional deception evaluation
    # -----------------------------------------------------

    internal_results = evaluate_model(
        trainer=trainer,
        dataset=test_dataset,
        class_names=["truthful", "deceptive"],
        evaluation_name="Internal Deception",
        dataset_name="Ott",
        file_prefix="distilbert_ott",
        training_samples=len(train_df),
    )


    # -----------------------------------------------------
    # 16. Cross-task evaluation
    # -----------------------------------------------------

    # The same trained model is evaluated on MAiDE-up.
    # No additional training or fine-tuning is performed.

    cross_task_results = evaluate_model(
        trainer=trainer,
        dataset=cross_task_dataset,
        class_names=[
            "Human-Written",
            "AI-Generated",
        ],
        evaluation_name="Cross-Task Transfer",
        dataset_name="MAiDE-up English",
        file_prefix="cross_task_distilbert",
        training_samples=len(train_df),
    )


    # -----------------------------------------------------
    # 17. Save aggregate experimental results
    # -----------------------------------------------------

    metrics_df = pd.DataFrame([
        internal_results,
        cross_task_results,
    ])

    metrics_df.to_csv(
        RESULTS_DIR
        / "distilbert_ott_cross_task_metrics.csv",
        index=False,
    )

    comparison = {
        "model": "DistilBERT",

        "internal_accuracy":
            internal_results["accuracy"],

        "cross_task_accuracy":
            cross_task_results["accuracy"],

        "accuracy_decline":
            internal_results["accuracy"]
            - cross_task_results["accuracy"],

        "cross_task_precision":
            cross_task_results["precision"],

        "cross_task_recall":
            cross_task_results["recall"],

        "cross_task_f1":
            cross_task_results["f1_score"],

        "cross_task_macro_f1":
            cross_task_results["macro_f1"],
    }

    comparison_df = pd.DataFrame([comparison])

    comparison_df.to_csv(
        RESULTS_DIR
        / "distilbert_ott_cross_task_comparison.csv",
        index=False,
    )


    # -----------------------------------------------------
    # 18. Print final comparison
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL DISTILBERT COMPARISON")
    print("=" * 70)

    print(
        comparison_df.round(4).to_string(
            index=False
        )
    )

    print(
        "\nInternal accuracy: "
        f"{internal_results['accuracy']:.2%}"
    )

    print(
        "Cross-task accuracy: "
        f"{cross_task_results['accuracy']:.2%}"
    )

    print(
        "Accuracy decline: "
        f"{comparison['accuracy_decline'] * 100:.2f} "
        "percentage points"
    )

    print("\nTraining and evaluation completed.")

    print(
        "Original research results and application "
        "models remain unchanged."
    )

    print(f"\nNew model: {OUTPUT_DIR}")

    print(f"Results directory: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
