
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)


# -----------------------------------------
# 1. File paths and experimental settings
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

OTT_PATH = BASE_DIR / "data/raw/deceptive-reviews.csv"

MAIDE_PATH = BASE_DIR / "data/processed/maide_english.csv"

RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42


# -----------------------------------------
# 2. Model configurations
# -----------------------------------------

MODELS = {
    "logistic_regression": (
        "Logistic Regression",
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    ),

    "svm": (
        "Linear SVM",
        LinearSVC(
            random_state=RANDOM_STATE,
        ),
    ),

    "naive_bayes": (
        "Multinomial Naive Bayes",
        MultinomialNB(),
    ),

    "random_forest": (
        "Random Forest",
        RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    ),
}


# -----------------------------------------
# 3. Evaluation helper
# -----------------------------------------

def calculate_metrics(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "f1_score": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# -----------------------------------------
# 4. Main experiment
# -----------------------------------------

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("CROSS-TASK GENERALIZATION EXPERIMENT")
    print("Traditional Deception -> AI-Generated Reviews")
    print("=" * 65)

    # Load source and target datasets
    ott = pd.read_csv(OTT_PATH)

    maide = pd.read_csv(MAIDE_PATH)

    ott = ott[["text", "deceptive"]].dropna().copy()

    maide = maide[
        ["review_text", "label"]
    ].dropna().copy()

    ott["text"] = ott["text"].astype(str)

    maide["review_text"] = (
        maide["review_text"].astype(str)
    )

    # Convert traditional deception labels
    ott["label"] = ott["deceptive"].map({
        "truthful": 0,
        "deceptive": 1,
    })

    # Validate label configurations
    assert ott["label"].notna().all(), (
        "Unexpected Ott labels."
    )

    assert set(ott["label"].unique()) == {0, 1}

    assert set(maide["label"].unique()) == {0, 1}, (
        "Unexpected MAiDE-up labels."
    )

    ott["label"] = ott["label"].astype(int)

    maide["label"] = maide["label"].astype(int)

    print("\nOtt class distribution:")
    print(ott["label"].value_counts().sort_index())

    print("\nMAiDE-up class distribution:")
    print(maide["label"].value_counts().sort_index())


    # -----------------------------------------
    # 5. Reproduce the original Ott split
    # -----------------------------------------

    X_train, X_internal, y_train, y_internal = (
        train_test_split(
            ott["text"],
            ott["label"],
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=ott["label"],
        )
    )

    X_external = maide["review_text"]

    y_external = maide["label"]

    print(f"\nTraining reviews: {len(X_train)}")

    print(f"Internal test reviews: {len(X_internal)}")

    print(f"Cross-task test reviews: {len(X_external)}")


    # -----------------------------------------
    # 6. Check exact normalized text overlap
    # -----------------------------------------

    def normalize_text(text):
        return " ".join(text.lower().split())

    training_texts = {
        normalize_text(text)
        for text in X_train
    }

    overlap_count = sum(
        normalize_text(text) in training_texts
        for text in X_external
    )

    print(
        "\nExact normalized training-target overlap:",
        overlap_count,
    )

    if overlap_count > 0:
        raise ValueError(
            "Training-target text overlap detected. "
            "Inspect the overlapping records before "
            "continuing."
        )


    # -----------------------------------------
    # 7. Fit TF-IDF using Ott training data only
    # -----------------------------------------

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
    )

    X_train_tfidf = vectorizer.fit_transform(
        X_train
    )

    X_internal_tfidf = vectorizer.transform(
        X_internal
    )

    X_external_tfidf = vectorizer.transform(
        X_external
    )

    print(
        "\nTF-IDF features:",
        X_train_tfidf.shape[1],
    )

    results = []
    comparisons = []


    # -----------------------------------------
    # 8. Train and evaluate each model
    # -----------------------------------------

    for model_id, (model_name, model) in MODELS.items():

        print("\n" + "=" * 65)
        print(model_name)
        print("=" * 65)

        # Train exclusively on Ott reviews
        model.fit(X_train_tfidf, y_train)

        # Internal deception evaluation
        internal_predictions = model.predict(
            X_internal_tfidf
        )

        # Cross-task AI review evaluation
        external_predictions = model.predict(
            X_external_tfidf
        )

        internal_metrics = calculate_metrics(
            y_internal,
            internal_predictions,
        )

        external_metrics = calculate_metrics(
            y_external,
            external_predictions,
        )

        results.append({
            "model": model_name,
            "training_dataset": "Ott",
            "evaluation_dataset": "Ott",
            "evaluation": "Internal Deception",
            "positive_class": "Deceptive",
            "training_samples": len(X_train),
            "testing_samples": len(X_internal),
            **internal_metrics,
        })

        results.append({
            "model": model_name,
            "training_dataset": "Ott",
            "evaluation_dataset": "MAiDE-up English",
            "evaluation": "Cross-Task Transfer",
            "positive_class": "AI-Generated",
            "training_samples": len(X_train),
            "testing_samples": len(X_external),
            **external_metrics,
        })

        accuracy_difference = (
            internal_metrics["accuracy"]
            - external_metrics["accuracy"]
        )

        comparisons.append({
            "model": model_name,
            "internal_accuracy": internal_metrics["accuracy"],
            "cross_task_accuracy": external_metrics["accuracy"],
            "accuracy_decline": accuracy_difference,
            "cross_task_precision": external_metrics["precision"],
            "cross_task_recall": external_metrics["recall"],
            "cross_task_f1": external_metrics["f1_score"],
            "cross_task_macro_f1": external_metrics["macro_f1"],
        })

        print(
            "\nInternal accuracy: "
            f"{internal_metrics['accuracy']:.2%}"
        )

        print(
            "Cross-task accuracy: "
            f"{external_metrics['accuracy']:.2%}"
        )

        print(
            "Accuracy decline: "
            f"{accuracy_difference * 100:.2f} "
            "percentage points"
        )

        print("\nCross-task classification report:")

        print(
            classification_report(
                y_external,
                external_predictions,
                labels=[0, 1],
                target_names=[
                    "Human-Written",
                    "AI-Generated",
                ],
                zero_division=0,
            )
        )


        # -----------------------------------------
        # 9. Save cross-task classification report
        # -----------------------------------------

        report = classification_report(
            y_external,
            external_predictions,
            labels=[0, 1],
            target_names=[
                "Human-Written",
                "AI-Generated",
            ],
            output_dict=True,
            zero_division=0,
        )

        report_path = (
            RESULTS_DIR
            / f"cross_task_{model_id}_report.csv"
        )

        pd.DataFrame(report).transpose().to_csv(
            report_path
        )


        # -----------------------------------------
        # 10. Save cross-task confusion matrix
        # -----------------------------------------

        matrix = confusion_matrix(
            y_external,
            external_predictions,
            labels=[0, 1],
        )

        print("Cross-task confusion matrix:")
        print(matrix)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[
                "Human-Written",
                "AI-Generated",
            ],
        )

        fig, ax = plt.subplots(figsize=(7, 6))

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )

        ax.set_title(
            f"{model_name}\nOtt to MAiDE-up Transfer"
        )

        ax.set_ylabel("Actual target class")
        ax.set_xlabel("Mapped source prediction")

        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR
            / f"cross_task_{model_id}_confusion_matrix.png",
            dpi=300,
        )

        plt.close(fig)


    # -----------------------------------------
    # 11. Save aggregate results
    # -----------------------------------------

    results_df = pd.DataFrame(results)

    comparison_df = pd.DataFrame(comparisons)

    results_df.to_csv(
        RESULTS_DIR / "cross_task_metrics.csv",
        index=False,
    )

    comparison_df.to_csv(
        RESULTS_DIR / "cross_task_comparison.csv",
        index=False,
    )


    # -----------------------------------------
    # 12. Save comparison visualization
    # -----------------------------------------

    ax = comparison_df.set_index("model")[
        ["internal_accuracy", "cross_task_accuracy"]
    ].mul(100).plot(
        kind="bar",
        figsize=(10, 6),
        color=["#2563eb", "#14b8a6"],
        rot=15,
    )

    ax.set_title(
        "Traditional Deception to AI Review Transfer"
    )

    ax.set_ylabel("Accuracy (%)")

    ax.set_xlabel("Model")

    ax.set_ylim(0, 100)

    ax.legend([
        "Internal Deception",
        "Cross-Task Transfer",
    ])

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "cross_task_accuracy_comparison.png",
        dpi=300,
    )

    plt.close()


    # -----------------------------------------
    # 13. Print final results
    # -----------------------------------------

    print("\n" + "=" * 65)
    print("FINAL CROSS-TASK COMPARISON")
    print("=" * 65)

    print(
        comparison_df.round(4).to_string(
            index=False
        )
    )

    print("\nExperiment completed.")

    print("\nResults saved to:")
    print(RESULTS_DIR)

    print(
        "\nOriginal research results and saved "
        "application models remain unchanged."
    )


if __name__ == "__main__":
    main()
