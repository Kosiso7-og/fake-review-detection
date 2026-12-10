
from pathlib import Path

import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data/raw/deceptive-reviews.csv"
RESULTS_DIR = BASE_DIR / "results"

SEED = 42

MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=SEED
    ),
    "Linear SVM": LinearSVC(
        random_state=SEED
    ),
    "Multinomial Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1
    )
}


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    df = df[["text", "deceptive"]].dropna().copy()

    df["text"] = df["text"].astype(str)

    df["label"] = df["deceptive"].map({
        "truthful": 0,
        "deceptive": 1
    })

    assert df["label"].notna().all()

    df["label"] = df["label"].astype(int)

    # Original split: string labels
    original_train, original_test = train_test_split(
        df.index,
        test_size=0.20,
        random_state=SEED,
        stratify=df["deceptive"]
    )

    # Standardized split: numeric labels
    standard_train, standard_test = train_test_split(
        df.index,
        test_size=0.20,
        random_state=SEED,
        stratify=df["label"]
    )

    shared_train = len(
        set(original_train) & set(standard_train)
    )

    shared_test = len(
        set(original_test) & set(standard_test)
    )

    print("=" * 65)
    print("BASELINE CONSISTENCY AUDIT")
    print("=" * 65)

    print(f"\nTotal reviews: {len(df)}")
    print(f"Original training size: {len(original_train)}")
    print(f"Standard training size: {len(standard_train)}")
    print(f"Original test size: {len(original_test)}")
    print(f"Standard test size: {len(standard_test)}")

    print(f"\nShared training reviews: {shared_train}")
    print(f"Shared test reviews: {shared_test}")

    print(
        "Identical test membership:",
        set(original_test) == set(standard_test)
    )

    print(
        "Identical test order:",
        list(original_test) == list(standard_test)
    )

    conditions = [
        (
            "Original split - string labels",
            original_train,
            original_test,
            "deceptive"
        ),
        (
            "Original split - numeric labels",
            original_train,
            original_test,
            "label"
        ),
        (
            "Standard split - numeric labels",
            standard_train,
            standard_test,
            "label"
        )
    ]

    results = []

    for condition, train_idx, test_idx, label_col in conditions:

        print("\n" + "=" * 65)
        print(condition)
        print("=" * 65)

        X_train = df.loc[train_idx, "text"]
        X_test = df.loc[test_idx, "text"]

        y_train = df.loc[train_idx, label_col]
        y_test = df.loc[test_idx, label_col]

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000
        )

        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        for model_name, estimator in MODELS.items():

            model = clone(estimator)

            model.fit(X_train_tfidf, y_train)

            predictions = model.predict(X_test_tfidf)

            accuracy = accuracy_score(y_test, predictions)

            correct = int((predictions == y_test.to_numpy()).sum())

            print(
                f"{model_name}: "
                f"{accuracy:.4%} "
                f"({correct}/{len(y_test)})"
            )

            results.append({
                "condition": condition,
                "model": model_name,
                "accuracy": accuracy,
                "correct_predictions": correct,
                "test_samples": len(y_test),
                "seed": SEED
            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "baseline_consistency_audit.csv",
        index=False
    )

    split_summary = pd.DataFrame([{
        "seed": SEED,
        "original_training_size": len(original_train),
        "standard_training_size": len(standard_train),
        "original_test_size": len(original_test),
        "standard_test_size": len(standard_test),
        "shared_training_reviews": shared_train,
        "shared_test_reviews": shared_test,
        "identical_test_membership":
            set(original_test) == set(standard_test),
        "identical_test_order":
            list(original_test) == list(standard_test)
    }])

    split_summary.to_csv(
        RESULTS_DIR / "baseline_split_audit.csv",
        index=False
    )

    comparison = results_df.pivot(
        index="model",
        columns="condition",
        values="accuracy"
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON - ACCURACY (%)")
    print("=" * 65)

    print((comparison * 100).round(4).to_string())

    print("\nAudit completed.")
    print("Original experiment results remain unchanged.")


if __name__ == "__main__":
    main()
