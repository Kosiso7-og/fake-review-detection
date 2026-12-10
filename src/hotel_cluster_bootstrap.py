
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

INPUT_PATH = Path(
    "results/svm_distilbert_comparison.csv"
)

SUMMARY_OUTPUT = Path(
    "results/hotel_cluster_bootstrap_summary.csv"
)

HOTEL_OUTPUT = Path(
    "results/hotel_cluster_accuracy_differences.csv"
)

DISTRIBUTION_OUTPUT = Path(
    "results/hotel_cluster_bootstrap_distribution.csv"
)

RANDOM_STATE = 42
N_BOOTSTRAPS = 10000
CONFIDENCE_LEVEL = 0.95


# ---------------------------------------------------------
# 2. Load existing paired predictions
# ---------------------------------------------------------

print("=" * 70)
print("PAIRED HOTEL-CLUSTER BOOTSTRAP")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "Hotel Name",
    "label",
    "svm_prediction",
    "distilbert_prediction",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

assert len(df) == 400, (
    "Expected 400 test reviews."
)

assert df[required_columns].notna().all().all(), (
    "Missing hotel identifiers, labels, or predictions."
)

for column in [
    "label",
    "svm_prediction",
    "distilbert_prediction",
]:
    assert df[column].isin([0, 1]).all(), (
        f"Unexpected values in {column}."
    )


# ---------------------------------------------------------
# 3. Calculate paired correctness indicators
# ---------------------------------------------------------

df["svm_correct"] = (
    df["svm_prediction"] == df["label"]
).astype(int)

df["distilbert_correct"] = (
    df["distilbert_prediction"] == df["label"]
).astype(int)

df["correctness_difference"] = (
    df["distilbert_correct"]
    - df["svm_correct"]
)

svm_accuracy = df["svm_correct"].mean()

distilbert_accuracy = (
    df["distilbert_correct"].mean()
)

observed_difference = (
    distilbert_accuracy - svm_accuracy
)

both_correct = int(
    (
        (df["svm_correct"] == 1)
        & (df["distilbert_correct"] == 1)
    ).sum()
)

both_wrong = int(
    (
        (df["svm_correct"] == 0)
        & (df["distilbert_correct"] == 0)
    ).sum()
)

svm_only_correct = int(
    (
        (df["svm_correct"] == 1)
        & (df["distilbert_correct"] == 0)
    ).sum()
)

distilbert_only_correct = int(
    (
        (df["svm_correct"] == 0)
        & (df["distilbert_correct"] == 1)
    ).sum()
)


# ---------------------------------------------------------
# 4. Verify original midterm results
# ---------------------------------------------------------

assert df["svm_correct"].sum() == 370, (
    "SVM results differ from the original midterm."
)

assert df["distilbert_correct"].sum() == 376, (
    "DistilBERT results differ from the original midterm."
)

assert (
    both_correct,
    both_wrong,
    svm_only_correct,
    distilbert_only_correct,
) == (354, 8, 16, 22), (
    "Paired counts differ from the original midterm."
)

print("\nORIGINAL RESULT VERIFICATION")
print("-" * 70)

print(f"Test reviews: {len(df)}")
print(f"SVM accuracy: {svm_accuracy * 100:.2f}%")
print(
    f"DistilBERT accuracy: "
    f"{distilbert_accuracy * 100:.2f}%"
)
print(
    f"Observed accuracy difference: "
    f"{observed_difference * 100:.2f} percentage points"
)

print(f"Both correct: {both_correct}")
print(f"Both wrong: {both_wrong}")
print(f"SVM only correct: {svm_only_correct}")
print(
    f"DistilBERT only correct: "
    f"{distilbert_only_correct}"
)

print("Original result verification: PASSED")


# ---------------------------------------------------------
# 5. Aggregate results by hotel
# ---------------------------------------------------------

hotel_summary = (
    df.groupby("Hotel Name", sort=True)
    .agg(
        reviews=("label", "size"),
        svm_correct=("svm_correct", "sum"),
        distilbert_correct=(
            "distilbert_correct",
            "sum"
        ),
        correct_difference=(
            "correctness_difference",
            "sum"
        ),
    )
    .reset_index()
)

hotel_summary["svm_accuracy"] = (
    hotel_summary["svm_correct"]
    / hotel_summary["reviews"]
)

hotel_summary["distilbert_accuracy"] = (
    hotel_summary["distilbert_correct"]
    / hotel_summary["reviews"]
)

hotel_summary["accuracy_difference_pp"] = (
    hotel_summary["correct_difference"]
    / hotel_summary["reviews"]
    * 100
)

n_hotels = len(hotel_summary)

assert n_hotels == 20, (
    "Expected 20 unique test hotels."
)

assert hotel_summary["reviews"].eq(20).all(), (
    "Expected 20 reviews per hotel."
)

assert hotel_summary["reviews"].sum() == 400

print("\nHOTEL-LEVEL STRUCTURE")
print("-" * 70)

print(f"Unique test hotels: {n_hotels}")
print("Reviews per hotel: 20")

print(
    "Hotels favoring DistilBERT:",
    int(
        (
            hotel_summary["correct_difference"] > 0
        ).sum()
    )
)

print(
    "Hotels favoring SVM:",
    int(
        (
            hotel_summary["correct_difference"] < 0
        ).sum()
    )
)

print(
    "Hotels with equal accuracy:",
    int(
        (
            hotel_summary["correct_difference"] == 0
        ).sum()
    )
)


# ---------------------------------------------------------
# 6. Paired hotel-level bootstrap
#
# Sample entire hotels with replacement.
#
# All reviews and both models' predictions remain
# together within each sampled hotel.
# ---------------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

hotel_differences = (
    hotel_summary["correct_difference"]
    .to_numpy()
)

hotel_review_counts = (
    hotel_summary["reviews"]
    .to_numpy()
)

sampled_indices = rng.integers(
    low=0,
    high=n_hotels,
    size=(N_BOOTSTRAPS, n_hotels),
)

bootstrap_correct_differences = (
    hotel_differences[sampled_indices]
    .sum(axis=1)
)

bootstrap_review_counts = (
    hotel_review_counts[sampled_indices]
    .sum(axis=1)
)

bootstrap_differences = (
    bootstrap_correct_differences
    / bootstrap_review_counts
)


# ---------------------------------------------------------
# 7. Calculate percentile confidence interval
# ---------------------------------------------------------

alpha = 1 - CONFIDENCE_LEVEL

lower_bound, upper_bound = np.quantile(
    bootstrap_differences,
    [
        alpha / 2,
        1 - alpha / 2,
    ],
)

bootstrap_standard_error = np.std(
    bootstrap_differences,
    ddof=1,
)

contains_zero = bool(
    lower_bound <= 0 <= upper_bound
)

print("\nHOTEL-CLUSTER BOOTSTRAP RESULTS")
print("-" * 70)

print(f"Bootstrap iterations: {N_BOOTSTRAPS}")
print(f"Random seed: {RANDOM_STATE}")
print(
    f"Confidence level: "
    f"{CONFIDENCE_LEVEL * 100:.0f}%"
)

print(
    f"Observed accuracy difference: "
    f"{observed_difference * 100:.2f} "
    "percentage points"
)

print(
    f"95% confidence interval: "
    f"[{lower_bound * 100:.2f}, "
    f"{upper_bound * 100:.2f}] "
    "percentage points"
)

print(
    f"Bootstrap standard error: "
    f"{bootstrap_standard_error * 100:.4f} "
    "percentage points"
)

print(f"Confidence interval contains zero: {contains_zero}")


# ---------------------------------------------------------
# 8. Interpretation
# ---------------------------------------------------------

print("\nINTERPRETATION")
print("-" * 70)

if contains_zero:
    print(
        "The hotel-clustered confidence interval "
        "includes zero."
    )

    print(
        "The interval does not establish a clear "
        "accuracy advantage for either model."
    )

elif lower_bound > 0:
    print(
        "The hotel-clustered confidence interval "
        "is entirely positive."
    )

    print(
        "The interval supports an accuracy advantage "
        "for DistilBERT under this evaluation."
    )

else:
    print(
        "The hotel-clustered confidence interval "
        "is entirely negative."
    )

    print(
        "The interval supports an accuracy advantage "
        "for SVM under this evaluation."
    )

print(
    "\nThis interval estimates test-set uncertainty "
    "for the existing fitted models."
)

print(
    "It does not measure variability from repeated "
    "model training or alternative training splits."
)

print(
    "The analysis assumes hotels are independent "
    "sampling units."
)

print(
    "Only 20 test hotels are available, so the "
    "interval should be interpreted cautiously."
)


# ---------------------------------------------------------
# 9. Save aggregate results
# ---------------------------------------------------------

summary = pd.DataFrame([
    {
        "test_reviews": len(df),
        "test_hotels": n_hotels,
        "reviews_per_hotel": 20,
        "bootstrap_iterations": N_BOOTSTRAPS,
        "random_seed": RANDOM_STATE,
        "confidence_level": CONFIDENCE_LEVEL,
        "svm_accuracy": svm_accuracy,
        "distilbert_accuracy": distilbert_accuracy,
        "accuracy_difference_pp": (
            observed_difference * 100
        ),
        "ci_lower_pp": lower_bound * 100,
        "ci_upper_pp": upper_bound * 100,
        "bootstrap_standard_error_pp": (
            bootstrap_standard_error * 100
        ),
        "confidence_interval_contains_zero": (
            contains_zero
        ),
        "resampling_unit": "hotel",
        "method": "paired_cluster_percentile_bootstrap",
    }
])

summary.to_csv(
    SUMMARY_OUTPUT,
    index=False
)

hotel_summary.to_csv(
    HOTEL_OUTPUT,
    index=False
)

pd.DataFrame({
    "iteration": np.arange(
        1,
        N_BOOTSTRAPS + 1
    ),
    "accuracy_difference_pp": (
        bootstrap_differences * 100
    ),
}).to_csv(
    DISTRIBUTION_OUTPUT,
    index=False
)

print("\nFILES SAVED")
print("-" * 70)

print(SUMMARY_OUTPUT)
print(HOTEL_OUTPUT)
print(DISTRIBUTION_OUTPUT)

print("\n" + "=" * 70)
print("HOTEL-CLUSTER BOOTSTRAP COMPLETE")
print("=" * 70)
