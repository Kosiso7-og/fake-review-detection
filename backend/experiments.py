
from pathlib import Path

import pandas as pd

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"


# --------------------------------------------------
# Initialize experiments router
# --------------------------------------------------

router = APIRouter(
    prefix="/experiments",
    tags=["Experimental Results"]
)


# --------------------------------------------------
# Read classification report
# --------------------------------------------------

def read_classification_report(
    filename,
    model_name,
    positive_class
):
    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Results file not found: {filename}"
        )

    report = pd.read_csv(file_path, index_col=0)

    return {
        "model": model_name,
        "accuracy": float(
            report.loc["accuracy", "precision"]
        ),
        "precision": float(
            report.loc[positive_class, "precision"]
        ),
        "recall": float(
            report.loc[positive_class, "recall"]
        ),
        "f1_score": float(
            report.loc[positive_class, "f1-score"]
        ),
        "macro_f1": float(
            report.loc["macro avg", "f1-score"]
        ),
        "test_samples": int(
            report.loc["weighted avg", "support"]
        ),
        "positive_class": positive_class
    }


# --------------------------------------------------
# Read external evaluation metrics
# --------------------------------------------------

def read_external_metrics(filename):

    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Results file not found: {filename}"
        )

    metrics = pd.read_csv(file_path).iloc[0]

    tn = int(metrics["tn"])
    fp = int(metrics["fp"])
    fn = int(metrics["fn"])
    tp = int(metrics["tp"])

    return {
        "model": str(metrics["model"]),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision_ai"]),
        "recall": float(metrics["recall_ai"]),
        "f1_score": float(metrics["f1_ai"]),
        "test_samples": tn + fp + fn + tp,
        "positive_class": "AI",
        "confusion_matrix": [
            [tn, fp],
            [fn, tp]
        ]
    }


# --------------------------------------------------
# Helper function for reading research CSV files
# --------------------------------------------------

def read_results_csv(filename):

    file_path = RESULTS_DIR / filename

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Results file not found: {filename}"
        )

    return pd.read_csv(file_path)


# --------------------------------------------------
# Experimental overview endpoint
# --------------------------------------------------

@router.get("/overview")
def experiments_overview():

    return {
        "experiments": [
            {
                "id": "task_a",
                "name": "Traditional Deception Detection",
                "dataset": "Deceptive Opinion Spam Corpus",
                "classification_task": "Truthful vs Deceptive",
                "evaluation": "Random stratified split",
                "models": [
                    read_classification_report(
                        "logistic_regression_report.csv",
                        "Logistic Regression",
                        "deceptive"
                    ),
                    read_classification_report(
                        "svm_report.csv",
                        "Linear SVM",
                        "deceptive"
                    ),
                    read_classification_report(
                        "naive_bayes_report.csv",
                        "Naive Bayes",
                        "deceptive"
                    ),
                    read_classification_report(
                        "random_forest_report.csv",
                        "Random Forest",
                        "deceptive"
                    ),
                    read_classification_report(
                        "distilbert_ott_report.csv",
                        "DistilBERT",
                        "deceptive"
                    )
                ]
            },
            {
                "id": "task_b",
                "name": "AI-Generated Review Detection",
                "dataset": "MAiDE-up English",
                "classification_task": "Human vs AI",
                "evaluation": "Random stratified split",
                "models": [
                    read_classification_report(
                        "maide_logistic_regression_report.csv",
                        "Logistic Regression",
                        "AI-Generated"
                    ),
                    read_classification_report(
                        "maide_svm_report.csv",
                        "Linear SVM",
                        "AI-Generated"
                    ),
                    read_classification_report(
                        "maide_naive_bayes_report.csv",
                        "Naive Bayes",
                        "AI-Generated"
                    ),
                    read_classification_report(
                        "maide_random_forest_report.csv",
                        "Random Forest",
                        "AI-Generated"
                    ),
                    read_classification_report(
                        "distilbert_report.csv",
                        "DistilBERT",
                        "AI"
                    )
                ]
            },
            {
                "id": "hotel_disjoint",
                "name": "Hotel-Disjoint Evaluation",
                "dataset": "MAiDE-up English",
                "classification_task": "Human vs AI",
                "evaluation": "Hotel-disjoint split",
                "models": [
                    read_classification_report(
                        "maide_hotel_svm_report.csv",
                        "Linear SVM",
                        "AI"
                    ),
                    read_classification_report(
                        "distilbert_hotel_report.csv",
                        "DistilBERT",
                        "AI"
                    )
                ]
            },
            {
                "id": "external_generalization",
                "name": "External Generalization",
                "dataset": "Ott/Llama External",
                "classification_task": "Human vs AI",
                "evaluation": "Cross-dataset and cross-generator",
                "models": [
                    read_external_metrics(
                        "llama_external_svm_metrics.csv"
                    ),
                    read_external_metrics(
                        "llama_external_distilbert_metrics.csv"
                    )
                ]
            },
            {
                "id": "cross_task",
                "name": "Cross-Task Generalization",
                "dataset": "Ott to MAiDE-up English",
                "classification_task": (
                    "Traditional Deception to AI Detection"
                ),
                "evaluation": (
                    "Cross-task and cross-dataset transfer"
                ),
                "models": [
                    model["cross_task_metrics"]
                    for model in
                    cross_task_generalization()["models"]
                ]
            }
        ]
    }


# --------------------------------------------------
# Confusion matrix file mapping
# --------------------------------------------------

CONFUSION_MATRIX_FILES = {

    "task_a": {
        "logistic_regression":
            "logistic_regression_confusion_matrix.png",

        "svm":
            "svm_confusion_matrix.png",

        "naive_bayes":
            "naive_bayes_confusion_matrix.png",

        "random_forest":
            "random_forest_confusion_matrix.png",

        "distilbert":
            "distilbert_ott_confusion_matrix.png"
    },

    "task_b": {
        "logistic_regression":
            "maide_logistic_regression_confusion_matrix.png",

        "svm":
            "maide_svm_confusion_matrix.png",

        "naive_bayes":
            "maide_naive_bayes_confusion_matrix.png",

        "random_forest":
            "maide_random_forest_confusion_matrix.png",

        "distilbert":
            "distilbert_confusion_matrix.png"
    },

    "hotel_disjoint": {
        "svm":
            "maide_hotel_svm_confusion_matrix.png",

        "distilbert":
            "distilbert_hotel_confusion_matrix.png"
    },

    "external_generalization": {
        "svm":
            "llama_external_svm_confusion_matrix.png",

        "distilbert":
            "llama_external_distilbert_confusion_matrix.png"
    },

    "cross_task": {
        "logistic_regression":
            "cross_task_logistic_regression_confusion_matrix.png",

        "svm":
            "cross_task_svm_confusion_matrix.png",

        "naive_bayes":
            "cross_task_naive_bayes_confusion_matrix.png",

        "random_forest":
            "cross_task_random_forest_confusion_matrix.png",

        "distilbert":
            "cross_task_distilbert_confusion_matrix.png"
    }
}


# --------------------------------------------------
# List available confusion matrices
# --------------------------------------------------

@router.get("/confusion-matrices")
def list_confusion_matrices():

    matrices = []

    for experiment_id, models in CONFUSION_MATRIX_FILES.items():

        for model_id, filename in models.items():

            file_path = RESULTS_DIR / filename

            matrices.append({
                "experiment_id": experiment_id,
                "model_id": model_id,
                "available": file_path.is_file(),
                "image_url": (
                    f"/experiments/confusion-matrix/"
                    f"{experiment_id}/{model_id}"
                )
            })

    return {
        "total": len(matrices),
        "available": sum(
            matrix["available"] for matrix in matrices
        ),
        "confusion_matrices": matrices
    }


# --------------------------------------------------
# Retrieve a specific confusion matrix
# --------------------------------------------------

@router.get("/confusion-matrix/{experiment_id}/{model_id}")
def get_confusion_matrix(
    experiment_id: str,
    model_id: str
):

    experiment = CONFUSION_MATRIX_FILES.get(
        experiment_id
    )

    if experiment is None:
        raise HTTPException(
            status_code=404,
            detail="Experiment not found."
        )

    filename = experiment.get(model_id)

    if filename is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "Confusion matrix not available "
                "for this model."
            )
        )

    file_path = RESULTS_DIR / filename

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Confusion matrix file not found."
        )

    return FileResponse(
        path=file_path,
        media_type="image/png"
    )


# --------------------------------------------------
# Repeated hotel-disjoint robustness evaluation
# --------------------------------------------------

@router.get("/robustness")
def robustness_results():

    repeated = read_results_csv(
        "maide_hotel_svm_repeated_results.csv"
    )

    summary = read_results_csv(
        "maide_hotel_svm_repeated_summary.csv"
    )

    summary = summary.rename(
        columns={summary.columns[0]: "statistic"}
    )

    return {
        "experiment": "Repeated Hotel-Disjoint Evaluation",
        "model": "Linear SVM",
        "dataset": "MAiDE-up English",
        "total_runs": len(repeated),
        "seeds": repeated["seed"].tolist(),
        "zero_hotel_overlap": bool(
            (repeated["hotel_overlap"] == 0).all()
        ),
        "runs": repeated.to_dict(orient="records"),
        "summary": summary.set_index(
            "statistic"
        ).to_dict(orient="index")
    }


# --------------------------------------------------
# Statistical significance and paired comparison
# --------------------------------------------------

@router.get("/statistical-comparison")
def statistical_comparison():

    results = read_results_csv(
        "svm_distilbert_mcnemar_summary.csv"
    )

    row = results.iloc[0]

    p_value = float(row["mcnemar_exact_p_value"])
    alpha = float(row["alpha"])

    significant = p_value < alpha

    return {
        "experiment": "Hotel-Disjoint Evaluation",
        "dataset": "MAiDE-up English",
        "models": [
            "Linear SVM",
            "DistilBERT"
        ],
        "test_reviews": int(row["test_reviews"]),
        "svm_accuracy": float(row["svm_accuracy"]),
        "distilbert_accuracy": float(
            row["distilbert_accuracy"]
        ),
        "accuracy_difference": float(
            row["accuracy_difference"]
        ),
        "paired_comparison": {
            "both_correct": int(row["both_correct"]),
            "both_wrong": int(row["both_wrong"]),
            "svm_only_correct": int(
                row["svm_only_correct"]
            ),
            "distilbert_only_correct": int(
                row["distilbert_only_correct"]
            ),
            "total_disagreements": int(
                row["total_disagreements"]
            )
        },
        "statistical_test": {
            "name": "Exact McNemar Test",
            "p_value": p_value,
            "alpha": alpha,
            "statistically_significant": significant,
            "conclusion": (
                "The observed performance difference "
                "is statistically significant."
                if significant
                else
                "The observed performance difference "
                "is not statistically significant."
            )
        }
    }


# --------------------------------------------------
# Helper function for summarizing dataset splits
# --------------------------------------------------

def summarize_dataset_split(data, review_column):

    partitions = []

    for split_name in ["train", "validation", "test"]:

        subset = data[data["split"] == split_name]

        if subset.empty:
            continue

        partitions.append({
            "split": split_name,
            "hotels": int(
                subset["hotel_name"].nunique()
            ),
            "reviews": int(
                subset[review_column].sum()
            ),
            "human_reviews": int(
                subset["human_reviews"].sum()
            ),
            "ai_reviews": int(
                subset["ai_reviews"].sum()
            )
        })

    train_hotels = set(
        data.loc[
            data["split"] == "train",
            "hotel_name"
        ]
    )

    validation_hotels = set(
        data.loc[
            data["split"] == "validation",
            "hotel_name"
        ]
    )

    test_hotels = set(
        data.loc[
            data["split"] == "test",
            "hotel_name"
        ]
    )

    return {
        "total_hotels": int(
            data["hotel_name"].nunique()
        ),
        "total_reviews": int(
            data[review_column].sum()
        ),
        "partitions": partitions,
        "hotel_overlap": {
            "train_test": len(
                train_hotels & test_hotels
            ),
            "train_validation": (
                len(train_hotels & validation_hotels)
                if validation_hotels else None
            ),
            "validation_test": (
                len(validation_hotels & test_hotels)
                if validation_hotels else None
            )
        }
    }


# --------------------------------------------------
# Dataset partitioning and hotel overlap
# --------------------------------------------------

@router.get("/dataset-splits")
def dataset_splits():

    svm_split = read_results_csv(
        "maide_hotel_disjoint_split.csv"
    )

    distilbert_split = read_results_csv(
        "maide_hotel_transformer_split_summary.csv"
    )

    ott_split = read_results_csv(
        "distilbert_ott_split_summary.csv"
    )

    svm_test_hotels = set(
        svm_split.loc[
            svm_split["split"] == "test",
            "hotel_name"
        ]
    )

    distilbert_test_hotels = set(
        distilbert_split.loc[
            distilbert_split["split"] == "test",
            "hotel_name"
        ]
    )

    return {
        "dataset": "MAiDE-up English",
        "evaluation": "Hotel-disjoint split",
        "same_test_hotels": (
            svm_test_hotels == distilbert_test_hotels
        ),
        "models": {
            "svm": summarize_dataset_split(
                svm_split,
                "total_reviews"
            ),
            "distilbert": summarize_dataset_split(
                distilbert_split,
                "reviews"
            )
        },
        "ott_transformer": {
            "dataset": "Deceptive Opinion Spam Corpus",
            "model": "DistilBERT",
            "evaluation": "Random stratified split",
            "random_state": 42,
            "total_reviews": int(
                ott_split["reviews"].sum()
            ),
            "total_truthful": int(
                ott_split["truthful_reviews"].sum()
            ),
            "total_deceptive": int(
                ott_split["deceptive_reviews"].sum()
            ),
            "partitions": ott_split.to_dict(
                orient="records"
            )
        }
    }


# --------------------------------------------------
# External generalization evaluation
# --------------------------------------------------

@router.get("/external-generalization")
def external_generalization():

    svm = read_external_metrics(
        "llama_external_svm_metrics.csv"
    )

    distilbert = read_external_metrics(
        "llama_external_distilbert_metrics.csv"
    )

    svm_internal = read_classification_report(
        "maide_hotel_svm_report.csv",
        "Linear SVM",
        "AI"
    )

    distilbert_internal = read_classification_report(
        "distilbert_hotel_report.csv",
        "DistilBERT",
        "AI"
    )

    length_overlap = read_results_csv(
        "llama_length_overlap_metrics.csv"
    )

    matched = read_results_csv(
        "llama_matched_metrics.csv"
    )

    length_by_class = read_results_csv(
        "llama_review_length_by_class.csv"
    )

    length_distribution = read_results_csv(
        "llama_review_length_distribution.csv"
    )

    return {
        "experiment": "External Generalization",
        "dataset": "Ott/Llama External",
        "evaluation": "Cross-dataset and cross-generator",
        "total_reviews": int(
            length_by_class["count"].sum()
        ),
        "models": {
            "svm": {
                "external_metrics": svm,
                "internal_accuracy": svm_internal["accuracy"],
                "accuracy_decline": (
                    svm_internal["accuracy"] - svm["accuracy"]
                )
            },
            "distilbert": {
                "external_metrics": distilbert,
                "internal_accuracy": distilbert_internal["accuracy"],
                "accuracy_decline": (
                    distilbert_internal["accuracy"]
                    - distilbert["accuracy"]
                )
            }
        },
        "review_length_by_class": length_by_class.to_dict(
            orient="records"
        ),
        "review_length_distribution": length_distribution.to_dict(
            orient="records"
        ),
        "length_overlap_evaluation": length_overlap.to_dict(
            orient="records"
        ),
        "length_sentiment_matched_evaluation": matched.to_dict(
            orient="records"
        )
    }


# --------------------------------------------------
# Comparative error analysis
# --------------------------------------------------

@router.get("/error-analysis")
def error_analysis():

    errors_by_class = read_results_csv(
        "llama_external_errors_by_class.csv"
    )

    errors_by_length = read_results_csv(
        "llama_external_errors_by_length.csv"
    )

    errors_by_sentiment = read_results_csv(
        "llama_external_errors_by_sentiment.csv"
    )

    accuracy_by_length = read_results_csv(
        "llama_accuracy_by_length_and_class.csv"
    )

    shared_errors = errors_by_class.loc[
        errors_by_class["outcome"] == "Both Wrong"
    ].iloc[0]

    human_errors = int(shared_errors["Human"])
    ai_errors = int(shared_errors["AI"])

    total_shared_errors = human_errors + ai_errors

    return {
        "experiment": "Comparative External Error Analysis",
        "dataset": "Ott/Llama External",
        "total_reviews": int(
            errors_by_class[["Human", "AI"]].sum().sum()
        ),
        "shared_errors": {
            "total": total_shared_errors,
            "human_false_positives": human_errors,
            "ai_false_negatives": ai_errors,
            "ai_error_proportion": (
                ai_errors / total_shared_errors
                if total_shared_errors else 0
            )
        },
        "errors_by_class": errors_by_class.to_dict(
            orient="records"
        ),
        "errors_by_length": errors_by_length.to_dict(
            orient="records"
        ),
        "errors_by_sentiment": errors_by_sentiment.to_dict(
            orient="records"
        ),
        "accuracy_by_length_and_class": accuracy_by_length.to_dict(
            orient="records"
        ),
        "accuracy_by_length_unit": "percent"
    }


# --------------------------------------------------
# Linguistic feature analysis
# --------------------------------------------------

@router.get("/linguistic-analysis")
def linguistic_analysis():

    feature_summary = read_results_csv(
        "llama_linguistic_feature_summary.csv"
    )

    significance = read_results_csv(
        "llama_linguistic_significance.csv"
    )

    controlled_path = (
        RESULTS_DIR / "llama_length_controlled_features.csv"
    )

    if not controlled_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Length-controlled features file not found."
        )

    controlled = pd.read_csv(
        controlled_path,
        header=[0, 1],
        index_col=0
    )

    controlled.columns = [
        f"{feature}_{statistic}"
        for feature, statistic in controlled.columns
    ]

    controlled.index.name = "outcome"
    controlled = controlled.reset_index()

    significant_features = significance.loc[
        significance["significant_fdr_05"]
        .astype(str)
        .str.lower() == "true",
        "feature"
    ].tolist()

    return {
        "experiment": "Linguistic Feature Analysis",
        "dataset": "Ott/Llama External",
        "analysis_scope": "AI-generated reviews",
        "length_controlled_range": {
            "minimum_words": 40,
            "maximum_words": 60
        },
        "statistical_test": {
            "name": "Mann-Whitney U Test",
            "correction": "Benjamini-Hochberg FDR",
            "alpha": 0.05,
            "features_tested": len(significance),
            "significant_features": significant_features
        },
        "feature_summary": feature_summary.to_dict(
            orient="records"
        ),
        "length_controlled_features": controlled.to_dict(
            orient="records"
        ),
        "statistical_results": significance.to_dict(
            orient="records"
        )
    }


# --------------------------------------------------
# Read combined cross-task metrics
# --------------------------------------------------

def read_cross_task_metrics():

    classical = read_results_csv(
        "cross_task_metrics.csv"
    )

    transformer = read_results_csv(
        "distilbert_ott_cross_task_metrics.csv"
    )

    return pd.concat(
        [classical, transformer],
        ignore_index=True
    )


# --------------------------------------------------
# Format cross-task metrics
# --------------------------------------------------

def format_cross_task_metrics(row):

    return {
        "model": str(row["model"]),
        "training_dataset": str(
            row["training_dataset"]
        ),
        "evaluation_dataset": str(
            row["evaluation_dataset"]
        ),
        "evaluation": str(row["evaluation"]),
        "positive_class": str(
            row["positive_class"]
        ),
        "training_samples": int(
            row["training_samples"]
        ),
        "test_samples": int(
            row["testing_samples"]
        ),
        "accuracy": float(row["accuracy"]),
        "precision": float(row["precision"]),
        "recall": float(row["recall"]),
        "f1_score": float(row["f1_score"]),
        "macro_f1": float(row["macro_f1"]),
        "confusion_matrix": [
            [
                int(row["tn"]),
                int(row["fp"])
            ],
            [
                int(row["fn"]),
                int(row["tp"])
            ]
        ]
    }


# --------------------------------------------------
# Cross-task generalization evaluation
# --------------------------------------------------

@router.get("/cross-task-generalization")
def cross_task_generalization():

    metrics = read_cross_task_metrics()

    comparisons = []

    for model_name in metrics["model"].unique():

        model_rows = metrics.loc[
            metrics["model"] == model_name
        ]

        internal = model_rows.loc[
            model_rows["evaluation"]
            == "Internal Deception"
        ]

        transfer = model_rows.loc[
            model_rows["evaluation"]
            == "Cross-Task Transfer"
        ]

        if len(internal) != 1 or len(transfer) != 1:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Invalid cross-task evaluation "
                    f"records for {model_name}."
                )
            )

        internal_metrics = format_cross_task_metrics(
            internal.iloc[0]
        )

        cross_task_metrics = format_cross_task_metrics(
            transfer.iloc[0]
        )

        comparisons.append({
            "model": model_name,

            "model_type": (
                "Transformer"
                if model_name == "DistilBERT"
                else "Classical Machine Learning"
            ),

            "internal_accuracy":
                internal_metrics["accuracy"],

            "cross_task_accuracy":
                cross_task_metrics["accuracy"],

            "accuracy_decline": (
                internal_metrics["accuracy"]
                - cross_task_metrics["accuracy"]
            ),

            "cross_task_precision":
                cross_task_metrics["precision"],

            "cross_task_recall":
                cross_task_metrics["recall"],

            "cross_task_f1":
                cross_task_metrics["f1_score"],

            "cross_task_macro_f1":
                cross_task_metrics["macro_f1"],

            "internal_metrics":
                internal_metrics,

            "cross_task_metrics":
                cross_task_metrics
        })

    best_model = max(
        comparisons,
        key=lambda model: model["cross_task_accuracy"]
    )

    return {
        "experiment": "Cross-Task Generalization",

        "training_dataset":
            "Deceptive Opinion Spam Corpus",

        "evaluation_dataset":
            "MAiDE-up English",

        "source_task":
            "Truthful vs Deceptive",

        "target_task":
            "Human-Written vs AI-Generated",

        "total_models": len(comparisons),

        "internal_test_reviews": int(
            comparisons[0]["internal_metrics"]
            ["test_samples"]
        ),

        "cross_task_test_reviews": int(
            comparisons[0]["cross_task_metrics"]
            ["test_samples"]
        ),

        "target_fine_tuning": False,

        "best_observed_transfer_model": {
            "model": best_model["model"],
            "accuracy": best_model[
                "cross_task_accuracy"
            ]
        },

        "methodology": {
            "random_state": 42,

            "classical_training_samples": 1280,

            "transformer_training_samples": 1024,

            "transformer_validation_samples": 256,

            "exact_normalized_overlap": 0,

            "label_mapping": {
                "0": {
                    "source": "Truthful",
                    "target": "Human-Written"
                },
                "1": {
                    "source": "Deceptive",
                    "target": "AI-Generated"
                }
            },

            "internal_baseline": (
                "Internal results from the same "
                "cross-task experiment."
            )
        },

        "models": comparisons,

        "limitations": [
            (
                "Traditional deception and AI authorship "
                "are distinct classification objectives."
            ),
            (
                "AI-generated reviews are not necessarily "
                "deceptive, and human-written reviews "
                "are not necessarily truthful."
            ),
            (
                "The transformer used a separate "
                "validation partition and fewer "
                "training reviews."
            ),
            (
                "Dataset differences may contribute "
                "to the observed performance declines."
            ),
            (
                "Exact text overlap checks do not "
                "exclude semantic similarities or "
                "prior language model pretraining exposure."
            ),
            (
                "Cross-task performance differences "
                "are descriptive and were not tested "
                "for statistical significance."
            )
        ]
    }
