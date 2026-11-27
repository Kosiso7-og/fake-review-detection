
from pathlib import Path
from typing import Literal
from threading import Lock
from time import perf_counter

import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

RANDOM_STATE = 42

router = APIRouter(
    prefix="/lab",
    tags=["Experiment Lab"]
)

experiment_lock = Lock()


# --------------------------------------------------
# Supported datasets
# --------------------------------------------------

DATASETS = {
    "ott": {
        "name": "Deceptive Opinion Spam Corpus",
        "path": DATA_DIR / "raw/deceptive-reviews.csv",
        "text_column": "text",
        "label_column": "deceptive",
        "classes": ["Truthful", "Deceptive"],
        "task": "Traditional Deception Detection",
        "training_supported": True,
        "supported_splits": ["random"]
    },
    "maide": {
        "name": "MAiDE-up English",
        "path": DATA_DIR / "processed/maide_english.csv",
        "text_column": "review_text",
        "label_column": "label",
        "classes": ["Human-Written", "AI-Generated"],
        "task": "AI-Generated Review Detection",
        "training_supported": True,
        "supported_splits": ["random", "hotel"]
    },
    "external": {
        "name": "Ott/Llama External",
        "path": DATA_DIR / "processed/llama_external_test.csv",
        "text_column": "review_text",
        "label_column": "label",
        "classes": ["Human-Written", "AI-Generated"],
        "task": "External Generalization",
        "training_supported": False,
        "supported_splits": []
    }
}


# --------------------------------------------------
# Supported models
# --------------------------------------------------

MODEL_NAMES = {
    "svm": "Linear SVM",
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "random_forest": "Random Forest"
}


def create_model(model_id):

    if model_id == "svm":
        return LinearSVC(
            random_state=RANDOM_STATE
        )

    if model_id == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )

    if model_id == "naive_bayes":
        return MultinomialNB()

    if model_id == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1
        )

    raise HTTPException(
        status_code=400,
        detail="Unsupported model."
    )


# --------------------------------------------------
# Dataset loading helper
# --------------------------------------------------

def load_dataset_file(path):

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file not found: {path.name}"
        )

    return pd.read_csv(path)


# --------------------------------------------------
# Dataset management endpoint
# --------------------------------------------------

@router.get("/datasets")
def list_datasets():

    datasets = []

    for dataset_id, config in DATASETS.items():

        available = config["path"].is_file()

        information = {
            "id": dataset_id,
            "name": config["name"],
            "task": config["task"],
            "available": available,
            "classes": config["classes"],
            "training_supported": config["training_supported"],
            "supported_splits": config["supported_splits"]
        }

        if available:

            df = load_dataset_file(config["path"])

            labels = df[config["label_column"]]

            if dataset_id == "ott":
                labels = labels.map({
                    "truthful": 0,
                    "deceptive": 1
                })

            information["total_reviews"] = len(df)

            information["class_distribution"] = {
                config["classes"][0]: int(
                    (labels == 0).sum()
                ),
                config["classes"][1]: int(
                    (labels == 1).sum()
                )
            }

        datasets.append(information)

    return {
        "total_datasets": len(datasets),
        "datasets": datasets
    }


# --------------------------------------------------
# Available experiment configurations
# --------------------------------------------------

@router.get("/models")
def list_models():

    return {
        "models": [
            {
                "id": model_id,
                "name": model_name,
                "type": "Classical Machine Learning",
                "training_supported": True
            }
            for model_id, model_name in MODEL_NAMES.items()
        ]
    }


# --------------------------------------------------
# Experiment request validation
# --------------------------------------------------

class ExperimentRequest(BaseModel):

    dataset: Literal["ott", "maide"]

    model: Literal[
        "svm",
        "logistic_regression",
        "naive_bayes",
        "random_forest"
    ]

    split: Literal["random", "hotel"] = "random"


# --------------------------------------------------
# Prepare training and testing datasets
# --------------------------------------------------

def prepare_experiment_data(dataset_id, split):

    if dataset_id == "ott":

        if split != "random":
            raise HTTPException(
                status_code=400,
                detail="OTT supports only random splitting."
            )

        df = load_dataset_file(
            DATASETS["ott"]["path"]
        )

        df = df[["text", "deceptive"]].dropna()

        X = df["text"]

        y = df["deceptive"].map({
            "truthful": 0,
            "deceptive": 1
        })

        return train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y
        )

    if split == "hotel":

        train_path = (
            DATA_DIR /
            "processed/maide_english_hotel_train.csv"
        )

        test_path = (
            DATA_DIR /
            "processed/maide_english_hotel_test.csv"
        )

    else:

        train_path = (
            DATA_DIR /
            "processed/maide_english_train.csv"
        )

        test_path = (
            DATA_DIR /
            "processed/maide_english_test.csv"
        )

    train_df = load_dataset_file(train_path)
    test_df = load_dataset_file(test_path)

    if split == "hotel":

        train_hotels = set(train_df["Hotel Name"])
        test_hotels = set(test_df["Hotel Name"])

        if train_hotels & test_hotels:
            raise HTTPException(
                status_code=500,
                detail="Hotel overlap detected."
            )

    return (
        train_df["review_text"],
        test_df["review_text"],
        train_df["label"],
        test_df["label"]
    )


# --------------------------------------------------
# Live training and evaluation endpoint
# --------------------------------------------------

@router.post("/run")
def run_experiment(request: ExperimentRequest):

    if not experiment_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Another experiment is currently running."
        )

    try:

        start_time = perf_counter()

        X_train, X_test, y_train, y_test = (
            prepare_experiment_data(
                request.dataset,
                request.split
            )
        )

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000
        )

        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        model = create_model(request.model)

        model.fit(X_train_tfidf, y_train)

        predictions = model.predict(X_test_tfidf)

        class_names = DATASETS[
            request.dataset
        ]["classes"]

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        elapsed_time = perf_counter() - start_time

        return {
            "status": "completed",
            "result_type": "live_experiment",
            "dataset": DATASETS[request.dataset]["name"],
            "model": MODEL_NAMES[request.model],
            "split": request.split,
            "random_state": RANDOM_STATE,
            "training_samples": len(X_train),
            "testing_samples": len(X_test),
            "tfidf_features": X_train_tfidf.shape[1],
            "execution_time_seconds": round(
                elapsed_time, 3
            ),
            "metrics": {
                "accuracy": float(
                    accuracy_score(y_test, predictions)
                ),
                "precision": float(
                    precision_score(
                        y_test, predictions,
                        zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(
                        y_test, predictions,
                        zero_division=0
                    )
                ),
                "f1_score": float(
                    f1_score(
                        y_test, predictions,
                        zero_division=0
                    )
                ),
                "macro_f1": float(
                    f1_score(
                        y_test, predictions,
                        average="macro",
                        zero_division=0
                    )
                )
            },
            "positive_class": class_names[1],
            "class_labels": class_names,
            "confusion_matrix": matrix.tolist(),
            "classification_report": report
        }

    finally:
        experiment_lock.release()
