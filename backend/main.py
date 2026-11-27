from typing import Literal, Annotated
from time import perf_counter

import pandas as pd

from fastapi import HTTPException

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from backend.experiment_lab import experiment_lock
from pathlib import Path

import joblib
import torch

from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints
from backend.experiments import router as experiments_router
from backend.experiment_lab import router as lab_router
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

SVM_MODEL_PATH = (
    BASE_DIR / "models" / "maide_hotel_svm.joblib"
)

VECTORIZER_PATH = (
    BASE_DIR / "models" / "maide_hotel_tfidf.joblib"
)

DISTILBERT_MODEL_PATH = (
    BASE_DIR / "models" / "distilbert-maide-hotel"
)

# --------------------------------------------------
# Load SVM model and TF-IDF vectorizer
# --------------------------------------------------

print("Loading Linear SVM model...")

svm_model = joblib.load(SVM_MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print("Linear SVM loaded successfully.")

# --------------------------------------------------
# Load DistilBERT model and tokenizer
# --------------------------------------------------

print("Loading DistilBERT model...")

device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained(
    DISTILBERT_MODEL_PATH,
    local_files_only=True
)

distilbert_model = (
    AutoModelForSequenceClassification.from_pretrained(
        DISTILBERT_MODEL_PATH,
        local_files_only=True
    )
)

distilbert_model.to(device)
distilbert_model.eval()

print("DistilBERT loaded successfully.")

# --------------------------------------------------
# Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Fake Review Detection API",
    description=(
        "API for detecting AI-generated reviews "
        "and comparing machine learning and "
        "transformer-based models."
    ),
    version="1.0.0"
)
app.include_router(experiments_router)
app.include_router(lab_router)

# --------------------------------------------------
# Input validation
# --------------------------------------------------

class ReviewInput(BaseModel):
    review_text: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=10000
        )
    ]

# --------------------------------------------------
# Home endpoint
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to the Fake Review Detection API",
        "status": "running"
    }

# --------------------------------------------------
# Health check endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Fake Review Detection Backend",
        "models": {
            "svm": "loaded",
            "distilbert": "loaded"
        }
    }

# --------------------------------------------------
# SVM prediction endpoint
# --------------------------------------------------

@app.post("/predict/svm")
def predict_svm(review: ReviewInput):

    features = vectorizer.transform(
        [review.review_text]
    )

    prediction = int(
        svm_model.predict(features)[0]
    )

    label = (
        "AI-Generated"
        if prediction == 1
        else "Human-Written"
    )

    return {
        "model": "Linear SVM",
        "review_text": review.review_text,
        "prediction": prediction,
        "label": label
    }

# --------------------------------------------------
# DistilBERT prediction endpoint
# --------------------------------------------------

@app.post("/predict/distilbert")
def predict_distilbert(review: ReviewInput):

    inputs = tokenizer(
        review.review_text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = distilbert_model(**inputs)

        logits = outputs.logits

        probabilities = torch.softmax(
            logits,
            dim=-1
        )

        prediction = int(
            torch.argmax(
                logits,
                dim=-1
            ).item()
        )

    label = (
        "AI-Generated"
        if prediction == 1
        else "Human-Written"
    )

    return {
        "model": "DistilBERT",
        "review_text": review.review_text,
        "prediction": prediction,
        "label": label,
        "probabilities": {
            "human_written": round(
                probabilities[0][0].item(), 4
            ),
            "ai_generated": round(
                probabilities[0][1].item(), 4
            )
        }
    }

# --------------------------------------------------
# Combined model comparison endpoint
# --------------------------------------------------

@app.post("/predict/compare")
def compare_models(review: ReviewInput):

    # Generate predictions from both models
    svm_result = predict_svm(review)
    distilbert_result = predict_distilbert(review)

    # Check whether both models agree
    agreement = (
        svm_result["prediction"]
        == distilbert_result["prediction"]
    )

    return {
        "review_text": review.review_text,
        "models": {
            "svm": svm_result,
            "distilbert": distilbert_result
        },
        "agreement": agreement,
        "summary": (
            "Both models agree on the classification."
            if agreement
            else "The models disagree on the classification."
        )
    }

# --------------------------------------------------
# Live DistilBERT evaluation
# --------------------------------------------------

class TransformerEvaluationRequest(BaseModel):

    dataset: Literal["maide_hotel", "external"]


@app.post(
    "/lab/evaluate-distilbert",
    tags=["Experiment Lab"]
)
def evaluate_distilbert(
    request: TransformerEvaluationRequest
):

    if not experiment_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Another experiment is currently running."
        )

    try:

        start_time = perf_counter()

        datasets = {
            "maide_hotel": {
                "name": "MAiDE-up English",
                "path": (
                    BASE_DIR /
                    "data/processed/maide_english_hotel_test.csv"
                ),
                "evaluation": "Hotel-disjoint evaluation"
            },
            "external": {
                "name": "Ott/Llama External",
                "path": (
                    BASE_DIR /
                    "data/processed/llama_external_test.csv"
                ),
                "evaluation": "External generalization"
            }
        }

        config = datasets[request.dataset]

        if not config["path"].is_file():
            raise HTTPException(
                status_code=404,
                detail="Evaluation dataset not found."
            )

        df = pd.read_csv(config["path"])

        texts = df["review_text"].tolist()
        labels = df["label"].astype(int).tolist()

        predictions = []

        batch_size = 16

        # Evaluate reviews in batches
        for start in range(0, len(texts), batch_size):

            batch = texts[start:start + batch_size]

            inputs = tokenizer(
                batch,
                truncation=True,
                padding="max_length",
                max_length=256,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                outputs = distilbert_model(**inputs)

                batch_predictions = torch.argmax(
                    outputs.logits,
                    dim=-1
                )

            predictions.extend(
                batch_predictions.cpu().tolist()
            )

        class_names = [
            "Human-Written",
            "AI-Generated"
        ]

        report = classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        matrix = confusion_matrix(
            labels,
            predictions,
            labels=[0, 1]
        )

        elapsed_time = perf_counter() - start_time

        return {
            "status": "completed",
            "result_type": "pretrained_model_evaluation",
            "model": "DistilBERT",
            "dataset": config["name"],
            "evaluation": config["evaluation"],
            "training_performed": False,
            "testing_samples": len(texts),
            "execution_time_seconds": round(
                elapsed_time, 3
            ),
            "metrics": {
                "accuracy": float(
                    accuracy_score(labels, predictions)
                ),
                "precision": float(
                    precision_score(
                        labels,
                        predictions,
                        zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(
                        labels,
                        predictions,
                        zero_division=0
                    )
                ),
                "f1_score": float(
                    f1_score(
                        labels,
                        predictions,
                        zero_division=0
                    )
                ),
                "macro_f1": float(
                    f1_score(
                        labels,
                        predictions,
                        average="macro",
                        zero_division=0
                    )
                )
            },
            "positive_class": "AI-Generated",
            "class_labels": class_names,
            "confusion_matrix": matrix.tolist(),
            "classification_report": report
        }

    finally:
        experiment_lock.release()
