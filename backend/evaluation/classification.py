import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(
    y_true,
    y_pred,
    y_score=None,
    labels=None
):
    """
    Evaluate a binary classification model.

    y_true: actual labels
    y_pred: predicted class labels
    y_score: probability or continuous score for positive class
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0:
        raise ValueError("Evaluation dataset cannot be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted lengths do not match.")

    if labels is None:
        labels = [0, 1]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    if len(labels) != 2:
        raise ValueError("This evaluator currently supports binary classification.")

    tn, fp, _fn, _tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else None
    )

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall_sensitivity": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity": (
            float(specificity)
            if specificity is not None else None
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            zero_division=0,
            output_dict=True
        )
    }

    if y_score is not None:
        y_score = np.asarray(y_score)

        if len(y_score) != len(y_true):
            raise ValueError("Score and actual-label lengths do not match.")

        if len(np.unique(y_true)) == 2:
            result["roc_auc"] = float(
                roc_auc_score(y_true, y_score)
            )
        else:
            result["roc_auc"] = None
    else:
        result["roc_auc"] = None

    return result