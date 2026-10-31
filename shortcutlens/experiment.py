"""Run matched shortcut-learning and counterfactual experiments."""

from __future__ import annotations

import numpy as np
import torch

from shortcutlens.data import CLASS_NAMES, make_counterfactual_pairs, make_environment
from shortcutlens.model import ShapeClassifier, predict_probabilities, train_model


ENVIRONMENTS = {
    "Familiar correlation": 0.95,
    "Independent background": 1.0 / 3.0,
    "Reversed correlation": 0.05,
}


def _metrics(
    probabilities: np.ndarray,
    labels: torch.Tensor,
) -> dict[str, object]:
    truth = labels.cpu().numpy()
    predicted = probabilities.argmax(axis=1)
    per_class = {}
    for class_id, name in enumerate(CLASS_NAMES):
        mask = truth == class_id
        per_class[name] = float((predicted[mask] == truth[mask]).mean()) if mask.any() else 0.0
    return {
        "accuracy": float((predicted == truth).mean()),
        "per_class": per_class,
        "predictions": predicted,
        "probabilities": probabilities,
    }


def _evaluate_counterfactuals(
    model: ShapeClassifier,
    original: torch.Tensor,
    counterfactual: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, object]:
    original_probabilities = predict_probabilities(model, original)
    changed_probabilities = predict_probabilities(model, counterfactual)
    original_predictions = original_probabilities.argmax(axis=1)
    changed_predictions = changed_probabilities.argmax(axis=1)
    indices = np.arange(len(labels))
    truth = labels.cpu().numpy()
    confidence_drop = (
        original_probabilities[indices, truth] - changed_probabilities[indices, truth]
    )
    return {
        "flip_rate": float((original_predictions != changed_predictions).mean()),
        "mean_true_class_confidence_drop": float(confidence_drop.mean()),
        "original_predictions": original_predictions,
        "changed_predictions": changed_predictions,
        "original_probabilities": original_probabilities,
        "changed_probabilities": changed_probabilities,
    }


def run_experiment(
    sample_count: int = 1200,
    epochs: int = 6,
    seed: int = 42,
) -> dict[str, object]:
    """Train two models and compare them across controlled test environments."""
    erm_images, erm_labels = make_environment(
        count=sample_count,
        correlation=0.95,
        seed=seed,
    )
    randomized_images, randomized_labels = make_environment(
        count=sample_count,
        correlation=1.0 / 3.0,
        seed=seed,
    )

    erm_model, erm_history = train_model(
        erm_images, erm_labels, epochs=epochs, seed=seed
    )
    randomized_model, randomized_history = train_model(
        randomized_images, randomized_labels, epochs=epochs, seed=seed + 1
    )
    models = {
        "ERM": erm_model,
        "Context-randomized": randomized_model,
    }

    evaluations: dict[str, dict[str, dict[str, object]]] = {
        model_name: {} for model_name in models
    }
    for environment_index, (environment_name, correlation) in enumerate(ENVIRONMENTS.items()):
        images, labels = make_environment(
            count=max(300, sample_count // 3),
            correlation=correlation,
            seed=seed + 100 + environment_index,
        )
        for model_name, model in models.items():
            probabilities = predict_probabilities(model, images)
            evaluations[model_name][environment_name] = _metrics(probabilities, labels)

    original, counterfactual, cf_labels = make_counterfactual_pairs(
        count=240,
        seed=seed + 500,
    )
    counterfactual_results = {
        model_name: _evaluate_counterfactuals(model, original, counterfactual, cf_labels)
        for model_name, model in models.items()
    }

    return {
        "models": models,
        "histories": {
            "ERM": erm_history,
            "Context-randomized": randomized_history,
        },
        "evaluations": evaluations,
        "counterfactual": counterfactual_results,
        "examples": {
            "original": original,
            "counterfactual": counterfactual,
            "labels": cf_labels,
        },
        "settings": {
            "sample_count": sample_count,
            "epochs": epochs,
            "seed": seed,
        },
    }
