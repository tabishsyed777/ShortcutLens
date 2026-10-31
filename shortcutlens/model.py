"""Compact CNN and training helpers for the synthetic shape task."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class ShapeClassifier(nn.Module):
    def __init__(self, class_count: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 4 * 4, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(96, class_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    images: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    seed: int,
    batch_size: int = 128,
    learning_rate: float = 0.001,
) -> tuple[ShapeClassifier, list[float]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ShapeClassifier().to(device)
    dataset = TensorDataset(images, labels)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    history: list[float] = []

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_images)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(batch_labels)
            total_items += len(batch_labels)
        history.append(total_loss / max(1, total_items))

    model = model.to("cpu").eval()
    return model, history


def predict_probabilities(
    model: ShapeClassifier,
    images: torch.Tensor,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            logits = model(images[start : start + batch_size])
            batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not batches:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(batches, axis=0)
