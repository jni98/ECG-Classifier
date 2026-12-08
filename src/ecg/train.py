import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, loss_fn, optimizer) -> float:
    """Train the model for one epoch."""
    model.train()
    total_loss = 0.0
    for signals, labels in loader:
        optimizer.zero_grad()
        outputs = model(signals)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * signals.size(0)
    return total_loss / len(loader.dataset)


def predict(model, loader) -> tuple[np.ndarray, np.ndarray]:
    """Make predictions using the model."""
    model.eval()
    all_outputs = []
    all_labels = []
    with torch.no_grad():
        for signals, labels in loader:
            output_probs = torch.sigmoid(model(signals))
            all_outputs.append(output_probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    return np.concatenate(all_labels), np.concatenate(all_outputs)
