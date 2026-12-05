"""
CPU-Only PyTorch Multi-Layer Perceptron & Early Stopping Trainer (Task 04).

Architecture:
  Input (TF-IDF dim)
  -> Linear(input_dim, 128) -> BatchNorm1d(128) -> ReLU -> Dropout(0.30)
  -> Linear(128, 64)        -> BatchNorm1d(64)  -> ReLU -> Dropout(0.20)
  -> Linear(64, num_classes=3)
"""

import copy
import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_cpu_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for reproducible CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FeedbackSentimentMLP(nn.Module):
    """Multi-layer neural text classifier with 128 & 64 hidden units, ReLU, BatchNorm, and Dropout."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        hidden_dims: Tuple[int, int] = (128, 64),
        dropout_rates: Tuple[float, float] = (0.30, 0.20),
    ):
        super().__init__()
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        d1, d2 = float(dropout_rates[0]), float(dropout_rates[1])

        self.network = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(p=d1),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(p=d2),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[FeedbackSentimentMLP, Dict[str, Any]]:
    """
    Train FeedbackSentimentMLP on CPU using Adam + CrossEntropyLoss with
    validation-loss early stopping and automatic best-weights restoration.
    """
    seed = int(config["project"].get("random_seed", 42))
    set_cpu_seed(seed)

    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    hidden_dims = tuple(model_cfg.get("hidden_dims", [128, 64]))
    dropout_rates = tuple(model_cfg.get("dropout_rates", [0.30, 0.20]))
    num_classes = int(model_cfg.get("num_classes", 3))

    batch_size = int(train_cfg.get("batch_size", 64))
    max_epochs = min(int(train_cfg.get("max_epochs", 30)), 30)
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    patience = int(train_cfg.get("early_stopping_patience", 5))
    min_delta = float(train_cfg.get("early_stopping_min_delta", 1e-4))

    device = torch.device("cpu")

    model = FeedbackSentimentMLP(
        input_dim=int(X_train.shape[1]),
        num_classes=num_classes,
        hidden_dims=(int(hidden_dims[0]), int(hidden_dims[1])),
        dropout_rates=(float(dropout_rates[0]), float(dropout_rates[1])),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)

    best_val_loss = float("inf")
    best_epoch = 1
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    stopped_early = False

    history: List[Dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            if xb.size(0) < 2:
                # BatchNorm1d requires batch size >= 2 in training mode
                continue
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_n = yb.size(0)
            running_loss += float(loss.item()) * batch_n
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == yb).sum().item())
            total += batch_n

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_preds = torch.argmax(val_logits, dim=1)
            val_acc = float((val_preds == y_val_t).float().mean().item())

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "train_accuracy": round(train_acc, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                stopped_early = True
                break

    # Restore best validation weights unconditionally
    model.load_state_dict(best_state_dict)
    model.eval()

    training_info = {
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 5),
        "epochs_executed": int(len(history)),
        "max_epochs": int(max_epochs),
        "early_stopped": bool(stopped_early),
        "patience": int(patience),
        "history": history,
    }
    return model, training_info


def predict_proba_cpu(model: FeedbackSentimentMLP, X_arr: np.ndarray) -> np.ndarray:
    """Run CPU inference returning class probability array of shape (N, num_classes)."""
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X_arr, dtype=torch.float32)
        logits = model(x_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs
