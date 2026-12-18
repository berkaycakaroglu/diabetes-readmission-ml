import copy
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline import SEED, prepare_data
from metrics_utils import evaluate_model, plot_pr_curves

from data_pipeline import OUT_DIR, SEED, prepare_data
BATCH_SIZE = 256
MAX_EPOCHS = 40
LR = 1e-3
PATIENCE = 7


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ShallowMLP(nn.Module):
    """MLP-A: 1 hidden layer (32 neurons, ReLU), raw logit output."""

    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DeepRegularizedMLP(nn.Module):
    """MLP-B: 3 hidden layers (128-64-32, LeakyReLU, BatchNorm, Dropout 0.3)."""

    def __init__(self, in_features: int, dropout: float = 0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_one_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    pos_weight: float,
    device: torch.device,
) -> Tuple[nn.Module, Dict]:
    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters())
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    history = []

    print(f"\nTraining {name} ({param_count:,} trainable parameters) on {device}...")
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        n_train = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(yb)
            n_train += len(yb)

        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += loss.item() * len(yb)
                n_val += len(yb)

        tr_loss = train_loss_sum / n_train
        vl_loss = val_loss_sum / n_val
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 5), "val_loss": round(vl_loss, 5)})
        print(f"  Epoch {epoch:02d} | train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f}")

        if vl_loss < best_val_loss - 1e-5:
            best_val_loss = vl_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break

    model.load_state_dict(best_state)
    return model, {
        "params": int(param_count),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 5),
        "history": history,
    }


def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = prepare_data()
    X_train, y_train = bundle["X_train"], bundle["y_train"]
    X_val, y_val = bundle["X_val"], bundle["y_val"]
    in_features = X_train.shape[1]

    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    pos_weight = neg_count / pos_count
    print(f"Using BCEWithLogitsLoss pos_weight = {pos_weight:.3f} (neg={neg_count:,}, pos={pos_count:,})")

    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.float32))
    )
    # drop_last=True avoids a 1-sample batch breaking BatchNorm1d during training.
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    models = {
        "MLP-A (Shallow 32)": ShallowMLP(in_features),
        "MLP-B (Deep 128-64-32)": DeepRegularizedMLP(in_features, dropout=0.30),
    }

    results = {}
    ann_probs = {"y_val": y_val}
    for name, arch in models.items():
        set_seed(SEED)
        trained_model, train_info = train_one_model(
            name, arch, train_loader, val_loader, pos_weight, device
        )
        probs = predict_probs(trained_model, val_loader, device)
        metrics = evaluate_model(name, y_val, probs)
        results[name] = {"training": train_info, "metrics": metrics}
        ann_probs[name] = probs

        safe_tag = "mlp_a" if "MLP-A" in name else "mlp_b"
        torch.save(trained_model.state_dict(), OUT_DIR / f"{safe_tag}_best.pt")

    with open(OUT_DIR / "ann_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    np.savez(OUT_DIR / "ann_val_probs.npz", **ann_probs)

    # Plot combined PR curve if baselines were already run.
    combined = {k: ann_probs[k] for k in models.keys()}
    baseline_npz = OUT_DIR / "baseline_val_probs.npz"
    if baseline_npz.exists():
        bdata = np.load(baseline_npz)
        for key in bdata.files:
            if key != "y_val":
                combined[key] = bdata[key]
    plot_pr_curves(y_val, combined, OUT_DIR / "pr_curves_val.png")
    print(f"Saved ANN metrics to {OUT_DIR / 'ann_metrics.json'}")


if __name__ == "__main__":
    main()