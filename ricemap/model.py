"""PyTorch model architectures, spatial splitting, and training for rice season classification.

Implements:
1. TemporalRiceCNN (small 1D temporal convolutional network with 3 independent binary heads)
2. TemporalRiceTransformer (lightweight temporal transformer encoder)
3. BaselineLogisticRegression (linear classification baseline on 60 temporal features)
4. Tile-based spatial partitioning (80/10/10 or custom tile splits)
5. Numerically stable float64 normalization accumulation (Chan's parallel Welford algorithm)
"""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

SEASONS = ["Aus", "Aman", "Boro"]


def get_auto_device() -> torch.device:
    """Select best available device: CUDA -> MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TemporalRiceCNN(nn.Module):
    """Small 1D Temporal CNN with 3 independent binary heads for Aus, Aman, Boro."""

    def __init__(self, in_channels: int = 2, seq_len: int = 30, num_classes: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 30 -> 15
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # (batch, 64, 1)
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 2, 30)
        feat = self.conv(x).squeeze(-1)
        return self.fc(feat)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 60):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, : x.size(1)]


class TemporalRiceTransformer(nn.Module):
    """Lightweight temporal transformer encoder with 3 independent binary heads."""

    def __init__(
        self,
        in_channels: int = 2,
        seq_len: int = 30,
        num_classes: int = 3,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 10)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 2, 30) -> transpose to (batch, 30, 2)
        x_seq = x.transpose(1, 2)
        proj = self.input_proj(x_seq)
        encoded = self.transformer(self.pos_enc(proj))
        # Global average pool over time
        pooled = encoded.mean(dim=1)
        return self.classifier(pooled)


class BaselineLogisticRegression(nn.Module):
    """Logistic Regression baseline on 60 temporal features (30 VV + 30 VH)."""

    def __init__(self, in_features: int = 60, num_classes: int = 3):
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x can be (batch, 2, 30) or (batch, 60)
        if x.dim() == 3:
            x = x.reshape(x.size(0), -1)
        return self.linear(x)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    season_names: list[str] = SEASONS,
) -> dict[str, dict[str, float]]:
    """Compute Precision, Recall, F1, IoU (Jaccard), and MCC per season."""
    if len(y_true) == 0:
        raise ValueError("y_true must contain at least one observation")
    if y_true.ndim != 2:
        raise ValueError(f"Expected 2D arrays [pixels, seasons], got shape {y_true.shape}")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true shape {y_true.shape} does not match y_pred shape {y_pred.shape}")
    if y_true.shape[1] != len(season_names):
        raise ValueError(f"Expected {len(season_names)} season columns, got {y_true.shape[1]}")
    metrics = {}
    for i, name in enumerate(season_names):
        yt = y_true[:, i].astype(bool)
        yp = y_pred[:, i].astype(bool)
        tp = int((yt & yp).sum())
        fp = int((~yt & yp).sum())
        fn = int((yt & ~yp).sum())
        tn = int((~yt & ~yp).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        mcc_denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0.0 else 0.0
        metrics[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "iou": round(iou, 4),
            "mcc": round(mcc, 4),
            "positive_rate_labels": round(float(yt.mean()), 4),
            "positive_rate_predicted": round(float(yp.mean()), 4),
        }
    return metrics


def spatial_tile_split(
    tile_ids: list[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Partition unique tiles into train, validation, and test sets by tile (never by pixel)."""
    if (
        not all(math.isfinite(r) for r in (train_ratio, val_ratio, test_ratio))
        or min(train_ratio, val_ratio, test_ratio) < 0
        or abs((train_ratio + val_ratio + test_ratio) - 1.0) >= 1e-5
    ):
        raise ValueError("train_ratio, val_ratio, and test_ratio must be finite, non-negative, and sum to 1.0")
    if len(tile_ids) != len(set(tile_ids)):
        raise ValueError("tile_ids must not contain duplicates (duplicate tiles leak across splits)")
    rng = random.Random(seed)
    shuffled = sorted(tile_ids)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = round(train_ratio * n_total)
    n_val = round(val_ratio * n_total)

    train_tiles = shuffled[:n_train]
    val_tiles = shuffled[n_train : n_train + n_val]
    test_tiles = shuffled[n_train + n_val :]

    # Handle boundary case with 2 tiles when a test split was requested
    if n_total == 2 and test_ratio > 0 and len(test_tiles) == 0:
        return {"train": [shuffled[0]], "val": [], "test": [shuffled[1]]}

    return {
        "train": train_tiles,
        "val": val_tiles,
        "test": test_tiles,
    }


def compute_normalization_stats(
    train_arrays: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate channel mean and population std across train tiles in float64.

    Uses Chan's parallel Welford algorithm so variance accumulation remains numerically
    stable (zero catastrophic cancellation) over >100M values and large constant offsets.
    """
    total_elements = 0
    mean_f64 = np.zeros((1, 1, 2), dtype=np.float64)
    m2_f64 = np.zeros((1, 1, 2), dtype=np.float64)

    for arr in train_arrays:
        if arr.ndim != 3 or arr.shape[2] != 2:
            raise ValueError(f"Expected array shape [pixels, time, 2], got {arr.shape}")
        n_batch = int(arr.shape[0] * arr.shape[1])
        if n_batch == 0:
            continue
        arr_f64 = arr.astype(np.float64)
        if not np.isfinite(arr_f64).all():
            raise ValueError("train_arrays contains non-finite values")

        batch_mean = arr_f64.mean(axis=(0, 1), keepdims=True)
        batch_m2 = ((arr_f64 - batch_mean) ** 2).sum(axis=(0, 1), keepdims=True)

        if total_elements == 0:
            mean_f64 = batch_mean
            m2_f64 = batch_m2
            total_elements = n_batch
        else:
            delta = batch_mean - mean_f64
            new_total = total_elements + n_batch
            mean_f64 = mean_f64 + delta * (n_batch / new_total)
            m2_f64 = m2_f64 + batch_m2 + (delta**2) * (total_elements * n_batch / new_total)
            total_elements = new_total

    if total_elements == 0:
        raise ValueError("train_arrays must contain at least one observation")

    var_f64 = m2_f64 / total_elements
    std_f64 = np.sqrt(np.maximum(var_f64, 1e-12)) + 1e-6

    return mean_f64.astype(np.float32), std_f64.astype(np.float32)


def train_model(
    model: nn.Module,
    train_data: np.ndarray,
    train_labels: np.ndarray,
    val_data: np.ndarray | None = None,
    val_labels: np.ndarray | None = None,
    epochs: int = 5,
    batch_size: int = 16384,
    lr: float = 0.005,
    samples_per_epoch: int | None = 200000,
    device: torch.device | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Train a multi-season binary classification model."""
    if len(train_data) == 0:
        raise ValueError("train_data must be non-empty")
    if train_data.ndim != 3:
        raise ValueError(f"train_data must be 3D [pixels, time, channels], got shape {train_data.shape}")
    if train_labels.ndim != 2:
        raise ValueError(f"train_labels must be 2D [pixels, seasons], got shape {train_labels.shape}")
    if len(train_data) != len(train_labels):
        raise ValueError(f"train_data ({len(train_data)}) and train_labels ({len(train_labels)}) length mismatch")
    if isinstance(epochs, bool) or epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}")
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"lr must be finite and positive, got {lr!r}")
    if samples_per_epoch is not None and (isinstance(samples_per_epoch, bool) or samples_per_epoch < 1):
        raise ValueError(f"samples_per_epoch must be None or >= 1, got {samples_per_epoch!r}")
    if (val_data is None) != (val_labels is None):
        raise ValueError("val_data and val_labels must both be provided or both be None")
    if val_data is not None and val_labels is not None:
        if val_data.ndim != 3 or val_data.shape[1:] != train_data.shape[1:]:
            raise ValueError(
                f"val_data shape {val_data.shape} must match train_data time/channel dims {train_data.shape[1:]}"
            )
        if val_labels.ndim != 2 or val_labels.shape[1] != train_labels.shape[1]:
            raise ValueError(
                f"val_labels shape {val_labels.shape} must be 2D with {train_labels.shape[1]} season columns"
            )
        if len(val_data) != len(val_labels):
            raise ValueError(f"val_data ({len(val_data)}) and val_labels ({len(val_labels)}) length mismatch")

    train_f32 = train_data.astype(np.float32, copy=False)
    if not np.isfinite(train_f32).all():
        raise ValueError("train_data contains non-finite values")
    train_lbl_f32 = train_labels.astype(np.float32, copy=False)
    if not np.isfinite(train_lbl_f32).all() or (train_lbl_f32 < 0.0).any() or (train_lbl_f32 > 1.0).any():
        raise ValueError("train_labels must be finite and in [0, 1]")
    if val_data is not None and len(val_data) > 0:
        val_f32_check = val_data.astype(np.float32, copy=False)
        if not np.isfinite(val_f32_check).all():
            raise ValueError("val_data contains non-finite values")
        val_lbl_check = val_labels.astype(np.float32, copy=False)
        if not np.isfinite(val_lbl_check).all() or (val_lbl_check < 0.0).any() or (val_lbl_check > 1.0).any():
            raise ValueError("val_labels must be finite and in [0, 1]")

    has_batchnorm = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    n_train = train_data.shape[0]
    effective_n = min(n_train, samples_per_epoch) if samples_per_epoch else n_train
    if has_batchnorm and (effective_n < 2 or batch_size < 2):
        raise ValueError("BatchNorm models require at least 2 training samples and batch_size >= 2")

    if device is None:
        device = get_auto_device()
    print(f"Training on device: {device}")

    generator = None
    if seed is not None:
        torch.manual_seed(seed)
        generator = torch.Generator()
        generator.manual_seed(seed)

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Pre-transpose train data to (batch, 2, 30) in float32 for CPU/MPS/CUDA safety
    X_train_t = torch.from_numpy(np.ascontiguousarray(np.transpose(train_f32, (0, 2, 1))))
    y_train_t = torch.from_numpy(np.ascontiguousarray(train_lbl_f32))

    history: list[dict[str, float]] = []

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        epoch_loss = 0.0
        seen_samples = 0

        if samples_per_epoch and samples_per_epoch < n_train:
            perm = torch.randperm(n_train, generator=generator)[:samples_per_epoch]
            n_sub = samples_per_epoch
        else:
            perm = torch.randperm(n_train, generator=generator)
            n_sub = n_train

        for i in range(0, n_sub, batch_size):
            idx = perm[i : i + batch_size]
            # BatchNorm1d raises ValueError on a trailing 1-sample mini-batch during training
            if has_batchnorm and len(idx) == 1:
                continue
            bx = X_train_t[idx].to(device)
            by = y_train_t[idx].to(device)

            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(bx)
            seen_samples += len(bx)

        mean_loss = epoch_loss / seen_samples
        print(f"  Epoch {ep+1}/{epochs} - Train Loss: {mean_loss:.4f}")
        history.append({"epoch": ep + 1, "loss": mean_loss})

    train_time = time.time() - t0

    # Evaluate on validation data if provided and non-empty
    val_metrics = None
    if val_data is not None and val_labels is not None and len(val_data) > 0:
        model.eval()
        n_val = val_data.shape[0]
        val_f32 = val_data.astype(np.float32, copy=False)
        X_val_t = torch.from_numpy(np.ascontiguousarray(np.transpose(val_f32, (0, 2, 1))))
        val_preds = []

        with torch.no_grad():
            for i in range(0, n_val, batch_size):
                bx = X_val_t[i : i + batch_size].to(device)
                logits = model(bx)
                probs = torch.sigmoid(logits)
                val_preds.append((probs >= 0.5).cpu().numpy().astype(np.uint8))

        y_pred = np.vstack(val_preds)
        val_metrics = compute_metrics(val_labels.astype(np.uint8), y_pred)

    return {
        "train_time_seconds": round(train_time, 2),
        "history": history,
        "val_metrics": val_metrics,
    }


VALID_MODEL_TYPES = ("cnn", "transformer", "logistic_regression", "baseline")


def save_checkpoint(
    model: nn.Module,
    ch_means: np.ndarray,
    ch_stds: np.ndarray,
    model_type: str,
    out_path: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(f"Unknown model type: {model_type!r}; expected one of {VALID_MODEL_TYPES}")
    if not (np.isfinite(ch_means).all() and np.isfinite(ch_stds).all() and (ch_stds > 0).all()):
        raise ValueError("ch_means must be finite and ch_stds must be finite and strictly positive")
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "model_type": model_type,
        "ch_means": ch_means,
        "ch_stds": ch_stds,
        "extra_meta": extra_meta or {},
    }
    tmp_p = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
    try:
        torch.save(payload, tmp_p)
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink()
    print(f"Saved model checkpoint to {out_p}")
    return out_p


def load_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | None = None,
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict[str, Any]]:
    if device is None:
        device = get_auto_device()
    # weights_only=False retained for numpy normalization arrays stored in published v0.1.0 checkpoints
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_type = payload.get("model_type", "cnn")
    if model_type == "cnn":
        model: nn.Module = TemporalRiceCNN()
    elif model_type == "transformer":
        model = TemporalRiceTransformer()
    elif model_type in ("logistic_regression", "baseline"):
        model = BaselineLogisticRegression()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    ch_means = payload["ch_means"]
    ch_stds = payload["ch_stds"]
    if not (np.isfinite(ch_means).all() and np.isfinite(ch_stds).all() and (ch_stds > 0).all()):
        raise ValueError("Checkpoint normalization stats must have finite ch_means and strictly positive ch_stds")

    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, ch_means, ch_stds, payload.get("extra_meta", {})
