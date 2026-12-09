"""Training loops (baselines + deep models), early stopping, LR scheduling, checkpointing,
training curves and ONNX/TorchScript export."""
from __future__ import annotations

import copy
import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from src import config as C  # noqa: E402
from src.features import channel_stats  # noqa: E402
from src.models import MODEL_REGISTRY, build_baselines, build_model, count_parameters  # noqa: E402

log = logging.getLogger(__name__)


# ======================================================================================
# Data helpers
# ======================================================================================
def split_arrays(feats: dict, meta: pd.DataFrame) -> dict:
    """{split: {"logmel", "mfcc", "mfcc_stats", "y", "meta"}} using the cached split column."""
    out = {}
    for split in C.SPLIT_RATIOS:
        m = meta[meta["split"] == split].reset_index(drop=True)
        idx = m["sample_idx"].to_numpy()
        out[split] = {k: np.asarray(feats[k][idx]) for k in ("logmel", "mfcc", "mfcc_stats")}
        out[split]["y"] = m["label"].to_numpy().astype(np.int64)
        out[split]["meta"] = m
    return out


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    g = torch.Generator().manual_seed(C.SEED)
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x)).float(), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=C.NUM_WORKERS, pin_memory=torch.cuda.is_available())


def label_mapping() -> dict:
    return {"id2label": dict(C.ID2LABEL), "label2id": dict(C.LABEL2ID),
            "languages": dict(C.LANGUAGES)}


# ======================================================================================
# Traditional ML baselines
# ======================================================================================
def train_baselines(data: dict, save: bool = True, models_dir: Path = C.MODELS_DIR) -> dict:
    scaler, models = build_baselines()
    Xtr = scaler.fit_transform(data["train"]["mfcc_stats"])
    Xva = scaler.transform(data["val"]["mfcc_stats"])
    ytr, yva = data["train"]["y"], data["val"]["y"]
    info = {"feature": "MFCC(+delta,+delta2) summary stats (mean/std/min/max) - 480 dims",
            "models": {}}
    for name, model in models.items():
        t0 = time.time()
        model.fit(Xtr, ytr)
        acc = accuracy_score(yva, model.predict(Xva))
        info["models"][name] = {"val_accuracy": float(acc), "fit_seconds": time.time() - t0,
                                "params": model.get_params()}
        log.info("Baseline %-3s | val acc = %.4f | fit %.1fs", name.upper(), acc, time.time() - t0)
    info["best_baseline"] = max(info["models"], key=lambda k: info["models"][k]["val_accuracy"])
    info["label_mapping"] = label_mapping()
    if save:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, models_dir / C.BASELINE_SCALER_PATH.name, compress=3)
        joblib.dump(models["rf"], models_dir / C.BASELINE_RF_PATH.name, compress=3)
        joblib.dump(models["svm"], models_dir / C.BASELINE_SVM_PATH.name, compress=3)
        with open(models_dir / C.BASELINE_INFO_PATH.name, "w") as f:
            json.dump(info, f, indent=2, default=str)
        log.info("Saved baseline scaler/RF/SVM to %s (best on val: %s)", models_dir,
                 info["best_baseline"].upper())
    return info


# ======================================================================================
# Deep learning
# ======================================================================================
def run_epoch(model: nn.Module, loader: DataLoader, criterion, device, optimizer=None) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP_NORM)
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n


def train_deep_model(name: str, data: dict, epochs: int = C.EPOCHS, ckpt_path: Path | None = None,
                     device=None, patience: int = C.EARLY_STOPPING_PATIENCE,
                     batch_size: int = C.BATCH_SIZE) -> tuple[nn.Module, pd.DataFrame, dict]:
    """Train ``cnn`` or ``bigru`` with AdamW, ReduceLROnPlateau and early stopping on val acc.

    The best-validation-accuracy checkpoint is written to ``ckpt_path`` as soon as it
    improves, so an interrupted run still leaves a usable model on disk.
    """
    C.set_seed(C.SEED)
    device = device or C.get_device()
    feat_key = MODEL_REGISTRY[name][1]
    Xtr, ytr = data["train"][feat_key], data["train"]["y"]
    Xva, yva = data["val"][feat_key], data["val"]["y"]

    model = build_model(name)
    mean, std = channel_stats(Xtr)
    model.normalizer.set_stats(mean, std)
    model.to(device)
    model_cfg = dict(C.CNN_CONFIG if name == "cnn" else C.BIGRU_CONFIG)
    log.info("%s: %s parameters | input %s | device %s", name.upper(),
             f"{count_parameters(model):,}", tuple(Xtr.shape[1:]), device)

    train_loader = make_loader(Xtr, ytr, batch_size, shuffle=True)
    val_loader = make_loader(Xva, yva, batch_size * 2, shuffle=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=C.LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE,
                                  weight_decay=C.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=C.LR_SCHEDULER_FACTOR,
        patience=C.LR_SCHEDULER_PATIENCE, min_lr=C.MIN_LR)

    history, best, bad_epochs = [], {"val_accuracy": -1.0, "val_loss": np.inf}, 0
    best_state = None
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(va_loss)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, lr=lr))
        improved = va_acc > best["val_accuracy"] or (
            va_acc == best["val_accuracy"] and va_loss < best["val_loss"])
        log.info("%s ep %3d | train loss %.4f acc %.4f | val loss %.4f acc %.4f | lr %.1e | %.1fs%s",
                 name.upper(), epoch, tr_loss, tr_acc, va_loss, va_acc, lr, time.time() - t0,
                 "  *best*" if improved else "")
        if improved:
            best = {"val_accuracy": va_acc, "val_loss": va_loss, "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            if ckpt_path is not None:
                save_checkpoint(ckpt_path, name, model, optimizer, epoch, va_acc, va_loss,
                                model_cfg, mean, std, history)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log.info("%s: early stopping at epoch %d (best epoch %d, val acc %.4f)",
                         name.upper(), epoch, best["epoch"], best["val_accuracy"])
                break

    model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    if ckpt_path is not None:  # final save: same best weights + complete history
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt["history"] = hist.to_dict(orient="list")
        torch.save(ckpt, ckpt_path)
    return model, hist, best


def save_checkpoint(path: Path, name: str, model: nn.Module, optimizer, epoch: int,
                    val_acc: float, val_loss: float, model_cfg: dict, mean, std, history) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": name,
        "model_class": type(model).__name__,
        "model_config": model_cfg,
        "input_feature": MODEL_REGISTRY[name][1],
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_accuracy": float(val_acc),
        "val_loss": float(val_loss),
        "label_mapping": label_mapping(),
        "feature_config": dict(C.FEATURE_CONFIG),
        "norm_stats": {"mean": np.asarray(mean).tolist(), "std": np.asarray(std).tolist()},
        "history": pd.DataFrame(history).to_dict(orient="list"),
        "seed": C.SEED,
        "torch_version": torch.__version__,
    }, path)


def load_checkpoint(path: Path, device=None) -> tuple[nn.Module, dict]:
    """Rebuild a model from a checkpoint written by :func:`save_checkpoint`."""
    device = device or C.get_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], **ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


# ======================================================================================
# Plots
# ======================================================================================
def plot_training_curves(histories: dict[str, pd.DataFrame], path: Path | None = None) -> None:
    path = path or C.PLOTS_DIR / "training_curves.png"
    sns.set_theme(style="whitegrid")
    n = len(histories)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4.3 * n), squeeze=False)
    titles = {"cnn": "2D-CNN (log-Mel + SpecAugment)", "bigru": "BiGRU + attention (MFCC+Δ+ΔΔ)"}
    for i, (name, h) in enumerate(histories.items()):
        best_ep = int(h.loc[h["val_acc"].idxmax(), "epoch"])
        for j, (metric, label) in enumerate([("loss", "Cross-entropy loss"), ("acc", "Accuracy")]):
            ax = axes[i, j]
            ax.plot(h["epoch"], h[f"train_{metric}"], "o-", ms=3, label="Train")
            ax.plot(h["epoch"], h[f"val_{metric}"], "s-", ms=3, label="Validation")
            ax.axvline(best_ep, color="grey", ls="--", lw=1, label=f"Best epoch ({best_ep})")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.set_title(f"{titles.get(name, name)} - {label.lower()}", fontweight="bold")
            ax.legend()
        lr_ax = axes[i, 0].twinx()
        lr_ax.plot(h["epoch"], h["lr"], color="tab:green", alpha=0.35, lw=1)
        lr_ax.set_yscale("log")
        lr_ax.set_ylabel("Learning rate", color="tab:green")
        lr_ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)


# ======================================================================================
# Portable export
# ======================================================================================
def export_portable(ckpt_path: Path, onnx_path: Path = C.ONNX_PATH) -> dict:
    """Export a checkpoint to ONNX (dynamic batch). Falls back to TorchScript on failure."""
    model, ckpt = load_checkpoint(ckpt_path, device=torch.device("cpu"))
    feat = ckpt["input_feature"]
    n_ch = C.N_MELS if feat == "logmel" else C.MFCC_FEATURE_DIM
    dummy = torch.randn(1, n_ch, C.N_FRAMES)
    info = {"source_checkpoint": ckpt_path.name, "model_name": ckpt["model_name"],
            "input_feature": feat, "input_shape": ["batch", n_ch, C.N_FRAMES],
            "val_accuracy": ckpt["val_accuracy"], "label_mapping": ckpt["label_mapping"],
            "feature_config": ckpt["feature_config"]}
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(input_names=["features"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}})
    for dynamo in (False, True):
        try:
            torch.onnx.export(model, (dummy,), str(onnx_path), dynamo=dynamo, **kwargs)
            info["format"] = "onnx"
            info["path"] = onnx_path.name
            break
        except Exception as exc:  # pragma: no cover - depends on torch/onnx versions
            log.warning("ONNX export (dynamo=%s) failed: %s", dynamo, exc)
    else:
        ts_path = onnx_path.with_suffix(".torchscript.pt")
        torch.jit.trace(model, dummy).save(str(ts_path))
        info["format"], info["path"] = "torchscript", ts_path.name
    with open(onnx_path.with_suffix(".json"), "w") as f:
        json.dump(info, f, indent=2)
    log.info("Exported %s -> %s (%s)", ckpt_path.name, info["path"], info["format"])
    return info


# ======================================================================================
# Orchestration
# ======================================================================================
def run_training(feats: dict, meta: pd.DataFrame, epochs: int = C.EPOCHS,
                 models: tuple[str, ...] = ("baseline", "cnn", "bigru")) -> dict:
    C.ensure_dirs()
    data = split_arrays(feats, meta)
    log.info("Train/val/test samples: %d / %d / %d", *(len(data[s]["y"]) for s in C.SPLIT_RATIOS))
    results, histories = {}, {}
    if "baseline" in models:
        results["baseline"] = train_baselines(data)
    ckpts = {"cnn": C.CNN_CKPT_PATH, "bigru": C.BIGRU_CKPT_PATH}
    for name in ("cnn", "bigru"):
        if name in models:
            _, hist, best = train_deep_model(name, data, epochs=epochs, ckpt_path=ckpts[name])
            hist.to_csv(C.METRICS_DIR / f"{name}_history.csv", index=False)
            histories[name], results[name] = hist, best
    if histories:
        plot_training_curves(histories)
    # export the best deep model (by validation accuracy) for deployment
    available = {n: torch.load(p, map_location="cpu", weights_only=False)["val_accuracy"]
                 for n, p in ckpts.items() if p.exists()}
    if available:
        best_name = max(available, key=available.get)
        results["export"] = export_portable(ckpts[best_name])
    with open(C.METRICS_DIR / "training_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    return results
