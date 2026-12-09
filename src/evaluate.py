"""Test-set evaluation of all saved models (reloaded from ``models/``), metrics, confusion
matrices, comparison plots and single-file inference for live demos."""
from __future__ import annotations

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
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)

from src import config as C  # noqa: E402
from src.dataset import fix_length_segments, load_audio_file  # noqa: E402
from src.features import compute_logmel, compute_mfcc, mfcc_summary_stats  # noqa: E402
from src.models import count_parameters  # noqa: E402
from src.train import load_checkpoint, split_arrays  # noqa: E402

log = logging.getLogger(__name__)
LABEL_NAMES = [C.LANGUAGES[C.ID2LABEL[i]] for i in range(C.NUM_CLASSES)]
DISPLAY = {"rf": "Random Forest", "svm": "SVM (RBF)", "cnn": "2D-CNN", "bigru": "BiGRU-Attn"}


# ======================================================================================
# Inference helpers
# ======================================================================================
@torch.no_grad()
def torch_predict_proba(model, x: np.ndarray, device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size])).float().to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def torch_latency_ms(model, x: np.ndarray, device, n: int = 200, warmup: int = 10) -> float:
    """Batch-size-1 forward latency (ms/sample) on ``device``."""
    model.eval()
    n = min(n, len(x))
    samples = [torch.from_numpy(np.ascontiguousarray(x[i:i + 1])).float().to(device)
               for i in range(n)]
    for s in samples[:warmup]:
        model(s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in samples:
        model(s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / n


def sklearn_latency_ms(model, scaler, x: np.ndarray, n: int = 200) -> float:
    n = min(n, len(x))
    t0 = time.perf_counter()
    for i in range(n):
        model.predict_proba(scaler.transform(x[i:i + 1]))
    return (time.perf_counter() - t0) * 1000 / n


def feature_latency_ms(waves: np.ndarray, n: int = 50) -> dict:
    """Wall-clock cost (ms/sample) of the librosa front-ends used by each model family."""
    n = min(n, len(waves))
    t0 = time.perf_counter()
    for w in waves[:n]:
        compute_logmel(w)
    t_mel = (time.perf_counter() - t0) * 1000 / n
    t0 = time.perf_counter()
    for w in waves[:n]:
        mfcc_summary_stats(compute_mfcc(w))
    t_mfcc = (time.perf_counter() - t0) * 1000 / n
    return {"logmel": t_mel, "mfcc": t_mfcc, "mfcc_stats": t_mfcc}


def compute_metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p,
            "macro_recall": r, "macro_f1": f1}


# ======================================================================================
# Plots
# ======================================================================================
def plot_confusion_matrices(preds: dict, y_true: np.ndarray, path: Path | None = None) -> None:
    path = path or C.PLOTS_DIR / "confusion_matrices.png"
    names = list(preds)
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, len(names), figsize=(4.8 * len(names), 9.2), squeeze=False)
    for j, name in enumerate(names):
        cm = confusion_matrix(y_true, preds[name], labels=range(C.NUM_CLASSES))
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        acc = accuracy_score(y_true, preds[name])
        for i, (mat, fmt, cmap, title) in enumerate([
                (cm, "d", "Blues", "raw counts"), (cm_norm, ".2f", "Greens", "row-normalised")]):
            ax = axes[i, j]
            sns.heatmap(mat, annot=True, fmt=fmt, cmap=cmap, cbar=False, square=True, ax=ax,
                        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                        vmin=0, vmax=None if i == 0 else 1, annot_kws={"size": 11})
            ax.set_title(f"{DISPLAY.get(name, name)} - {title}\n(test acc = {acc:.3f})",
                         fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted language")
            ax.set_ylabel("True language" if j == 0 else "")
            ax.tick_params(axis="x", rotation=30)
            ax.tick_params(axis="y", rotation=0)
    fig.suptitle("Confusion matrices on the speaker-disjoint test set", fontsize=15,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)


def plot_model_comparison(summary: pd.DataFrame, path: Path | None = None) -> None:
    path = path or C.PLOTS_DIR / "model_comparison_bar.png"
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    df = summary.set_index("model")[metrics]
    df.columns = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    long = df.reset_index().melt(id_vars="model", var_name="Metric", value_name="Score")
    sns.set_theme(style="whitegrid")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [3, 1.2]})
    sns.barplot(data=long, x="model", y="Score", hue="Metric", palette="viridis", ax=ax,
                edgecolor="black")
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=7, rotation=90, padding=2)
    ax.set_ylim(max(0.0, long["Score"].min() - 0.15), 1.05)
    ax.set_xlabel("")
    ax.set_title("Test-set classification performance", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    sns.barplot(data=summary, x="model", y="latency_total_ms", color="salmon",
                edgecolor="black", ax=ax2)
    for cont in ax2.containers:
        ax2.bar_label(cont, fmt="%.1f", fontsize=8)
    ax2.set_ylabel("ms / sample (features + model, batch = 1)")
    ax2.set_xlabel("")
    ax2.set_title("Inference latency", fontweight="bold")
    for a in (ax, ax2):
        a.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)


# ======================================================================================
# Full evaluation
# ======================================================================================
def evaluate_all(feats: dict, meta: pd.DataFrame, waves: np.ndarray | None = None) -> pd.DataFrame:
    C.ensure_dirs()
    device = C.get_device()
    test = split_arrays(feats, meta)["test"]
    y = test["y"]
    log.info("Evaluating on %d test samples from %d unseen speakers", len(y),
             test["meta"]["speaker_id"].nunique())
    feat_lat = (feature_latency_ms(np.asarray(waves[test["meta"]["sample_idx"].to_numpy()[:50]]))
                if waves is not None else {"logmel": np.nan, "mfcc": np.nan, "mfcc_stats": np.nan})

    probs, rows, extra = {}, [], {}
    # ---------------- traditional baselines (reloaded from disk) ----------------
    scaler = joblib.load(C.BASELINE_SCALER_PATH)
    for name, path in (("rf", C.BASELINE_RF_PATH), ("svm", C.BASELINE_SVM_PATH)):
        clf = joblib.load(path)
        probs[name] = clf.predict_proba(scaler.transform(test["mfcc_stats"]))
        lat = sklearn_latency_ms(clf, scaler, test["mfcc_stats"])
        rows.append({"model": DISPLAY[name], "key": name, "input": "MFCC stats (480)",
                     "latency_model_ms": lat, "latency_features_ms": feat_lat["mfcc_stats"],
                     "n_parameters": np.nan, "artifact": path.name})

    # ---------------- deep models (reloaded from checkpoints) ----------------
    for name, path in (("cnn", C.CNN_CKPT_PATH), ("bigru", C.BIGRU_CKPT_PATH)):
        if not path.exists():
            log.warning("Missing %s - skipping", path)
            continue
        model, ckpt = load_checkpoint(path, device)
        x = test[ckpt["input_feature"]]
        probs[name] = torch_predict_proba(model, x, device)
        rows.append({"model": DISPLAY[name], "key": name,
                     "input": "log-Mel (64x188)" if name == "cnn" else "MFCC+Δ+ΔΔ (120x188)",
                     "latency_model_ms": torch_latency_ms(model, x, device),
                     "latency_features_ms": feat_lat[ckpt["input_feature"]],
                     "n_parameters": count_parameters(model), "artifact": path.name,
                     "best_epoch": ckpt["epoch"], "val_accuracy": ckpt["val_accuracy"]})
        extra[name] = (model, ckpt)

    # ---------------- ONNX deployment artefact ----------------
    onnx_info = verify_onnx(test, extra)
    if onnx_info:
        probs["onnx"] = onnx_info.pop("probs")
        rows.append(onnx_info.pop("row"))

    # ---------------- metrics ----------------
    preds = {k: p.argmax(1) for k, p in probs.items()}
    for r in rows:
        r.update(compute_metrics(y, preds[r["key"]]))
        r["latency_total_ms"] = r["latency_model_ms"] + (r["latency_features_ms"] or 0)
    summary = pd.DataFrame(rows)
    cols = ["model", "input", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "latency_model_ms", "latency_features_ms", "latency_total_ms", "n_parameters"]
    summary = summary[cols + [c for c in summary.columns if c not in cols]]
    summary.to_csv(C.METRICS_DIR / "results_summary.csv", index=False, float_format="%.4f")

    reports = {r["model"]: classification_report(y, preds[r["key"]], target_names=LABEL_NAMES,
                                                 output_dict=True, zero_division=0) for r in rows}
    per_lang = pd.DataFrame([{"model": m, "language": lang, **{k: v for k, v in rep[lang].items()}}
                             for m, rep in reports.items() for lang in LABEL_NAMES])
    per_lang.to_csv(C.METRICS_DIR / "per_language_report.csv", index=False, float_format="%.4f")
    with open(C.METRICS_DIR / "results_summary.json", "w") as f:
        json.dump({"device": str(device), "n_test_samples": int(len(y)),
                   "n_test_speakers": int(test["meta"]["speaker_id"].nunique()),
                   "summary": summary.replace({np.nan: None}).to_dict(orient="records"),
                   "per_language_reports": reports,
                   "confusion_matrices": {DISPLAY.get(k, k): confusion_matrix(y, p).tolist()
                                          for k, p in preds.items()}}, f, indent=2, default=float)
    np.savez(C.METRICS_DIR / "test_probabilities.npz", y_true=y, **probs)

    main = {k: preds[k] for k in ("rf", "svm", "cnn", "bigru") if k in preds}
    plot_confusion_matrices(main, y)
    plot_model_comparison(summary[summary["key"].isin(main)])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log.info("Test results:\n%s", summary[cols].to_string(index=False, float_format="%.4f"))
    return summary


def verify_onnx(test: dict, loaded: dict) -> dict | None:
    """Run the exported ONNX graph with onnxruntime and check it matches PyTorch."""
    if not C.ONNX_PATH.exists() or not C.ONNX_INFO_PATH.exists():
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        log.warning("onnxruntime not installed - skipping ONNX verification")
        return None
    info = json.loads(C.ONNX_INFO_PATH.read_text())
    name = info["model_name"]
    x = np.ascontiguousarray(test[info["input_feature"]]).astype(np.float32)
    sess = ort.InferenceSession(str(C.ONNX_PATH), providers=["CPUExecutionProvider"])
    logits = np.concatenate([sess.run(None, {"features": x[i:i + 256]})[0]
                             for i in range(0, len(x), 256)])
    e = np.exp(logits - logits.max(1, keepdims=True))
    probs = e / e.sum(1, keepdims=True)
    n = min(200, len(x))
    t0 = time.perf_counter()
    for i in range(n):
        sess.run(None, {"features": x[i:i + 1]})
    lat = (time.perf_counter() - t0) * 1000 / n
    if name in loaded:
        model, _ = loaded[name]
        torch_probs = torch_predict_proba(model, x, next(model.parameters()).device)
        diff = float(np.abs(torch_probs - probs).max())
        agree = float((torch_probs.argmax(1) == probs.argmax(1)).mean())
        log.info("ONNX check (%s): max |p_torch - p_onnx| = %.2e, argmax agreement = %.4f",
                 name, diff, agree)
        info.update(max_abs_prob_diff=diff, argmax_agreement=agree)
        with open(C.ONNX_INFO_PATH, "w") as f:
            json.dump(info, f, indent=2)
    row = {"model": f"{DISPLAY[name]} [ONNX-CPU]", "key": "onnx", "input": info["input_feature"],
           "latency_model_ms": lat, "latency_features_ms": np.nan, "n_parameters": np.nan,
           "artifact": C.ONNX_PATH.name}
    return {"probs": probs, "row": row}


# ======================================================================================
# Single-file inference (live demo)
# ======================================================================================
def predict_file(audio_path: str, ckpt_path: Path = C.CNN_CKPT_PATH, window_hop_s: float = 1.5,
                 max_windows: int = 20, verbose: bool = True) -> dict:
    """Predict the spoken language of an arbitrary audio file.

    The file is preprocessed exactly like the training data (mono, 16 kHz, trim, normalise);
    long recordings are scored with sliding 3-s windows (hop 1.5 s) and the softmax
    probabilities are averaged.
    """
    device = C.get_device()
    model, ckpt = load_checkpoint(Path(ckpt_path), device)
    t0 = time.perf_counter()
    y = load_audio_file(str(audio_path))
    n, hop = C.NUM_SAMPLES, int(window_hop_s * C.SAMPLE_RATE)
    if len(y) <= n:
        windows = fix_length_segments(y, 1)
    else:
        starts = list(range(0, len(y) - n + 1, hop))[:max_windows]
        windows = [y[s:s + n] for s in starts]
    feat_fn = compute_logmel if ckpt["input_feature"] == "logmel" else compute_mfcc
    x = np.stack([feat_fn(w) for w in windows])
    p = torch_predict_proba(model, x, device).mean(0)
    elapsed = (time.perf_counter() - t0) * 1000
    id2label = {int(k): v for k, v in ckpt["label_mapping"]["id2label"].items()}
    langs = ckpt["label_mapping"]["languages"]
    ranking = sorted(((langs[id2label[i]], float(p[i])) for i in range(len(p))),
                     key=lambda t: -t[1])
    result = {"file": str(audio_path), "model": ckpt["model_name"],
              "duration_s": round(len(y) / C.SAMPLE_RATE, 2), "n_windows": len(windows),
              "prediction": ranking[0][0], "confidence": ranking[0][1],
              "probabilities": dict(ranking), "latency_ms": round(elapsed, 1)}
    if verbose:
        print(f"\nFile      : {audio_path}")
        print(f"Model     : {ckpt['model_name']} ({Path(ckpt_path).name}, "
              f"val acc {ckpt['val_accuracy']:.3f})")
        print(f"Audio     : {result['duration_s']} s after trimming, {len(windows)} x 3-s window(s)")
        print("-" * 52)
        for lang, prob in ranking:
            print(f"  {lang:<10s} {prob * 100:6.2f}%  {'#' * int(round(prob * 30))}")
        print("-" * 52)
        print(f"Predicted : {ranking[0][0].upper()} ({ranking[0][1] * 100:.1f}%)"
              f"  | {elapsed:.0f} ms on {device}\n")
    return result
