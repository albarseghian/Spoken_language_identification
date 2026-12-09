"""Feature extraction (log-Mel spectrograms, MFCC + deltas, MFCC summary statistics) and
exploratory visualisations for the report."""
from __future__ import annotations

import logging

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src import config as C  # noqa: E402

log = logging.getLogger(__name__)
DPI = 300
LANG_PALETTE = dict(zip(C.LANGUAGE_CODES, sns.color_palette("Set2", C.NUM_CLASSES)))


# ======================================================================================
# Single-clip feature extraction
# ======================================================================================
def _mel_power(y: np.ndarray) -> np.ndarray:
    return librosa.feature.melspectrogram(y=y, sr=C.SAMPLE_RATE, n_fft=C.N_FFT,
                                          hop_length=C.HOP_LENGTH, n_mels=C.N_MELS,
                                          fmin=C.FMIN, fmax=C.FMAX, power=2.0)


def compute_logmel(y: np.ndarray) -> np.ndarray:
    """Log-Mel spectrogram in dB, shape (n_mels=64, n_frames=188)."""
    return librosa.power_to_db(_mel_power(y), ref=1.0, amin=1e-10, top_db=80.0).astype(np.float32)


def compute_mfcc(y: np.ndarray, logmel: np.ndarray | None = None) -> np.ndarray:
    """MFCC (40) + delta + delta-delta, shape (120, n_frames)."""
    if logmel is None:
        logmel = compute_logmel(y)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=C.N_MFCC)
    d1 = librosa.feature.delta(mfcc, order=1)
    d2 = librosa.feature.delta(mfcc, order=2)
    return np.concatenate([mfcc, d1, d2], axis=0).astype(np.float32)


def mfcc_summary_stats(mfcc_seq: np.ndarray) -> np.ndarray:
    """Mean, std, min and max over time of every MFCC/delta channel -> (..., 480)."""
    return np.concatenate([mfcc_seq.mean(-1), mfcc_seq.std(-1),
                           mfcc_seq.min(-1), mfcc_seq.max(-1)], axis=-1).astype(np.float32)


def extract_clip_features(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logmel = compute_logmel(y)
    return logmel, compute_mfcc(y, logmel)


def extract_features(waves: np.ndarray, n_jobs: int = -1) -> dict[str, np.ndarray]:
    """Vectorised extraction over all clips (parallel on CPU)."""
    out = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(extract_clip_features)(np.asarray(w, dtype=np.float32)) for w in waves)
    logmel = np.stack([o[0] for o in out])
    mfcc = np.stack([o[1] for o in out])
    return {"logmel": logmel, "mfcc": mfcc, "mfcc_stats": mfcc_summary_stats(mfcc)}


def compute_or_load_features(waves: np.ndarray, force: bool = False) -> dict[str, np.ndarray]:
    if not force and C.FEATURES_FILE.exists():
        feats = dict(np.load(C.FEATURES_FILE))
        if len(feats["logmel"]) == len(waves):
            log.info("Loaded cached features from %s", C.FEATURES_FILE)
            return feats
    log.info("Extracting log-Mel / MFCC features for %d clips ...", len(waves))
    feats = extract_features(waves)
    np.savez(C.FEATURES_FILE, **feats)
    log.info("logmel %s | mfcc %s | mfcc_stats %s", feats["logmel"].shape,
             feats["mfcc"].shape, feats["mfcc_stats"].shape)
    return feats


def channel_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over (samples, time) for (N, channels, time) arrays."""
    mean = x.mean(axis=(0, 2)).astype(np.float32)
    std = (x.std(axis=(0, 2)) + 1e-5).astype(np.float32)
    return mean, std


# ======================================================================================
# Visualisations
# ======================================================================================
def plot_class_distribution(meta: pd.DataFrame, path=None) -> None:
    path = path or C.PLOTS_DIR / "class_distribution.png"
    clips = meta.drop_duplicates("clip_id")
    order = ["train", "val", "test"]
    langs = [C.LANGUAGES[c] for c in C.LANGUAGE_CODES]
    clip_ct = clips.groupby(["split", "language"]).size().unstack().reindex(order)
    seg_ct = meta.groupby(["split", "language"]).size().unstack().reindex(order)
    spk_ct = meta.groupby(["split", "language"])["speaker_id"].nunique().unstack().reindex(order)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, df, title in zip(axes, [clip_ct, seg_ct, spk_ct],
                             ["Utterances (clips)", "3-s training samples (segments)",
                              "Distinct speakers"]):
        df = df[C.LANGUAGE_CODES]
        df.columns = langs
        df.plot(kind="bar", ax=ax, color=[LANG_PALETTE[c] for c in C.LANGUAGE_CODES],
                edgecolor="black", width=0.8)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Split")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=0)
        for cont in ax.containers:
            ax.bar_label(cont, fontsize=7, padding=1)
        ax.legend(title="Language", fontsize=8)
    fig.suptitle("Speaker-disjoint 70/15/15 split - VoxPopuli (zero speaker overlap)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)


def _pick_examples(meta: pd.DataFrame) -> dict[str, int]:
    rng = np.random.default_rng(C.SEED)
    out = {}
    for lang in C.LANGUAGE_CODES:
        cand = meta[(meta["language"] == lang) & (meta["split"] == "train")]
        if "trimmed_duration" in cand and (cand["trimmed_duration"] >= C.CLIP_DURATION).any():
            cand = cand[cand["trimmed_duration"] >= C.CLIP_DURATION]  # avoid padded examples
        out[lang] = int(cand["sample_idx"].iloc[rng.integers(len(cand))])
    return out


def plot_feature_comparison(waves: np.ndarray, feats: dict, meta: pd.DataFrame, path=None) -> None:
    """Waveform / log-Mel / MFCC panels for one example per language."""
    path = path or C.PLOTS_DIR / "feature_comparison.png"
    examples = _pick_examples(meta)
    sns.set_theme(style="white")
    fig, axes = plt.subplots(3, C.NUM_CLASSES, figsize=(5 * C.NUM_CLASSES, 12.2),
                             gridspec_kw={"height_ratios": [0.62, 1, 1], "hspace": 0.36})
    t = np.arange(C.NUM_SAMPLES) / C.SAMPLE_RATE
    for j, lang in enumerate(C.LANGUAGE_CODES):
        idx = examples[lang]
        axes[0, j].plot(t, waves[idx], color=LANG_PALETTE[lang], lw=0.4)
        axes[0, j].set_xlim(0, C.CLIP_DURATION)
        axes[0, j].set_ylim(-1, 1)
        axes[0, j].set_title(f"{C.LANGUAGES[lang]} ({meta.loc[idx, 'speaker_id']})",
                             fontsize=13, fontweight="bold")
        axes[0, j].set_xlabel("Time (s)")
        img1 = librosa.display.specshow(feats["logmel"][idx], sr=C.SAMPLE_RATE,
                                        hop_length=C.HOP_LENGTH, x_axis="time", y_axis="mel",
                                        fmin=C.FMIN, fmax=C.FMAX, cmap="magma", ax=axes[1, j],
                                        vmin=-80, vmax=0)
        axes[1, j].set_title("Log-Mel spectrogram (64 bands)")
        img2 = librosa.display.specshow(feats["mfcc"][idx][:C.N_MFCC], sr=C.SAMPLE_RATE,
                                        hop_length=C.HOP_LENGTH, x_axis="time", cmap="coolwarm",
                                        ax=axes[2, j], vmin=-60, vmax=60)
        axes[2, j].set_title("MFCC (40 coefficients)")
        axes[2, j].set_ylabel("MFCC index")
        if j > 0:
            for r in range(3):
                axes[r, j].set_ylabel("")
    axes[0, 0].set_ylabel("Amplitude")
    fig.colorbar(img1, ax=axes[1, :].tolist(), format="%+2.0f dB", pad=0.01, fraction=0.015)
    fig.colorbar(img2, ax=axes[2, :].tolist(), pad=0.01, fraction=0.015)
    fig.suptitle("Acoustic representations of 3-s utterances across languages",
                 fontsize=16, fontweight="bold")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)


def plot_mean_feature_profiles(feats: dict, meta: pd.DataFrame, path=None) -> None:
    """Average long-term spectral envelope and MFCC profile per language (train split)."""
    path = path or C.PLOTS_DIR / "mean_feature_profiles.png"
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    mel_freqs = librosa.mel_frequencies(n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)
    train = meta[meta["split"] == "train"]
    for lang in C.LANGUAGE_CODES:
        idx = train.loc[train["language"] == lang, "sample_idx"].to_numpy()
        mel = feats["logmel"][idx].mean(axis=2)            # (n, 64)
        mf = feats["mfcc"][idx, :C.N_MFCC].mean(axis=2)     # (n, 40)
        for ax, x, data in [(axes[0], mel_freqs, mel), (axes[1], np.arange(C.N_MFCC), mf)]:
            m, s = data.mean(0), data.std(0) / np.sqrt(len(data))
            ax.plot(x, m, label=C.LANGUAGES[lang], color=LANG_PALETTE[lang], lw=2)
            ax.fill_between(x, m - 1.96 * s, m + 1.96 * s, color=LANG_PALETTE[lang], alpha=0.25)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Frequency (Hz, mel-spaced bands)")
    axes[0].set_ylabel("Mean log-Mel energy (dB)")
    axes[0].set_title("Long-term average spectrum per language (95% CI)", fontweight="bold")
    axes[1].set_xlabel("MFCC coefficient")
    axes[1].set_ylabel("Mean value")
    axes[1].set_title("Mean MFCC profile per language (95% CI)", fontweight="bold")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)


def make_exploratory_plots(waves: np.ndarray, feats: dict, meta: pd.DataFrame) -> None:
    C.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(meta)
    plot_feature_comparison(waves, feats, meta)
    plot_mean_feature_profiles(feats, meta)
