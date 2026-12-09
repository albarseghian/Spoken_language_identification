"""Central configuration: paths, hyper-parameters, random seeds and device handling.

Every other module imports its constants from here so that an experiment is fully
described by this single file.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"                # downloaded parquet shards
PROCESSED_DIR = DATA_DIR / "processed"    # preprocessed waveforms, metadata and features
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
METRICS_DIR = OUTPUTS_DIR / "metrics"

WAVEFORMS_FILE = PROCESSED_DIR / "waveforms.npy"
METADATA_FILE = PROCESSED_DIR / "metadata.csv"
FEATURES_FILE = PROCESSED_DIR / "features.npz"

# Model artefacts (names required by the project specification)
BASELINE_SCALER_PATH = MODELS_DIR / "baseline_scaler.joblib"
BASELINE_RF_PATH = MODELS_DIR / "baseline_rf.joblib"
BASELINE_SVM_PATH = MODELS_DIR / "baseline_svm.joblib"
BASELINE_INFO_PATH = MODELS_DIR / "baseline_info.json"
CNN_CKPT_PATH = MODELS_DIR / "cnn_best.pt"
BIGRU_CKPT_PATH = MODELS_DIR / "bigru_best.pt"
ONNX_PATH = MODELS_DIR / "best_lid_model.onnx"
ONNX_INFO_PATH = MODELS_DIR / "best_lid_model.json"

# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
# VoxPopuli (European Parliament speech) is public, needs no authentication token, is
# served as parquet by the Hugging Face Hub and -- crucially -- ships a real `speaker_id`
# column, which makes a *verifiable* speaker-disjoint split possible.
# (FLEURS has Armenian/Russian but exposes no speaker identifiers; Common Voice is gated.)
HF_DATASET = "facebook/voxpopuli"
HF_REVISION = "refs/convert/parquet"
# The official VoxPopuli "test" split per language holds ~1.5-1.9k utterances from
# ~100-290 distinct speakers -- plenty of speaker diversity for our own 70/15/15 re-split.
HF_SOURCE_SPLIT = "test"

LANGUAGES = {          # HF config name -> human readable label
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
}
LANGUAGE_CODES = list(LANGUAGES.keys())
LABEL2ID = {code: i for i, code in enumerate(LANGUAGE_CODES)}
ID2LABEL = {i: code for code, i in LABEL2ID.items()}
NUM_CLASSES = len(LANGUAGE_CODES)

MAX_CLIPS_PER_LANGUAGE = 1500   # well above the 400-600 clips/language minimum
MAX_CLIPS_PER_SPEAKER = 20      # cap so that no single speaker dominates a language
MIN_CLIP_SECONDS = 1.0          # discard (post-trim) clips shorter than this

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# --------------------------------------------------------------------------------------
# Audio preprocessing
# --------------------------------------------------------------------------------------
SAMPLE_RATE = 16_000
CLIP_DURATION = 3.0
NUM_SAMPLES = int(SAMPLE_RATE * CLIP_DURATION)   # 48,000
TRIM_TOP_DB = 30            # librosa.effects.trim threshold
NORMALIZATION = "peak"      # "peak" or "rms"
PEAK_LEVEL = 0.95
RMS_LEVEL = 0.1
# Training clips longer than 3 s are cut into several non-overlapping 3 s segments
# (data augmentation that never leaks a speaker across splits). Val/test use one
# centre crop per clip so that every evaluation sample is an independent utterance.
TRAIN_SEGMENTS_PER_CLIP = 4
EVAL_SEGMENTS_PER_CLIP = 1

# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64
N_MFCC = 40
FMIN = 20.0
FMAX = SAMPLE_RATE / 2
N_FRAMES = 1 + NUM_SAMPLES // HOP_LENGTH         # 188 frames (centered STFT)
MFCC_FEATURE_DIM = N_MFCC * 3                    # MFCC + delta + delta-delta = 120

FEATURE_CONFIG = {
    "sample_rate": SAMPLE_RATE,
    "duration": CLIP_DURATION,
    "num_samples": NUM_SAMPLES,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "n_mels": N_MELS,
    "n_mfcc": N_MFCC,
    "fmin": FMIN,
    "fmax": FMAX,
    "n_frames": N_FRAMES,
    "trim_top_db": TRIM_TOP_DB,
    "normalization": NORMALIZATION,
}

# --------------------------------------------------------------------------------------
# Traditional ML baseline
# --------------------------------------------------------------------------------------
RF_PARAMS = dict(n_estimators=500, max_features="sqrt", min_samples_leaf=1,
                 class_weight="balanced", n_jobs=-1, random_state=SEED)
# probabilities via Platt-style calibration (CalibratedClassifierCV, the sklearn>=1.9
# replacement for SVC(probability=True))
SVM_PARAMS = dict(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced",
                  random_state=SEED)
SVM_CALIBRATION_CV = 5

# --------------------------------------------------------------------------------------
# Deep learning
# --------------------------------------------------------------------------------------
BATCH_SIZE = 64
EPOCHS = 70
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.1
EARLY_STOPPING_PATIENCE = 14
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 5
MIN_LR = 1e-5
GRAD_CLIP_NORM = 5.0
NUM_WORKERS = 0

CNN_CONFIG = dict(channels=(64, 128, 256, 384), dropout2d=0.08, fc_hidden=256, dropout=0.35,
                  spec_augment=True, freq_mask_param=8, time_mask_param=20,
                  num_freq_masks=1, num_time_masks=1, utterance_cmn=True)
BIGRU_CONFIG = dict(hidden_size=192, num_layers=2, rnn_dropout=0.35, attn_dim=128,
                    fc_hidden=192, dropout=0.4, time_mask_param=20, num_time_masks=2,
                    utterance_cmn=False)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) and request deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover - torch is a hard requirement
        pass


def get_device():
    """Return CUDA device when available (and functional), otherwise CPU."""
    import torch

    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")  # make sure the kernels run on this GPU
            return torch.device("cuda")
        except Exception as exc:  # e.g. unsupported compute capability
            print(f"[config] CUDA present but unusable ({exc}); falling back to CPU")
    return torch.device("cpu")
