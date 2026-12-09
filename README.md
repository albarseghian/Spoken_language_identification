# Spoken Language Identification (LID)

**Author:** Aleksandr Barseghyan  
**Course:** *Data Processing 2: Analysis of Sound, Images, and Computer Vision* (Master's Program, 2026)

End-to-end Python project for **Spoken Language Identification** across short 3.0-second utterances.

The system classifies 3.0-second speech clips across **4 distinct languages** (**English, French, German, and Spanish**) from the public [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) speech corpus, enforcing a **strictly speaker-disjoint 70% / 15% / 15% Train / Validation / Test split** so that zero speakers overlap across splits.

---

## 1. Repository Structure

```text
.
├── main.py                  # Single CLI entrypoint (prepare, train, evaluate, --predict, --smoke-test)
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation and usage guide
├── src/
│   ├── __init__.py
│   ├── config.py            # Hyperparameters, paths, deterministic seeds (seed=42), device detection
│   ├── dataset.py           # Hugging Face VoxPopuli loader, speaker-disjoint split, 16 kHz / 3.0 s audio prep
│   ├── features.py          # Log-Mel Spectrograms (64 bands) & MFCC + Δ + ΔΔ (120 dims) + exploratory plots
│   ├── models.py            # Traditional ML baselines (RF, RBF-SVM), 2D-CNN + SpecAugment, BiGRU + Attention
│   ├── train.py             # Training loops, early stopping, ReduceLROnPlateau, checkpointing & ONNX export
│   └── evaluate.py          # Reload-from-disk test evaluation, latency benchmarks, plots & single-file demo
├── tests/
│   └── smoke_test.py        # Fast synthetic end-to-end verification test (zero downloads)
├── models/                  # Saved scalers, joblib baselines, PyTorch checkpoints (.pt) & ONNX model
│   ├── baseline_scaler.joblib
│   ├── baseline_rf.joblib
│   ├── baseline_svm.joblib
│   ├── cnn_best.pt
│   ├── bigru_best.pt
│   └── best_lid_model.onnx
└── outputs/
    ├── plots/               # High-resolution 300 DPI PNG figures for the final PDF report
    │   ├── class_distribution.png
    │   ├── feature_comparison.png
    │   ├── mean_feature_profiles.png
    │   ├── training_curves.png
    │   ├── confusion_matrices.png
    │   └── model_comparison_bar.png
    ├── metrics/             # JSON & CSV evaluation reports and split verification logs
    │   ├── split_verification.json
    │   ├── split_summary.csv
    │   ├── results_summary.csv
    │   ├── results_summary.json
    │   └── per_language_report.csv
    ├── report/              # University scientific report (PDF, Word DOCX, and Markdown)
    │   ├── Spoken_Language_Identification_Scientific_Report.pdf
    │   ├── Spoken_Language_Identification_Scientific_Report.docx
    │   └── Spoken_Language_Identification_Scientific_Report.md
    └── presentation/        # 13-slide 16:9 presentation deck with speaker notes (.pptx, .ppt, .pdf)
        ├── Spoken_Language_Identification_Presentation.pptx
        ├── Spoken_Language_Identification_Presentation.ppt
        └── Spoken_Language_Identification_Presentation.pdf
```

---

## 2. Methodology & Design Highlights

### Dataset & Verifiable Speaker-Disjoint Splitting (`src/dataset.py`)
- **Source:** `facebook/voxpopuli` (European Parliament recordings, automatically fetched via Hugging Face Parquet shards without requiring manual authentication tokens).
- **Why VoxPopuli:** Unlike FLEURS (which lacks speaker IDs in its public metadata) or Common Voice (which requires gated authentication), VoxPopuli provides verified `speaker_id` annotations across hundreds of speakers per language.
- **Speaker-Disjoint 70/15/15 Split:** All utterances are grouped by `speaker_id` *before* splitting. Every speaker is assigned exclusively to Train, Validation, or Test. Explicit assertions (`len(train_speakers & test_speakers) == 0`, etc.) are logged and saved to `outputs/metrics/split_verification.json`.
- **Audio Preprocessing:**
  1. Convert to mono and resample to **16,000 Hz** (`soxr_hq`).
  2. Trim leading and trailing silence (`librosa.effects.trim`, `top_db=30`).
  3. Normalize peak waveform amplitude (`0.95`).
  4. Pad (centered zero-padding) or segment/center-crop clips to **3.0 seconds (`48,000` samples)**. Longer training utterances yield up to 4 non-overlapping 3.0 s segments (speaker-safe data augmentation), while validation and test sets use a single 3.0 s center crop per utterance.

### Acoustic Features (`src/features.py`)
- **Log-Mel Spectrograms:** `n_mels=64`, `n_fft=1024`, `hop_length=256`, `fmin=20 Hz`, `fmax=8000 Hz` $\rightarrow$ shape `(64, 188)` frames per 3.0 s clip.
- **MFCC Sequences:** `n_mfcc=40` stacked with 1st-order ($\Delta$) and 2nd-order ($\Delta\Delta$) temporal derivatives $\rightarrow$ shape `(120, 188)`.
- **MFCC Summary Statistics:** Temporal `mean`, `std`, `min`, and `max` across all 120 MFCC/delta channels $\rightarrow$ `480`-dimensional feature vector for traditional ML classifiers.

### Architectures Compared (`src/models.py`)
1. **Traditional ML Baselines:**
   - `StandardScaler` + **Random Forest** (`500` trees, balanced class weights).
   - `StandardScaler` + **RBF-Kernel SVM** (`C=10.0`, `gamma="scale"`, calibrated probabilities).
2. **Option A — 2D-CNN (`LanguageCNN`):**
   - Built-in per-channel `FeatureNormalizer` buffer + train-time **SpecAugment** (random time and frequency masking).
   - 4 convolutional blocks: `Conv2d(3x3) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2) -> Dropout2d`, progressing through `(32, 64, 128, 256)` channels, followed by `AdaptiveAvgPool2d(1)` and a 2-layer MLP classifier head.
3. **Option B — Sequence Model (`LanguageBiGRU`):**
   - Built-in `FeatureNormalizer` + train-time temporal masking.
   - 2-layer **Bidirectional GRU** (`hidden_size=128` per direction) over frame-level MFCC + $\Delta$ + $\Delta\Delta$ sequences, aggregated via **Bahdanau-style Temporal Attention Pooling** (`AttentionPooling`), followed by `LayerNorm` and a fully connected classifier head.

### Persistence & Portable Deployment (`src/train.py`)
- Fitted `StandardScaler`, Random Forest, and SVM models are saved via `joblib` in `models/`.
- Deep learning checkpoints (`models/cnn_best.pt`, `models/bigru_best.pt`) store `model_state_dict`, `optimizer_state_dict`, `epoch`, `val_accuracy`, `label_mapping` (`id2label`, `label2id`), and `feature_config`.
- The best deep model is automatically exported to **ONNX** (`models/best_lid_model.onnx`) with dynamic batch axes and verified against PyTorch using `onnxruntime`.

---

## 3. Setup & Installation

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA support (falls back gracefully to CPU if no GPU is present)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

---

## 4. Usage

### Run the Complete Pipeline End-to-End
Downloads and caches VoxPopuli shards, creates the speaker-disjoint split, extracts features, generates exploratory 300 DPI plots, trains all models, exports ONNX, and evaluates on the unseen test set:
```bash
python main.py --stage all
```

### Run Individual Stages
```bash
python main.py --stage prepare              # Download, preprocess, extract features & EDA plots
python main.py --stage train --epochs 60    # Train baselines, 2D-CNN, and BiGRU + ONNX export
python main.py --stage evaluate             # Reload saved models from models/ & evaluate on test set
```

### Live Presentation Demo — Single-File Inference
Preprocesses any `.wav`, `.mp3`, `.flac`, or `.ogg` file (mono conversion, 16 kHz resampling, silence trimming, peak normalization, and sliding 3.0 s window probability averaging) using `models/cnn_best.pt` by default (or `--model bigru`). Ready-to-demo unseen test utterances are exported in `outputs/demo_samples/`:
```bash
python main.py --predict outputs/demo_samples/demo_en.wav
python main.py --predict outputs/demo_samples/demo_fr.wav
python main.py --predict path/to/audio.wav --model bigru
```

---

## 5. Experimental Results (Unseen Speaker-Disjoint Test Set)

- **Dataset Summary:** `5,438` utterances (`10,988` total 3.0 s segments) across **594 distinct speakers** (`411` train / `90` validation / `93` test speakers; verified `0` speaker overlap across all splits).
- **Test Set:** `823` utterances from `93` completely unseen speakers across English (`214`), French (`223`), German (`210`), and Spanish (`176`).

| Model | Input Representation | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Model Latency (ms/clip) | Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** | MFCC summary stats (`480`-d) | 36.21% | 37.04% | 35.53% | 35.14% | 119.81 ms | `models/baseline_rf.joblib` |
| **SVM (RBF Kernel)** | MFCC summary stats (`480`-d) | 46.05% | 46.96% | 45.28% | 45.30% | 5.68 ms | `models/baseline_svm.joblib` |
| **BiGRU + Attention** | MFCC + $\Delta$ + $\Delta\Delta$ (`120 × 188`) | 69.38% | 70.08% | 68.99% | 69.08% | 4.30 ms | `models/bigru_best.pt` |
| **2D-CNN + SpecAugment** | Log-Mel Spectrogram (`64 × 188`) | **77.04%** | **78.47%** | **76.34%** | **76.75%** | **0.85 ms** | `models/cnn_best.pt` |
| **2D-CNN (ONNX CPU)** | Log-Mel Spectrogram (`64 × 188`) | **77.04%** | **78.47%** | **76.34%** | **76.75%** | 6.35 ms | `models/best_lid_model.onnx` |

*(ONNX vs. PyTorch numerical parity: `max |p_torch - p_onnx| = 2.41e-6`, `100.0%` prediction agreement.)*

### Quick Synthetic Smoke Test
Verifies all tensor shapes, speaker-disjoint assertions, plots, checkpoints, ONNX parity, and single-file inference in under 30 seconds without downloading data:
```bash
python main.py --smoke-test
```
