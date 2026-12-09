# Speaker-Disjoint Spoken Language Identification Across European Languages
**A Comparative Study of Classical Machine Learning, 2D-CNNs with SpecAugment, and Attentive BiGRUs**

*Author: **Aleksandr Barseghyan***  
*Master's Course Project Report — Data Processing 2: Analysis of Sound, Images, and Computer Vision (2026)*

---

## Abstract
Spoken Language Identification (LID) is a foundational front-end component in multilingual speech recognition, spoken dialogue routing, and multimedia indexing. A common pitfall in academic LID benchmarks is *speaker leakage*—allowing recordings from the same speaker into both training and test partitions—which enables classifiers to memorize speaker vocal tract timbre rather than language-discriminative phonotactics and prosody. In this work, we design, train, and evaluate an end-to-end, strictly **speaker-disjoint** LID system across four languages (**English, French, German, and Spanish**) from the public `facebook/voxpopuli` speech corpus (`5,438` utterances yielding `10,988` three-second audio segments across **594 distinct speakers**). All waveforms are standardized to `16,000 Hz` mono, silence-trimmed, peak-normalized, and framed into `3.0 s` (`48,000`-sample) clips. Comparing three distinct modeling families on identical splits, we show that classical classifiers on 480-d MFCC summary statistics achieve **36.21%** (Random Forest) and **46.05%** (calibrated RBF-SVM) accuracy on unseen test speakers (`93` speakers, `823` utterances), whereas frame-level sequence modeling via a 2-layer Bidirectional GRU with Bahdanau temporal attention (**LanguageBiGRU**, `1.15M` params) reaches **69.38%** (`Macro F1 = 0.6908`), and a 4-block 2D Convolutional Neural Network with utterance spectral mean normalization and **SpecAugment** (**LanguageCNN**, `1.36M` params) achieves **77.04% test accuracy** (`81.88%` validation accuracy, `Macro Precision = 0.7847`, `Macro F1 = 0.7675`) at **0.85 ms/clip** GPU inference latency. Exporting `LanguageCNN` to **ONNX** provides portable CPU inference (`6.35 ms/clip`) with exact numerical parity (`max |p_torch - p_onnx| = 2.41e-6`, `100.0%` agreement).

---

## 1. Introduction & Problem Statement
Given a 3.0-second speech signal $x[n]$ sampled at $f_s = 16\text{ kHz}$ ($N = 48,000$ samples) uttered by an unseen speaker $s \notin \mathcal{S}_{\text{train}} \cup \mathcal{S}_{\text{val}}$, the system estimates posterior probabilities $P(y \mid x)$ over four Indo-European languages spanning the **Germanic** (*English, German*) and **Romance** (*French, Spanish*) branches. Operating under a 3-second audio constraint (~6–10 syllables) without speaker overlap requires models to capture fine-grained spectro-temporal cues—formant trajectories, sibilant frequency distributions, nasalization, and syllable-timed vs. stress-timed prosodic cadences—invariant to speaker vocal tract length and microphone coloration.

---

## 2. Dataset & Verifiable Speaker-Disjoint Partitioning
We selected `facebook/voxpopuli` (European Parliament plenary speech) because it supports automated unauthenticated Parquet downloads via Hugging Face and ships verified `speaker_id` annotations across hundreds of speakers per language (unlike FLEURS, which omits speaker IDs, or Common Voice, which requires gated authentication). Utterances were sampled round-robin across speakers (`MAX_CLIPS_PER_SPEAKER = 20`, minimum trimmed length `1.0 s`, `seed = 42`), and **speakers** were partitioned globally into **70% Train / 15% Validation / 15% Test**:

- **Zero Speaker Overlap Verified (`outputs/metrics/split_verification.json`):** `411` Train speakers, `90` Validation speakers, `93` Test speakers; `|Train ∩ Val| = 0`, `|Train ∩ Test| = 0`, `|Val ∩ Test| = 0`.

| Language | Train Clips | Train 3-s Segments | Train Speakers | Val Clips | Val Speakers | Test Clips | Test Speakers | Total Clips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **English (`en`)** | 1,041 | 2,473 | 196 | 245 | 42 | 214 | 47 | 1,500 |
| **French (`fr`)** | 982 | 2,450 | 96 | 207 | 20 | 223 | 27 | 1,412 |
| **German (`de`)** | 995 | 2,240 | 82 | 217 | 19 | 210 | 18 | 1,422 |
| **Spanish (`es`)** | 758 | 2,163 | 71 | 170 | 13 | 176 | 12 | 1,104 |
| **Global Total** | **3,776 (69.4%)** | **9,326** | **411 unique** | **839 (15.4%)** | **90 unique** | **823 (15.1%)** | **93 unique** | **5,438** |

![Class and Speaker Distribution](../plots/class_distribution.png)

---

## 3. Audio Preprocessing & Feature Extraction
1. **Waveform Standardization:** Stereo-to-mono downmix $\rightarrow$ `soxr_hq` resampling to `16,000 Hz` $\rightarrow$ silence trimming (`librosa.effects.trim`, `top_db=30`) $\rightarrow$ peak normalization (`0.95`) $\rightarrow$ `3.0 s` center-padding / center-cropping (up to `4` non-overlapping `3.0 s` windows per training clip).
2. **Log-Mel Spectrograms (`64 × 188`):** `n_fft=1024` (64 ms), `hop_length=256` (16 ms), `n_mels=64` over `[20 Hz, 8,000 Hz]`, 80 dB dynamic range.
3. **MFCC + $\Delta$ + $\Delta\Delta$ (`120 × 188`) & Summary Statistics (`480`-d):** `n_mfcc=40` plus 1st- and 2nd-order temporal derivatives (`120` channels); temporal `mean`, `std`, `min`, and `max` yield the 480-d baseline representation.

![Acoustic Feature Comparison](../plots/feature_comparison.png)

![Long-Term Average Spectral and MFCC Profiles](../plots/mean_feature_profiles.png)

---

## 4. Model Architectures & Training Protocol
- **Traditional ML Baselines:** `StandardScaler` + **Random Forest** (`500` trees, balanced weights) and **Calibrated RBF-SVM** (`C=10.0`, `gamma="scale"`, 5-fold Platt scaling).
- **Option A — `LanguageCNN` (`1,355,204` params):** Embedded `FeatureNormalizer` with utterance spectral mean subtraction + train-time **SpecAugment** (`freq_mask=8`, `time_mask=20`) + 4 blocks of `Conv2d(3×3) -> BatchNorm2d -> ReLU -> MaxPool2d(2×2) -> Dropout2d(0.08)` across channels `(64, 128, 256, 384)` + `AdaptiveAvgPool2d(1)` + MLP (`384 -> 256 -> 4`).
- **Option B — `LanguageBiGRU` (`1,152,452` params):** Embedded `FeatureNormalizer` + temporal masking + 2-layer Bidirectional GRU (`hidden_size=192` per direction, dropout `0.35`) + **Bahdanau Additive Temporal Attention Pooling** + `LayerNorm` + MLP (`384 -> 192 -> 4`).
- **Training:** AdamW (`lr=1e-3`, `weight_decay=1e-3`), label smoothing (`0.1`), gradient clipping (`5.0`), `ReduceLROnPlateau` (`factor=0.5`, `patience=5`), early stopping (`patience=14`), and ONNX opset-17 export.

![Training and Validation Curves](../plots/training_curves.png)

---

## 5. Experimental Results & Error Analysis

### 5.1 Overall Test-Set Performance (`823` utterances, `93` unseen speakers)

| Model | Input Representation | Params | Val Acc | Test Acc | Macro Prec | Macro Rec | Macro F1 | Model Latency | Total Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | MFCC stats (`480`-d) | — | 35.64% | 36.21% | 0.3704 | 0.3553 | 0.3514 | 119.81 ms | 126.38 ms |
| **SVM (RBF Kernel)** | MFCC stats (`480`-d) | — | 46.36% | 46.05% | 0.4696 | 0.4528 | 0.4530 | 5.68 ms | 12.25 ms |
| **BiGRU + Attention** | MFCC+$\Delta$+$\Delta\Delta$ (`120×188`) | 1.15M | 74.49% | 69.38% | 0.7008 | 0.6899 | 0.6908 | 4.30 ms | **10.87 ms** |
| **2D-CNN + SpecAugment** | Log-Mel (`64×188`) | 1.36M | **81.88%** | **77.04%** | **0.7847** | **0.7634** | **0.7675** | **0.85 ms** | 19.38 ms |
| **2D-CNN (ONNX CPU)** | Log-Mel (`64×188`) | 1.36M | 81.88% | **77.04%** | **0.7847** | **0.7634** | **0.7675** | 6.35 ms | 24.88 ms |

![Model Performance and Latency Comparison](../plots/model_comparison_bar.png)

### 5.2 Per-Language Classification Metrics & Genealogical Confusion Structure

| Language (Test Support) | SVM F1 | BiGRU Prec | BiGRU Rec | BiGRU F1 | 2D-CNN Prec | 2D-CNN Rec | 2D-CNN F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **English** (`n = 214`, `47` spk) | 0.4905 | 0.7330 | 0.6542 | 0.6914 | **0.7366** | **0.7710** | **0.7534** |
| **French** (`n = 223`, `27` spk) | 0.5257 | 0.6690 | 0.8520 | 0.7495 | **0.7787** | **0.8834** | **0.8277** |
| **German** (`n = 210`, `18` spk) | 0.3945 | 0.6396 | 0.6000 | 0.6192 | **0.7195** | **0.7571** | **0.7378** |
| **Spanish** (`n = 176`, `12` spk) | 0.4014 | 0.7616 | **0.6534** | 0.7034 | **0.9040** | 0.6420 | **0.7508** |

![Confusion Matrices](../plots/confusion_matrices.png)

- **Key Finding 1 (Time Collapse vs. Sequence vs. 2D Time-Frequency):** Retaining temporal dynamics (`BiGRU`) improves accuracy by **+23.33 pp** over the best static baseline (`SVM`), while full 2D spectro-temporal convolutions (`2D-CNN`) add a further **+7.66 pp** (**+30.99 pp** over SVM) because Log-Mel filterbanks preserve pitch-harmonic and formant-transition structures lost under DCT compression.
- **Key Finding 2 (Genealogical Error Alignment):** Residual 2D-CNN errors occur primarily within language families—Germanic (`EN ↔ DE`: 34 and 33 clips) and Romance (`ES → FR`: 28 clips)—while cross-family errors (`DE → ES`: 1 clip, `0.48%`) are nearly zero.
- **Key Finding 3 (Portable Deployment):** `models/best_lid_model.onnx` matches CUDA PyTorch predictions on 100% of test samples (`max |Δp| = 2.41e-6`) at `6.35 ms/clip` on CPU.

---

## 6. Conclusion
Enforcing strict speaker-disjoint evaluation across 594 VoxPopuli speakers reveals a decisive hierarchy among acoustic representations and model families: 2D convolutional networks regularized with utterance spectral mean normalization and SpecAugment over Log-Mel spectrograms substantially outperform both classical MFCC moment classifiers and recurrent MFCC sequence models while delivering real-time GPU (`0.85 ms`) and ONNX CPU (`6.35 ms`) inference.

---

## References
1. Wang, C. et al. (2021). *VoxPopuli: A Large-Scale Multilingual Speech Corpus for Representation Learning, Semi-Supervised Learning and Interpretation.* ACL-IJCNLP 2021.
2. Park, D. S. et al. (2019). *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech 2019.
3. Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015.
4. Davis, S., & Mermelstein, P. (1980). *Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences.* IEEE TASSP.
5. McFee, B. et al. (2015). *librosa: Audio and Music Signal Analysis in Python.* SciPy 2015.
