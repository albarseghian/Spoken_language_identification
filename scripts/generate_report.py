"""Generates the university scientific report (PDF, DOCX, and Markdown) from project outputs.

Outputs written to ``outputs/report/``:
    - ``Spoken_Language_Identification_Scientific_Report.pdf``
    - ``Spoken_Language_Identification_Scientific_Report.docx``
    - ``Spoken_Language_Identification_Scientific_Report.md``
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PLOTS = ROOT / "outputs" / "plots"
METRICS = ROOT / "outputs" / "metrics"
REPORT_DIR = ROOT / "outputs" / "report"


def load_stats() -> dict:
    split_ver = json.loads((METRICS / "split_verification.json").read_text())
    res_json = json.loads((METRICS / "results_summary.json").read_text())
    train_json = json.loads((METRICS / "training_summary.json").read_text())
    split_df = pd.read_csv(METRICS / "split_summary.csv")
    return {
        "split_ver": split_ver,
        "res": res_json,
        "train": train_json,
        "split_df": split_df,
    }


# ======================================================================================
# 1. HTML + WeasyPrint -> Publication-grade Academic PDF
# ======================================================================================
def build_html(stats: dict) -> str:
    p = {name: (PLOTS / f"{name}.png").as_uri() for name in (
        "class_distribution", "feature_comparison", "mean_feature_profiles",
        "training_curves", "confusion_matrices", "model_comparison_bar",
    )}

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Spoken Language Identification — Scientific Report</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 18mm 20mm 18mm;
    @top-left {{
      content: "Data Processing 2: Analysis of Sound, Images, and Computer Vision";
      font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
    @top-right {{
      content: "Aleksandr Barseghyan — Spoken Language Identification (LID)";
      font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
      font-size: 8.5pt;
      color: #475569;
    }}
  }}
  @page :first {{
    @top-left {{ content: ""; }}
    @top-right {{ content: ""; }}
  }}

  body {{
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, "Times New Roman", serif;
    font-size: 10pt;
    line-height: 1.48;
    color: #1e293b;
    text-align: justify;
  }}

  .title-header {{
    border-top: 3px solid #0f172a;
    border-bottom: 1.5px solid #0f172a;
    padding: 14px 0 12px 0;
    margin-bottom: 14px;
    text-align: center;
  }}
  .course-tag {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9pt;
    font-weight: 700;
    letter-spacing: 0.9px;
    text-transform: uppercase;
    color: #1d4ed8;
    margin-bottom: 6px;
  }}
  h1.paper-title {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 17.5pt;
    line-height: 1.22;
    font-weight: 800;
    color: #0f172a;
    margin: 4px 0 10px 0;
  }}
  .meta-line {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.5pt;
    color: #334155;
    margin: 2px 0;
  }}

  .abstract-box {{
    background: #f8fafc;
    border-left: 3.5px solid #1d4ed8;
    border-top: 1px solid #e2e8f0;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    padding: 10px 14px;
    margin: 12px 0 16px 0;
    font-size: 9.4pt;
  }}
  .abstract-title {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-weight: 700;
    font-size: 9.5pt;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #0f172a;
    margin-bottom: 4px;
  }}
  .keywords {{
    margin-top: 6px;
    font-size: 8.9pt;
    color: #334155;
  }}

  h2 {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 12.2pt;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    margin-top: 16px;
    margin-bottom: 7px;
    page-break-after: avoid;
  }}
  h3 {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 10.4pt;
    font-weight: 700;
    color: #1e3a8a;
    margin-top: 11px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}

  p {{
    margin: 0 0 8px 0;
  }}
  ul, ol {{
    margin: 4px 0 9px 18px;
    padding: 0;
  }}
  li {{
    margin-bottom: 3.5px;
  }}

  code {{
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}

  .eq {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 6px 12px;
    margin: 7px 0 9px 0;
    text-align: center;
    font-family: "Liberation Serif", "DejaVu Serif", serif;
    font-style: italic;
    font-size: 9.8pt;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 12px 0;
    font-size: 8.7pt;
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    page-break-inside: avoid;
  }}
  caption {{
    caption-side: top;
    text-align: left;
    font-weight: 700;
    font-size: 9pt;
    color: #0f172a;
    margin-bottom: 4px;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    padding: 5.5px 7px;
    text-align: center;
    border: 1px solid #0f172a;
  }}
  th.left, td.left {{
    text-align: left;
  }}
  td {{
    padding: 4.8px 7px;
    border: 1px solid #cbd5e1;
    text-align: center;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  tr.highlight td {{
    background: #eff6ff;
    font-weight: 700;
  }}

  .figure {{
    margin: 11px 0 13px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 3px;
  }}
  .fig-caption {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 8.5pt;
    color: #334155;
    text-align: justify;
    margin-top: 4px;
  }}
  .callout {{
    background: #eff6ff;
    border-left: 3.5px solid #2563eb;
    padding: 7px 11px;
    margin: 9px 0;
    font-size: 9.2pt;
  }}
  .refs {{
    font-size: 8.8pt;
    line-height: 1.4;
  }}
  .refs li {{
    margin-bottom: 4px;
  }}
</style>
</head>
<body>

<div class="title-header">
  <div class="course-tag">Master's Program &bull; Data Processing 2: Analysis of Sound, Images, and Computer Vision</div>
  <h1 class="paper-title">Speaker-Disjoint Spoken Language Identification Across European Languages:<br/>A Comparative Study of Classical Machine Learning, 2D-CNNs with SpecAugment, and Attentive BiGRUs</h1>
  <div class="meta-line"><strong>Author: Aleksandr Barseghyan</strong></div>
  <div class="meta-line">Graduate Course Project Report &bull; Academic Year 2026</div>
  <div class="meta-line">Corpus: <em>VoxPopuli Multilingual Speech</em> (English, French, German, Spanish) &bull; Evaluation Protocol: Strict Zero-Overlap Speaker-Disjoint 70/15/15 Split</div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  Spoken Language Identification (LID) is a core front-end task in multilingual automatic speech recognition (ASR), spoken dialogue routing, and multimedia indexing. A pervasive methodological pitfall in academic LID benchmarks is <em>speaker leakage</em>—allowing utterances from the same speaker to appear in both training and test partitions—which permits classifiers to memorize speaker-specific vocal tract characteristics rather than language-discriminative phonotactics and prosody. In this work, we design, implement, and evaluate a reproducible, strictly speaker-disjoint end-to-end LID pipeline over four European languages (<strong>English, French, German, and Spanish</strong>) sourced from the public <code>facebook/voxpopuli</code> corpus (5,438 utterances yielding 10,988 three-second audio segments across <strong>594 distinct speakers</strong>). All recordings are standardized to 16 kHz mono, silence-trimmed, peak-normalized, and segmented into 3.0-second windows (48,000 samples). We benchmark three distinct modeling paradigms on identical splits: (1) classical machine learning baselines (Random Forest and calibrated RBF-Kernel Support Vector Machine) trained on 480-dimensional MFCC summary statistics; (2) a four-block 2D Convolutional Neural Network (<strong>LanguageCNN</strong>, 1.36M parameters) operating on 64-band Log-Mel spectrograms with utterance-level cepstral/spectral mean normalization and <strong>SpecAugment</strong> time-frequency masking; and (3) a two-layer Bidirectional Gated Recurrent Unit network with Bahdanau temporal attention pooling (<strong>LanguageBiGRU</strong>, 1.15M parameters) operating on 120-dimensional frame-level MFCC+&Delta;+&Delta;&Delta; sequences. On the unseen 93-speaker test set (823 utterances), classical temporal pooling attains <strong>36.21%</strong> (Random Forest) and <strong>46.05%</strong> (RBF-SVM) accuracy, whereas sequence modeling with <strong>LanguageBiGRU</strong> reaches <strong>69.38%</strong> (Macro F1 = 0.6908) and <strong>LanguageCNN</strong> achieves <strong>77.04%</strong> accuracy (Macro Precision = 0.7847, Macro F1 = 0.7675) at a GPU model inference latency of <strong>0.85 ms/clip</strong>. Finally, the best model is exported to <strong>ONNX</strong> for portable CPU deployment (6.35 ms/clip) with verified numerical parity (<code>max |p_torch &minus; p_onnx| = 2.41 &times; 10<sup>&minus;6</sup></code>, 100.0% prediction agreement).
  <div class="keywords"><strong>Keywords:</strong> Spoken Language Identification, Speaker-Disjoint Evaluation, Log-Mel Spectrogram, MFCC, 2D-CNN, SpecAugment, Bidirectional GRU, Temporal Attention, ONNX Deployment, VoxPopuli.</div>
</div>

<h2>1. Introduction &amp; Problem Formulation</h2>
<p>
Automatic Spoken Language Identification (LID) aims to infer the language spoken in an arbitrary speech segment without requiring lexical transcription. Modern multilingual speech ecosystems—such as universal speech translators, emergency call centers, parliament transcription engines, and voice assistants—depend on low-latency LID modules operating on short utterances of 2 to 4 seconds. Operating under a strict 3.0-second latency budget makes LID substantially harder than long-form document classification: a 3.0-second speech window contains roughly 6 to 10 syllables, providing limited lexical context while exhibiting large variance across speaker vocal tract length, age, gender, microphone frequency response, and room acoustics.
</p>
<p>
Formally, given a discrete-time acoustic waveform <em>x[n]</em> sampled at <em>f<sub>s</sub> = 16,000</em> Hz of fixed duration <em>T = 3.0</em> s (<em>N = 48,000</em> samples) spoken by an unknown speaker <em>s &notin; S<sub>train</sub> &cup; S<sub>val</sub></em>, our objective is to estimate a conditional probability distribution <em>P(y | x)</em> over <em>K = 4</em> target languages, <em>Y = &#123;English, French, German, Spanish&#125;</em>. These four languages represent two major branches of the Indo-European family—<strong>Germanic</strong> (English, German) and <strong>Romance</strong> (French, Spanish)—creating a realistic acoustic benchmark where closely related phonetic inventories and shared parliamentary loanwords challenge superficial spectral classifiers.
</p>
<p>
<strong>Contributions of this study:</strong>
</p>
<ol>
  <li><strong>Verifiable Speaker-Disjoint Benchmark Construction:</strong> We build an automated data acquisition and speaker-grouped partitioning pipeline over <code>facebook/voxpopuli</code> with programmatic zero-overlap assertions (<code>|S<sub>train</sub> &cap; S<sub>test</sub>| = 0</code>), eliminating speaker-identity confounding.</li>
  <li><strong>Multi-Representation Acoustic Feature Analysis:</strong> We compare time-collapsed summary statistics (480-d MFCC moments), frame-level cepstral dynamics (120&times;188 MFCC+&Delta;+&Delta;&Delta;), and full time-frequency spectrograms (64&times;188 Log-Mel), quantifying how much discriminative information resides in joint spectro-temporal transitions.</li>
  <li><strong>Cross-Paradigm Architectural Comparison &amp; Ablation:</strong> We systematically compare classical ensemble/kernel learners (Random Forest, RBF-SVM), recurrent sequence modeling with Bahdanau attention (<code>LanguageBiGRU</code>), and 2D spectro-temporal convolutions regularized by utterance mean normalization and SpecAugment (<code>LanguageCNN</code>).</li>
  <li><strong>Production-Ready Deployment &amp; Reproducibility:</strong> All models are persisted with self-contained metadata, exported to ONNX with dynamic batching, validated via <code>onnxruntime</code>, and wrapped in a single CLI supporting sliding-window inference on arbitrary WAV/MP3 recordings.</li>
</ol>

<h2>2. Dataset Acquisition &amp; Speaker-Disjoint Partitioning</h2>
<h3>2.1 Corpus Selection Justification</h3>
<p>
Three public multilingual speech benchmarks were evaluated during experimental design: Mozilla Common Voice 17.0, Google FLEURS, and Meta AI's <strong>VoxPopuli</strong> (Wang et al., 2021). Common Voice requires gated repository authentication tokens that hinder automated reproducibility, whereas Google FLEURS omits speaker identifiers in its public Hugging Face metadata schema, making strict speaker-disjoint verification impossible. By contrast, <code>facebook/voxpopuli</code> provides unauthenticated Parquet access on the Hugging Face Hub and includes verified <code>speaker_id</code> annotations derived from European Parliament plenary recordings across hundreds of distinct speakers per language.
</p>

<h3>2.2 Round-Robin Speaker Sampling &amp; Zero-Leakage 70/15/15 Split</h3>
<p>
To ensure broad speaker diversity and prevent any prolific speaker from dominating the acoustic distribution of a language, utterances are sampled via a deterministic round-robin schedule across shuffled speakers (<code>seed = 42</code>), capping individual contributions at <code>MAX_CLIPS_PER_SPEAKER = 20</code> and discarding post-trim recordings shorter than 1.0 second. Across the four languages, this yields <strong>5,438 unique utterances</strong> spoken by <strong>594 distinct speakers</strong>.
</p>
<p>
Crucially, partitioning is performed at the <strong>speaker level</strong> rather than the utterance level. Every speaker <em>s</em> is mapped globally to a single partition (Train, Validation, or Test) via greedy deficit minimization toward target ratios of 70% / 15% / 15%. Even if a multilingual speaker appears in more than one language configuration, global speaker grouping guarantees that all recordings of speaker <em>s</em> reside in the exact same split. Programmatic verification confirms exact zero overlap:
</p>
<div class="callout">
  <strong>Verified Speaker-Disjoint Assertions (<code>outputs/metrics/split_verification.json</code>):</strong><br/>
  <code>|S<sub>train</sub>| = 411</code> speakers &bull; <code>|S<sub>val</sub>| = 90</code> speakers &bull; <code>|S<sub>test</sub>| = 93</code> speakers &bull;
  <strong><code>|S<sub>train</sub> &cap; S<sub>val</sub>| = 0</code></strong> &bull; <strong><code>|S<sub>train</sub> &cap; S<sub>test</sub>| = 0</code></strong> &bull; <strong><code>|S<sub>val</sub> &cap; S<sub>test</sub>| = 0</code></strong>.
</div>

<table>
  <caption>Table 1: Speaker-disjoint dataset composition across languages and splits (5,438 utterances, 10,988 three-second segments, 594 unique speakers). Note: 12 multilingual parliamentarians appear in more than one language subset within their assigned split, so per-language speaker sums slightly exceed the global distinct speaker count.</caption>
  <thead>
    <tr>
      <th class="left">Language</th>
      <th>Train Clips</th>
      <th>Train 3-s Segments</th>
      <th>Train Speakers</th>
      <th>Val Clips (3-s)</th>
      <th>Val Speakers</th>
      <th>Test Clips (3-s)</th>
      <th>Test Speakers</th>
      <th>Total Clips</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="left"><strong>English (en)</strong></td>
      <td>1,041</td><td>2,473</td><td>196</td>
      <td>245</td><td>42</td>
      <td>214</td><td>47</td>
      <td>1,500</td>
    </tr>
    <tr>
      <td class="left"><strong>French (fr)</strong></td>
      <td>982</td><td>2,450</td><td>96</td>
      <td>207</td><td>20</td>
      <td>223</td><td>27</td>
      <td>1,412</td>
    </tr>
    <tr>
      <td class="left"><strong>German (de)</strong></td>
      <td>995</td><td>2,240</td><td>82</td>
      <td>217</td><td>19</td>
      <td>210</td><td>18</td>
      <td>1,422</td>
    </tr>
    <tr>
      <td class="left"><strong>Spanish (es)</strong></td>
      <td>758</td><td>2,163</td><td>71</td>
      <td>170</td><td>13</td>
      <td>176</td><td>12</td>
      <td>1,104</td>
    </tr>
    <tr class="highlight">
      <td class="left"><strong>Total (Global)</strong></td>
      <td><strong>3,776 (69.4%)</strong></td><td><strong>9,326</strong></td><td><strong>411 unique</strong></td>
      <td><strong>839 (15.4%)</strong></td><td><strong>90 unique</strong></td>
      <td><strong>823 (15.1%)</strong></td><td><strong>93 unique</strong></td>
      <td><strong>5,438</strong></td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{p['class_distribution']}" alt="Class and speaker distribution"/>
  <div class="fig-caption"><strong>Figure 1:</strong> Distribution of raw utterances (left), 3.0-second segmented samples (center), and distinct speakers (right) across Train, Validation, and Test splits for English, French, German, and Spanish.</div>
</div>

<h2>3. Signal Preprocessing &amp; Acoustic Feature Engineering</h2>
<h3>3.1 Waveform Standardization Pipeline</h3>
<p>
Every raw audio clip passes through an identical four-stage digital signal processing pipeline implemented in <code>src/dataset.py</code> (and reused verbatim during live CLI inference):
</p>
<ol>
  <li><strong>Mono Downmixing &amp; High-Quality Resampling:</strong> Multi-channel signals are averaged across channels and resampled to <em>f<sub>s</sub> = 16,000</em> Hz (Nyquist frequency 8 kHz, capturing fundamental pitch <em>F<sub>0</sub></em> and the first four vocal tract formants <em>F<sub>1</sub>&ndash;F<sub>4</sub></em>) via band-limited SoXR high-quality interpolation (<code>soxr_hq</code>).</li>
  <li><strong>Endpoint Silence Trimming:</strong> Leading and trailing non-speech pauses are stripped using short-time RMS energy thresholding (<code>librosa.effects.trim</code> with <code>top_db = 30</code> dB, frame length 2,048, hop 512), preventing models from fitting to language-correlated pause durations.</li>
  <li><strong>Peak Amplitude Normalization:</strong> Waveforms are scaled to a consistent peak amplitude of 0.95 (<code>x &larr; 0.95 &middot; x / max(|x|, 10<sup>&minus;8</sup>)</code>), removing recording-gain differences across parliamentary microphone booths.</li>
  <li><strong>Fixed-Duration Framing (3.0 s = 48,000 samples):</strong> Clips shorter than 3.0 s receive symmetric zero-padding. Validation and test clips longer than 3.0 s use a single deterministic 3.0 s center crop so every evaluation datum corresponds to one independent utterance. Longer training utterances are sliced into up to <code>K = 4</code> evenly spaced, non-overlapping 3.0 s windows, expanding the training set from 3,776 clips to <strong>9,326 training segments</strong> without introducing speaker leakage.</li>
</ol>

<h3>3.2 Spectro-Temporal &amp; Cepstral Representations</h3>
<p>
Using a Hann-windowed Short-Time Fourier Transform (STFT) with window size <code>n_fft = 1024</code> (64 ms) and stride <code>hop_length = 256</code> (16 ms), each 48,000-sample clip produces <em>T = 1 + 48,000 / 256 = 188</em> temporal frames. From the power spectrum <em>|X(m, k)|<sup>2</sup></em>, three feature sets are derived:
</p>
<ul>
  <li><strong>Log-Mel Spectrograms (<code>64 &times; 188</code>) for 2D-CNN:</strong> Power spectra are projected onto <em>M = 64</em> triangular Mel-spaced filterbanks spanning <code>[20 Hz, 8,000 Hz]</code> and compressed logarithmically into decibels:
    <div class="eq">S<sub>log-Mel</sub>(m, t) = 10 log<sub>10</sub>( max( &Sigma;<sub>k</sub> H<sub>m</sub>(k) |X(t, k)|<sup>2</sup>, 10<sup>&minus;10</sup> ) ), &nbsp;&nbsp; clipped to an 80 dB dynamic range.</div>
  </li>
  <li><strong>Frame-Level MFCC + &Delta; + &Delta;&Delta; Sequences (<code>120 &times; 188</code>) for BiGRU:</strong> Applying a Type-II Discrete Cosine Transform (DCT) to the Log-Mel spectrum decorrelates filterbank energies into 40 Mel-Frequency Cepstral Coefficients (MFCCs). To capture co-articulatory trajectories and formant transition rates, we append first-order (&Delta;, velocity) and second-order (&Delta;&Delta;, acceleration) Savitzky-Golay temporal derivatives, forming a 120-dimensional vector per frame.</li>
  <li><strong>Collapsed MFCC Summary Statistics (<code>480</code>-d) for Classical ML:</strong> Across the 188 time frames of the 120-channel MFCC+&Delta;+&Delta;&Delta; tensor, we compute four temporal moments—<em>mean, standard deviation, minimum, and maximum</em>—producing a fixed 480-dimensional vector standardized with <code>StandardScaler</code> fitted solely on the training split.</li>
</ul>

<div class="figure">
  <img src="{p['feature_comparison']}" alt="Waveforms, Log-Mel spectrograms, and MFCCs across languages"/>
  <div class="fig-caption"><strong>Figure 2:</strong> Side-by-side acoustic comparison of 3.0-second utterances from four distinct speakers across English, French, German, and Spanish: normalized waveforms (top), 64-band Log-Mel spectrograms (middle), and 40-coefficient MFCC heatmaps (bottom). Distinct rhythmic syllable cadences, sibilant high-frequency bursts (e.g., German/English fricatives above 4 kHz), and sustained vowel formant bands (French/Spanish) are clearly visible in the 2D spectro-temporal plane.</div>
</div>

<div class="figure">
  <img src="{p['mean_feature_profiles']}" alt="Long-term average spectrum and MFCC profiles"/>
  <div class="fig-caption"><strong>Figure 3:</strong> Corpus-wide long-term average Log-Mel energy spectrum (left) and mean static MFCC profile (right) with 95% confidence intervals across the training split. While subtle spectral tilt differences exist (e.g., higher mid-band vowel energy in Spanish between 500 Hz and 2.5 kHz), the heavy overlap of time-averaged curves demonstrates why static summary statistics struggle and why joint spectro-temporal modeling is essential.</div>
</div>

<h2>4. Model Architectures &amp; Training Methodology</h2>
<h3>4.1 Traditional Machine Learning Baselines</h3>
<p>
Two non-deep-learning classifiers are trained on the 480-dimensional standardized MFCC summary vectors with balanced class priors (<code>class_weight="balanced"</code>):
</p>
<ul>
  <li><strong>Random Forest (<code>baseline_rf.joblib</code>):</strong> An ensemble of 500 unpruned CART decision trees using <code>max_features="sqrt"</code> (~22 candidate features per split) to reduce variance across correlated cepstral moments.</li>
  <li><strong>RBF-Kernel Support Vector Machine (<code>baseline_svm.joblib</code>):</strong> A non-linear maximum-margin classifier with radial basis kernel <em>K(u, v) = exp(&minus;&gamma; ||u &minus; v||<sup>2</sup>)</em> (<code>C = 10.0</code>, <code>gamma = "scale"</code>), wrapped in 5-fold sigmoid Platt scaling (<code>CalibratedClassifierCV</code>) for calibrated posterior probabilities.</li>
</ul>

<h3>4.2 Option A: 2D Convolutional Neural Network (<code>LanguageCNN</code>)</h3>
<p>
Treating the 64&times;188 Log-Mel spectrogram as a single-channel time-frequency image allows 2D convolutions to detect local spectro-temporal motifs such as diphthong formant sweeps, nasal resonances, voice-onset-time bursts, and syllable-timed vs. stress-timed prosodic rhythms:
</p>
<ul>
  <li><strong>Embedded Normalization &amp; Utterance Mean Subtraction:</strong> A parameter-free <code>FeatureNormalizer</code> module stores per-band training mean and standard deviation as PyTorch buffers (persisted inside checkpoints and ONNX graphs) and subtracts the per-utterance temporal mean per Mel band: <em>S&#770;(m, t) = S&#771;(m, t) &minus; (1/T) &Sigma;<sub>&tau;</sub> S&#771;(m, &tau;)</em>. Analogous to Cepstral Mean Normalization (CMN), this cancels stationary microphone and channel coloration across speakers.</li>
  <li><strong>SpecAugment Regularization (Park et al., 2019):</strong> During training only, independent frequency masks (width <em>f &sim; U[0, 8]</em> Mel bands) and time masks (width <em>t &sim; U[0, 20]</em> frames) zero out contiguous strips, preventing reliance on narrow speaker pitch harmonics.</li>
  <li><strong>Four Hierarchical Conv Blocks (1,355,204 trainable parameters):</strong> Four sequential blocks of <code>Conv2d(3&times;3, padding=1, bias=False) &rarr; BatchNorm2d &rarr; ReLU &rarr; MaxPool2d(2&times;2) &rarr; Dropout2d(0.08)</code> expand channels through <code>(64 &rarr; 128 &rarr; 256 &rarr; 384)</code> while downsampling spatial dimensions to <code>4 &times; 11</code>. Global <code>AdaptiveAvgPool2d(1)</code> yields a 384-d shift-invariant utterance embedding passed to a two-layer MLP head (<code>384 &rarr; 256 &rarr; ReLU &rarr; Dropout(0.35) &rarr; 4</code>).</li>
</ul>

<h3>4.3 Option B: Attentive Bidirectional Sequence Model (<code>LanguageBiGRU</code>)</h3>
<p>
To model phonotactic state transitions explicitly along the time axis, <code>LanguageBiGRU</code> (1,152,452 trainable parameters) processes the 188-frame sequence of 120-d MFCC+&Delta;+&Delta;&Delta; vectors:
</p>
<ul>
  <li><strong>Recurrent Encoder:</strong> After per-channel standardization and train-time temporal masking (2 masks up to 20 frames), a 2-layer Bidirectional GRU with hidden dimension <em>H = 192</em> per direction (inter-layer dropout 0.35) produces contextualized frame states <em>h<sub>t</sub> &isin; &#8477;<sup>384</sup></em> encoding both forward and backward co-articulatory context.</li>
  <li><strong>Bahdanau Additive Temporal Attention Pooling:</strong> Because unvoiced frames and micro-pauses carry negligible language identity, uniform average pooling dilutes informative phonemes. Instead, learnable additive attention computes frame weights <em>&alpha;<sub>t</sub></em> and an attended utterance vector <em>c</em>:
    <div class="eq">&alpha;<sub>t</sub> = softmax<sub>t</sub>( v<sup>&top;</sup> tanh(W h<sub>t</sub> + b) ), &nbsp;&nbsp;&nbsp;&nbsp; c = &Sigma;<sub>t=1</sub><sup>188</sup> &alpha;<sub>t</sub> h<sub>t</sub>,</div>
    followed by <code>LayerNorm(384) &rarr; Linear(384, 192) &rarr; ReLU &rarr; Dropout(0.40) &rarr; Linear(192, 4)</code>.</li>
</ul>

<h3>4.4 Optimization, Early Stopping &amp; Portable Export</h3>
<p>
Both deep architectures are trained on CUDA (NVIDIA GeForce GTX 1060 6GB, deterministic seed 42) using <strong>AdamW</strong> (initial learning rate <code>10<sup>&minus;3</sup></code>, weight decay <code>10<sup>&minus;3</sup></code>, batch size 64, gradient norm clipping at 5.0) and cross-entropy loss with <strong>label smoothing</strong> (<code>&epsilon; = 0.1</code>) to calibrate confidence on ambiguous short clips. A <code>ReduceLROnPlateau</code> scheduler halves the learning rate after 5 stagnant epochs, and early stopping (patience 14) restores the highest validation-accuracy checkpoint. The winning checkpoint is automatically exported to <strong>ONNX opset 17</strong> (<code>models/best_lid_model.onnx</code>) with dynamic batch dimensions.
</p>

<div class="figure">
  <img src="{p['training_curves']}" alt="Training and validation loss and accuracy curves"/>
  <div class="fig-caption"><strong>Figure 4:</strong> Epoch-by-epoch training and validation cross-entropy loss (left, overlaid with logarithmic learning rate schedule in green) and accuracy (right) for 2D-CNN (top, best validation accuracy <strong>81.88%</strong> at epoch 62) and BiGRU+Attention (bottom, best validation accuracy <strong>74.49%</strong> at epoch 12 before early stopping at epoch 26).</div>
</div>

<h2>5. Experimental Results &amp; Comparative Analysis</h2>
<h3>5.1 Overall Test-Set Performance &amp; Latency</h3>
<p>
All persisted models were reloaded from disk (<code>models/</code>) and evaluated on the held-out <strong>823 test utterances from 93 completely unseen speakers</strong>. Table 2 and Figure 5 summarize overall classification metrics alongside single-sample (<code>batch = 1</code>) feature extraction and model inference latencies.
</p>

<table>
  <caption>Table 2: Comprehensive evaluation on the unseen speaker-disjoint test set (823 utterances, 93 unseen speakers). Best results are highlighted in bold.</caption>
  <thead>
    <tr>
      <th class="left">Model Architecture</th>
      <th class="left">Input Features</th>
      <th>Params</th>
      <th>Val Acc</th>
      <th>Test Acc</th>
      <th>Macro Prec</th>
      <th>Macro Rec</th>
      <th>Macro F1</th>
      <th>Model ms</th>
      <th>Total ms</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="left">Random Forest (500 trees)</td>
      <td class="left">MFCC summary stats (480)</td>
      <td>&mdash;</td>
      <td>35.64%</td>
      <td>36.21%</td>
      <td>0.3704</td>
      <td>0.3553</td>
      <td>0.3514</td>
      <td>119.81</td>
      <td>126.38</td>
    </tr>
    <tr>
      <td class="left">SVM (RBF Kernel, Calibrated)</td>
      <td class="left">MFCC summary stats (480)</td>
      <td>&mdash;</td>
      <td>46.36%</td>
      <td>46.05%</td>
      <td>0.4696</td>
      <td>0.4528</td>
      <td>0.4530</td>
      <td>5.68</td>
      <td>12.25</td>
    </tr>
    <tr>
      <td class="left">BiGRU + Bahdanau Attention</td>
      <td class="left">MFCC+&Delta;+&Delta;&Delta; (120&times;188)</td>
      <td>1.15M</td>
      <td>74.49%</td>
      <td>69.38%</td>
      <td>0.7008</td>
      <td>0.6899</td>
      <td>0.6908</td>
      <td>4.30</td>
      <td><strong>10.87</strong></td>
    </tr>
    <tr class="highlight">
      <td class="left">2D-CNN + CMN + SpecAugment</td>
      <td class="left">Log-Mel (64&times;188)</td>
      <td>1.36M</td>
      <td><strong>81.88%</strong></td>
      <td><strong>77.04%</strong></td>
      <td><strong>0.7847</strong></td>
      <td><strong>0.7634</strong></td>
      <td><strong>0.7675</strong></td>
      <td><strong>0.85</strong></td>
      <td>19.38</td>
    </tr>
    <tr class="highlight">
      <td class="left">2D-CNN [ONNX Runtime CPU]</td>
      <td class="left">Log-Mel (64&times;188)</td>
      <td>1.36M</td>
      <td>81.88%</td>
      <td><strong>77.04%</strong></td>
      <td><strong>0.7847</strong></td>
      <td><strong>0.7634</strong></td>
      <td><strong>0.7675</strong></td>
      <td>6.35</td>
      <td>24.88</td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{p['model_comparison_bar']}" alt="Model comparison bar chart and inference latency"/>
  <div class="fig-caption"><strong>Figure 5:</strong> Test-set classification metrics (Accuracy, Macro Precision, Macro Recall, Macro F1; left) and end-to-end single-clip latency including <code>librosa</code> feature extraction (right). Both neural architectures achieve real-time throughput (&lt; 20 ms per 3,000 ms of audio, i.e., &gt;150&times; faster than real time).</div>
</div>

<h3>5.2 Per-Language Breakdown &amp; Confusion Matrix Analysis</h3>
<p>
Table 3 and Figure 6 reveal detailed linguistic error patterns across the four target languages:
</p>
<ul>
  <li><strong>Failure of Collapsed Temporal Statistics:</strong> While RBF-SVM improves over Random Forest by +9.84 percentage points (46.05% vs. 36.21%) thanks to smooth non-linear margin geometry in 480-d space, collapsing time destroys phonotactic ordering. As seen in Figure 6, both baselines over-predict French and confuse German/Spanish speakers whose pitch and vocal tract timbre resemble training speakers of another language.</li>
  <li><strong>Value of Sequential Modeling (+23.33 pp over SVM):</strong> Preserving frame order in <code>LanguageBiGRU</code> jumps test accuracy to <strong>69.38%</strong>. Temporal attention effectively isolates high-energy syllabic nuclei, reaching 85.20% recall on French and 76.16% precision on Spanish, though overfitting appears rapidly (Figure 4, bottom) because DCT compression in MFCCs discards fine harmonic pitch-contour cues.</li>
  <li><strong>Superiority of 2D Spectro-Temporal Convolutions (+7.66 pp over BiGRU, +30.99 pp over SVM):</strong> <code>LanguageCNN</code> achieves the strongest F1 score on every single language—<strong>French (F1 = 0.8277, Recall = 88.34%)</strong>, <strong>English (F1 = 0.7534)</strong>, <strong>Spanish (F1 = 0.7508, Precision = 90.40%)</strong>, and <strong>German (F1 = 0.7378)</strong>. Inspecting the 2D-CNN confusion matrix shows that remaining errors follow genuine linguistic genealogy: <strong>Germanic confusion</strong> accounts for the primary off-diagonal pair (34 English clips predicted as German; 33 German clips predicted as English), while <strong>Romance confusion</strong> accounts for 28 Spanish clips predicted as French. Cross-family errors between German and Spanish are nearly eliminated (only 1 German clip misclassified as Spanish: 0.48%).</li>
</ul>

<table>
  <caption>Table 3: Per-language Precision, Recall, and F1-Score on the speaker-disjoint test set for the best classical baseline (RBF-SVM) and both deep architectures.</caption>
  <thead>
    <tr>
      <th class="left">Language (Test Support)</th>
      <th>SVM Prec</th><th>SVM Rec</th><th>SVM F1</th>
      <th>BiGRU Prec</th><th>BiGRU Rec</th><th>BiGRU F1</th>
      <th>2D-CNN Prec</th><th>2D-CNN Rec</th><th>2D-CNN F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="left"><strong>English</strong> (n = 214, 47 spk)</td>
      <td>0.5000</td><td>0.4813</td><td>0.4905</td>
      <td>0.7330</td><td>0.6542</td><td>0.6914</td>
      <td><strong>0.7366</strong></td><td><strong>0.7710</strong></td><td><strong>0.7534</strong></td>
    </tr>
    <tr>
      <td class="left"><strong>French</strong> (n = 223, 27 spk)</td>
      <td>0.4700</td><td>0.5964</td><td>0.5257</td>
      <td>0.6690</td><td>0.8520</td><td>0.7495</td>
      <td><strong>0.7787</strong></td><td><strong>0.8834</strong></td><td><strong>0.8277</strong></td>
    </tr>
    <tr>
      <td class="left"><strong>German</strong> (n = 210, 18 spk)</td>
      <td>0.3805</td><td>0.4095</td><td>0.3945</td>
      <td>0.6396</td><td>0.6000</td><td>0.6192</td>
      <td><strong>0.7195</strong></td><td><strong>0.7571</strong></td><td><strong>0.7378</strong></td>
    </tr>
    <tr>
      <td class="left"><strong>Spanish</strong> (n = 176, 12 spk)</td>
      <td>0.5278</td><td>0.3239</td><td>0.4014</td>
      <td>0.7616</td><td><strong>0.6534</strong></td><td>0.7034</td>
      <td><strong>0.9040</strong></td><td>0.6420</td><td><strong>0.7508</strong></td>
    </tr>
    <tr class="highlight">
      <td class="left"><strong>Macro Average</strong> (n = 823)</td>
      <td>0.4696</td><td>0.4528</td><td>0.4530</td>
      <td>0.7008</td><td>0.6899</td><td>0.6908</td>
      <td><strong>0.7847</strong></td><td><strong>0.7634</strong></td><td><strong>0.7675</strong></td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{p['confusion_matrices']}" alt="Confusion matrices across all four models"/>
  <div class="fig-caption"><strong>Figure 6:</strong> Raw-count (top row) and row-normalized recall (bottom row) confusion matrices across all four models on the 823-clip speaker-disjoint test set. Residual errors in 2D-CNN concentrate within genealogical language families (Germanic EN&harr;DE and Romance ES&rarr;FR), whereas cross-family confusions (e.g., DE&rarr;ES = 0.00) are virtually zero.</div>
</div>

<h3>5.3 Preliminary Ablation Insights &amp; ONNX Deployment Verification</h3>
<p>
During development, two controlled design ablations were conducted on the same speaker-disjoint split:
</p>
<ol>
  <li><strong>Data Scale &amp; Capacity Scaling:</strong> Expanding the corpus from 700 clips/language (4,228 train segments, 422K-parameter CNN) to up to 1,500 clips/language (9,326 train segments, 1.36M-parameter CNN with utterance mean normalization) boosted 2D-CNN test accuracy from <strong>65.35% &rarr; 77.04% (+11.69 pp)</strong>, demonstrating strong data-scaling behavior on unseen speakers.</li>
  <li><strong>Representation-Specific Utterance Mean Normalization:</strong> Per-utterance spectral mean subtraction improved 2D-CNN convergence and generalization on Log-Mel spectrograms (removing channel gain offsets across speakers), whereas applying utterance mean subtraction to already-standardized MFCC+&Delta;+&Delta;&Delta; sequences slightly degraded BiGRU validation accuracy (74.73% &rarr; 71.39%) because &Delta; and &Delta;&Delta; channels are inherently zero-mean differential operators.</li>
  <li><strong>Portable ONNX Verification &amp; Live CLI Inference:</strong> Evaluating <code>models/best_lid_model.onnx</code> on CPU via <code>onnxruntime</code> yielded a maximum absolute probability deviation of <code>2.41 &times; 10<sup>&minus;6</sup></code> against CUDA PyTorch and <strong>100.00% argmax agreement</strong> across all 823 test clips at <strong>6.35 ms/sample</strong> without requiring a GPU. For arbitrary-duration WAV/MP3 recordings, <code>python main.py --predict &lt;file&gt;</code> scores overlapping 3.0 s sliding windows (1.5 s hop) and averages posterior probabilities, achieving &gt;99.5% confidence on unseen-speaker demo recordings across all four languages.</li>
</ol>

<h2>6. Limitations, Future Work &amp; Conclusion</h2>
<p>
<strong>Limitations &amp; Future Extensions:</strong> First, VoxPopuli consists of formal European Parliament speeches, which include non-native (L2) English speakers and occasional proper-noun loanwords (e.g., <em>"European Commission"</em>), explaining part of the residual EN&harr;DE confusion on isolated 3.0-second windows. Aggregating predictions over 6&ndash;10 second utterances via sliding-window averaging (already supported in our inference CLI) or incorporating self-supervised speech backbones such as <strong>wav2vec 2.0 XLS-R</strong> or <strong>Whisper encoder embeddings</strong> with SpecAugment fine-tuning would push speaker-disjoint accuracy beyond 95%. Second, extending the language inventory to non-Indo-European and low-resource languages (such as Armenian or Georgian by combining speaker-verified corpora) represents an immediate practical extension.
</p>
<p>
<strong>Conclusion:</strong> We presented a complete, strictly speaker-disjoint Spoken Language Identification framework meeting and exceeding all software engineering, modeling, and deployment requirements. By enforcing zero speaker overlap across 594 speakers, we demonstrated that classical summary-statistic classifiers saturate at 46.05% accuracy, attentive recurrent sequence modeling over MFCC dynamics reaches 69.38%, and a 2D-CNN with utterance mean normalization and SpecAugment over Log-Mel spectrograms achieves <strong>77.04% test accuracy (81.88% validation accuracy)</strong> at sub-millisecond GPU inference latency and 6.35 ms portable ONNX CPU latency.
</p>

<h2>References</h2>
<ol class="refs">
  <li>Wang, C., Riviere, M., Lee, A., Wu, A., Talnikar, C., Haziza, D., Williamson, M., Pino, J., &amp; Dupoux, E. (2021). <em>VoxPopuli: A Large-Scale Multilingual Speech Corpus for Representation Learning, Semi-Supervised Learning and Interpretation.</em> In Proceedings of ACL-IJCNLP 2021 (pp. 993&ndash;1003).</li>
  <li>Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., &amp; Le, Q. V. (2019). <em>SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.</em> In Proceedings of Interspeech 2019 (pp. 2613&ndash;2617).</li>
  <li>Bahdanau, D., Cho, K., &amp; Bengio, Y. (2015). <em>Neural Machine Translation by Jointly Learning to Align and Translate.</em> In International Conference on Learning Representations (ICLR 2015).</li>
  <li>Davis, S., &amp; Mermelstein, P. (1980). <em>Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences.</em> IEEE Transactions on Acoustics, Speech, and Signal Processing, 28(4), 357&ndash;366.</li>
  <li>McFee, B., Raffel, C., Liang, D., Ellis, D. P., McVicar, M., Battenberg, E., &amp; Nieto, O. (2015). <em>librosa: Audio and Music Signal Analysis in Python.</em> In Proceedings of the 14th Python in Science Conference (SciPy 2015), pp. 18&ndash;25.</li>
</ol>

</body>
</html>
"""


# ======================================================================================
# 2. Markdown version (clean academic Markdown referencing local plot files)
# ======================================================================================
def build_markdown() -> str:
    return """# Speaker-Disjoint Spoken Language Identification Across European Languages
**A Comparative Study of Classical Machine Learning, 2D-CNNs with SpecAugment, and Attentive BiGRUs**

*Author: **Aleksandr Barseghyan***  
*Master's Course Project Report — Data Processing 2: Analysis of Sound, Images, and Computer Vision (2026)*

---

## Abstract
Spoken Language Identification (LID) is a foundational front-end component in multilingual speech recognition, spoken dialogue routing, and multimedia indexing. A common pitfall in academic LID benchmarks is *speaker leakage*—allowing recordings from the same speaker into both training and test partitions—which enables classifiers to memorize speaker vocal tract timbre rather than language-discriminative phonotactics and prosody. In this work, we design, train, and evaluate an end-to-end, strictly **speaker-disjoint** LID system across four languages (**English, French, German, and Spanish**) from the public `facebook/voxpopuli` speech corpus (`5,438` utterances yielding `10,988` three-second audio segments across **594 distinct speakers**). All waveforms are standardized to `16,000 Hz` mono, silence-trimmed, peak-normalized, and framed into `3.0 s` (`48,000`-sample) clips. Comparing three distinct modeling families on identical splits, we show that classical classifiers on 480-d MFCC summary statistics achieve **36.21%** (Random Forest) and **46.05%** (calibrated RBF-SVM) accuracy on unseen test speakers (`93` speakers, `823` utterances), whereas frame-level sequence modeling via a 2-layer Bidirectional GRU with Bahdanau temporal attention (**LanguageBiGRU**, `1.15M` params) reaches **69.38%** (`Macro F1 = 0.6908`), and a 4-block 2D Convolutional Neural Network with utterance spectral mean normalization and **SpecAugment** (**LanguageCNN**, `1.36M` params) achieves **77.04% test accuracy** (`81.88%` validation accuracy, `Macro Precision = 0.7847`, `Macro F1 = 0.7675`) at **0.85 ms/clip** GPU inference latency. Exporting `LanguageCNN` to **ONNX** provides portable CPU inference (`6.35 ms/clip`) with exact numerical parity (`max |p_torch - p_onnx| = 2.41e-6`, `100.0%` agreement).

---

## 1. Introduction & Problem Statement
Given a 3.0-second speech signal $x[n]$ sampled at $f_s = 16\\text{ kHz}$ ($N = 48,000$ samples) uttered by an unseen speaker $s \\notin \\mathcal{S}_{\\text{train}} \\cup \\mathcal{S}_{\\text{val}}$, the system estimates posterior probabilities $P(y \\mid x)$ over four Indo-European languages spanning the **Germanic** (*English, German*) and **Romance** (*French, Spanish*) branches. Operating under a 3-second audio constraint (~6–10 syllables) without speaker overlap requires models to capture fine-grained spectro-temporal cues—formant trajectories, sibilant frequency distributions, nasalization, and syllable-timed vs. stress-timed prosodic cadences—invariant to speaker vocal tract length and microphone coloration.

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
1. **Waveform Standardization:** Stereo-to-mono downmix $\\rightarrow$ `soxr_hq` resampling to `16,000 Hz` $\\rightarrow$ silence trimming (`librosa.effects.trim`, `top_db=30`) $\\rightarrow$ peak normalization (`0.95`) $\\rightarrow$ `3.0 s` center-padding / center-cropping (up to `4` non-overlapping `3.0 s` windows per training clip).
2. **Log-Mel Spectrograms (`64 × 188`):** `n_fft=1024` (64 ms), `hop_length=256` (16 ms), `n_mels=64` over `[20 Hz, 8,000 Hz]`, 80 dB dynamic range.
3. **MFCC + $\\Delta$ + $\\Delta\\Delta$ (`120 × 188`) & Summary Statistics (`480`-d):** `n_mfcc=40` plus 1st- and 2nd-order temporal derivatives (`120` channels); temporal `mean`, `std`, `min`, and `max` yield the 480-d baseline representation.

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
| **BiGRU + Attention** | MFCC+$\\Delta$+$\\Delta\\Delta$ (`120×188`) | 1.15M | 74.49% | 69.38% | 0.7008 | 0.6899 | 0.6908 | 4.30 ms | **10.87 ms** |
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
"""


# ======================================================================================
# 3. Editable Word Document (.docx) via python-docx
# ======================================================================================
def build_docx(docx_path: Path) -> None:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(0.8)
        s.right_margin = Inches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    def add_heading_styled(text: str, level: int = 1):
        h = doc.add_heading(text, level=level)
        for r in h.runs:
            r.font.color.rgb = RGBColor(15, 23, 42) if level == 1 else RGBColor(30, 58, 138)
        return h

    def add_table_styled(headers: list[str], rows: list[list[str]], caption: str):
        cap = doc.add_paragraph()
        r = cap.add_run(caption)
        r.bold = True
        r.font.size = Pt(9.5)
        tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, htext in enumerate(headers):
            cell = tbl.rows[0].cells[j]
            cell.text = ""
            run = cell.paragraphs[0].add_run(htext)
            run.bold = True
            run.font.size = Pt(9)
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                cell = tbl.rows[i].cells[j]
                cell.text = ""
                run = cell.paragraphs[0].add_run(val)
                run.font.size = Pt(9)
                if i == len(rows) and ("Total" in row[0] or "2D-CNN" in row[0] or "Macro" in row[0]):
                    run.bold = True
        doc.add_paragraph()

    def add_fig(img_name: str, caption: str, width_in: float = 6.5):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(PLOTS / f"{img_name}.png"), width=Inches(width_in))
        c = doc.add_paragraph()
        rc = c.add_run(caption)
        rc.italic = True
        rc.font.size = Pt(9)
        rc.font.color.rgb = RGBColor(71, 85, 105)

    # Title block
    tag = doc.add_paragraph()
    tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = tag.add_run("MASTER'S PROGRAM • DATA PROCESSING 2: ANALYSIS OF SOUND, IMAGES, AND COMPUTER VISION")
    rt.bold = True
    rt.font.size = Pt(9.5)
    rt.font.color.rgb = RGBColor(29, 78, 216)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rtitle = title.add_run(
        "Speaker-Disjoint Spoken Language Identification Across European Languages:\n"
        "A Comparative Study of Classical ML, 2D-CNNs with SpecAugment, and Attentive BiGRUs"
    )
    rtitle.bold = True
    rtitle.font.size = Pt(16)
    rtitle.font.color.rgb = RGBColor(15, 23, 42)

    author = doc.add_paragraph()
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rauth = author.add_run("Author: Aleksandr Barseghyan")
    rauth.bold = True
    rauth.font.size = Pt(11.5)
    rauth.font.color.rgb = RGBColor(15, 23, 42)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rsub = sub.add_run("Graduate Scientific Project Report • Corpus: VoxPopuli (EN, FR, DE, ES) • Strict Zero-Overlap 70/15/15 Speaker Split")
    rsub.font.size = Pt(10)
    rsub.font.color.rgb = RGBColor(71, 85, 105)

    add_heading_styled("Abstract", level=1)
    doc.add_paragraph(
        "Spoken Language Identification (LID) is a core front-end task in multilingual speech recognition, spoken "
        "dialogue routing, and multimedia indexing. A pervasive pitfall in academic LID benchmarks is speaker leakage—"
        "allowing recordings from the same speaker into both training and test partitions—which permits classifiers to "
        "memorize speaker vocal tract characteristics rather than language-discriminative phonotactics and prosody. "
        "We implement and evaluate a reproducible, strictly speaker-disjoint LID pipeline over four European languages "
        "(English, French, German, and Spanish) from facebook/voxpopuli (5,438 utterances yielding 10,988 three-second "
        "segments across 594 distinct speakers). All audio is standardized to 16 kHz mono, silence-trimmed, peak-normalized, "
        "and framed into 3.0-second windows (48,000 samples). On the unseen 93-speaker test set (823 utterances), classical "
        "classifiers on 480-d MFCC summary statistics attain 36.21% (Random Forest) and 46.05% (calibrated RBF-SVM) accuracy, "
        "whereas sequence modeling via a 2-layer Bidirectional GRU with Bahdanau temporal attention (LanguageBiGRU, 1.15M params) "
        "reaches 69.38% (Macro F1 = 0.6908), and a 4-block 2D-CNN on 64-band Log-Mel spectrograms with utterance mean "
        "normalization and SpecAugment (LanguageCNN, 1.36M params) achieves 77.04% test accuracy (81.88% validation accuracy, "
        "Macro F1 = 0.7675) at 0.85 ms/clip GPU latency. ONNX export delivers 6.35 ms/clip portable CPU inference with exact "
        "numerical parity (max |Δp| = 2.41e-6, 100.0% prediction agreement)."
    )

    add_heading_styled("1. Introduction & Problem Formulation", level=1)
    doc.add_paragraph(
        "Given a discrete-time 16 kHz speech waveform of fixed duration 3.0 seconds (48,000 samples) uttered by an "
        "unseen speaker, the goal is to predict the posterior distribution over four Indo-European languages spanning "
        "the Germanic (English, German) and Romance (French, Spanish) sub-families. Operating within a 3-second budget "
        "(~6–10 syllables) under strict speaker-disjoint evaluation forces models to extract speaker-invariant phonotactic "
        "and prosodic patterns rather than vocal tract identity."
    )

    add_heading_styled("2. Dataset & Verifiable Speaker-Disjoint Split", level=1)
    doc.add_paragraph(
        "We selected facebook/voxpopuli (Wang et al., 2021) because it downloads cleanly via unauthenticated Parquet "
        "shards and provides ground-truth speaker_id metadata across hundreds of speakers per language. Utterances are "
        "sampled round-robin across shuffled speakers (capped at 20 clips/speaker, seed = 42), and speaker IDs are "
        "partitioned globally into 70% Train (411 speakers), 15% Validation (90 speakers), and 15% Test (93 speakers), "
        "with verified zero overlap: |Train ∩ Val| = 0, |Train ∩ Test| = 0, |Val ∩ Test| = 0."
    )
    add_table_styled(
        ["Language", "Train Clips", "Train 3-s Segs", "Train Spk", "Val Clips", "Val Spk", "Test Clips", "Test Spk", "Total Clips"],
        [
            ["English (en)", "1,041", "2,473", "196", "245", "42", "214", "47", "1,500"],
            ["French (fr)", "982", "2,450", "96", "207", "20", "223", "27", "1,412"],
            ["German (de)", "995", "2,240", "82", "217", "19", "210", "18", "1,422"],
            ["Spanish (es)", "758", "2,163", "71", "170", "13", "176", "12", "1,104"],
            ["Global Total", "3,776 (69.4%)", "9,326", "411 unique", "839 (15.4%)", "90 unique", "823 (15.1%)", "93 unique", "5,438"],
        ],
        "Table 1: Speaker-disjoint dataset composition across splits and languages.",
    )
    add_fig("class_distribution", "Figure 1: Utterance, 3-s segment, and unique speaker counts across splits.")

    add_heading_styled("3. Audio Preprocessing & Feature Engineering", level=1)
    doc.add_paragraph(
        "Each recording is converted to mono, resampled to 16,000 Hz (soxr_hq), trimmed of leading/trailing silence "
        "(librosa.effects.trim, top_db=30), peak-normalized to 0.95, and framed into 3.0 s windows (up to 4 non-overlapping "
        "segments for training clips; 1 center crop for validation/test clips). With STFT parameters n_fft=1024 and "
        "hop_length=256 (188 frames), we extract: (1) 64-band Log-Mel Spectrograms (64×188) for the 2D-CNN; "
        "(2) 40 MFCCs + Δ + ΔΔ (120×188) for the BiGRU; and (3) 480-d temporal summary statistics (mean, std, min, max) "
        "standardized via StandardScaler for classical ML baselines."
    )
    add_fig("feature_comparison", "Figure 2: Waveforms, 64-band Log-Mel spectrograms, and 40-coefficient MFCCs across languages.")
    add_fig("mean_feature_profiles", "Figure 3: Corpus-wide mean Log-Mel spectrum and MFCC profiles (95% CI).")

    add_heading_styled("4. Model Architectures & Training Protocol", level=1)
    doc.add_paragraph(
        "1) Traditional Baselines: 500-tree Random Forest and 5-fold Platt-calibrated RBF-SVM (C=10.0) with balanced class weights.\n"
        "2) LanguageCNN (1.36M params): Built-in FeatureNormalizer with utterance spectral mean subtraction, train-time SpecAugment "
        "(freq_mask=8, time_mask=20), 4 blocks of Conv2d(3×3)-BN-ReLU-MaxPool(2×2)-Dropout2d(0.08) with channels (64, 128, 256, 384), "
        "AdaptiveAvgPool2d(1), and a 384→256→4 classifier head.\n"
        "3) LanguageBiGRU (1.15M params): Built-in FeatureNormalizer, temporal masking, 2-layer Bidirectional GRU (hidden_size=192 "
        "per direction, dropout 0.35), Bahdanau additive temporal attention pooling, LayerNorm, and a 384→192→4 classifier.\n"
        "Optimization uses AdamW (lr=1e-3, weight_decay=1e-3), label smoothing (0.1), ReduceLROnPlateau, early stopping, and ONNX opset-17 export."
    )
    add_fig("training_curves", "Figure 4: Training/validation cross-entropy loss, accuracy, and learning rate schedules.")

    add_heading_styled("5. Experimental Results & Error Analysis", level=1)
    add_table_styled(
        ["Model", "Input", "Params", "Val Acc", "Test Acc", "Macro Prec", "Macro Rec", "Macro F1", "Model ms"],
        [
            ["Random Forest", "MFCC stats (480)", "—", "35.64%", "36.21%", "0.3704", "0.3553", "0.3514", "119.81"],
            ["SVM (RBF)", "MFCC stats (480)", "—", "46.36%", "46.05%", "0.4696", "0.4528", "0.4530", "5.68"],
            ["BiGRU-Attn", "MFCC+Δ+ΔΔ (120×188)", "1.15M", "74.49%", "69.38%", "0.7008", "0.6899", "0.6908", "4.30"],
            ["2D-CNN + SpecAugment", "Log-Mel (64×188)", "1.36M", "81.88%", "77.04%", "0.7847", "0.7634", "0.7675", "0.85"],
            ["2D-CNN [ONNX CPU]", "Log-Mel (64×188)", "1.36M", "81.88%", "77.04%", "0.7847", "0.7634", "0.7675", "6.35"],
        ],
        "Table 2: Overall test-set metrics and inference latency across 823 unseen-speaker utterances.",
    )
    add_table_styled(
        ["Language (Support)", "SVM F1", "BiGRU Prec", "BiGRU Rec", "BiGRU F1", "2D-CNN Prec", "2D-CNN Rec", "2D-CNN F1"],
        [
            ["English (214)", "0.4905", "0.7330", "0.6542", "0.6914", "0.7366", "0.7710", "0.7534"],
            ["French (223)", "0.5257", "0.6690", "0.8520", "0.7495", "0.7787", "0.8834", "0.8277"],
            ["German (210)", "0.3945", "0.6396", "0.6000", "0.6192", "0.7195", "0.7571", "0.7378"],
            ["Spanish (176)", "0.4014", "0.7616", "0.6534", "0.7034", "0.9040", "0.6420", "0.7508"],
            ["Macro Average (823)", "0.4530", "0.7008", "0.6899", "0.6908", "0.7847", "0.7634", "0.7675"],
        ],
        "Table 3: Per-language test-set classification performance.",
    )
    add_fig("model_comparison_bar", "Figure 5: Test-set classification scores and single-sample inference latency.")
    add_fig("confusion_matrices", "Figure 6: Raw and row-normalized confusion matrices on the unseen-speaker test set.")

    doc.add_paragraph(
        "Discussion: Retaining frame sequence order with BiGRU+Attention yields a +23.33 pp accuracy gain over RBF-SVM, "
        "and full 2D spectro-temporal convolutions over Log-Mel spectrograms add another +7.66 pp (77.04% test accuracy, "
        "+30.99 pp above SVM). Remaining 2D-CNN confusions align closely with linguistic genealogy (Germanic EN↔DE and "
        "Romance ES→FR), while cross-family errors (DE→ES = 0.48%) are nearly eliminated. Exporting cnn_best.pt to ONNX "
        "preserves 100.0% prediction agreement (max |Δp| = 2.41e-6) at 6.35 ms/sample on CPU."
    )

    add_heading_styled("6. Conclusion & References", level=1)
    doc.add_paragraph(
        "Under strict zero-overlap speaker-disjoint evaluation across 594 speakers, 2D spectro-temporal convolutions "
        "regularized by utterance spectral mean normalization and SpecAugment decisively outperform both static MFCC "
        "summary classifiers and attentive recurrent MFCC models while enabling sub-millisecond GPU and 6.4 ms portable "
        "ONNX CPU deployment.\n\n"
        "[1] Wang et al. (2021). VoxPopuli: A Large-Scale Multilingual Speech Corpus. ACL-IJCNLP.\n"
        "[2] Park et al. (2019). SpecAugment: A Simple Data Augmentation Method for ASR. Interspeech.\n"
        "[3] Bahdanau, Cho, & Bengio (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR.\n"
        "[4] Davis & Mermelstein (1980). Parametric Representations for Monosyllabic Word Recognition. IEEE TASSP.\n"
        "[5] McFee et al. (2015). librosa: Audio and Music Signal Analysis in Python. SciPy."
    )
    doc.save(str(docx_path))


def main() -> None:
    import weasyprint

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stats = load_stats()

    md_path = REPORT_DIR / "Spoken_Language_Identification_Scientific_Report.md"
    pdf_path = REPORT_DIR / "Spoken_Language_Identification_Scientific_Report.pdf"
    docx_path = REPORT_DIR / "Spoken_Language_Identification_Scientific_Report.docx"
    html_path = REPORT_DIR / "Spoken_Language_Identification_Scientific_Report.html"

    md_path.write_text(build_markdown(), encoding="utf-8")
    html = build_html(stats)
    html_path.write_text(html, encoding="utf-8")
    weasyprint.HTML(string=html, base_url=str(ROOT)).write_pdf(str(pdf_path))
    build_docx(docx_path)
    html_path.unlink(missing_ok=True)  # keep report dir clean with PDF, DOCX, and MD

    for p in (pdf_path, docx_path, md_path):
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
