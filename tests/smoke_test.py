"""Fast synthetic end-to-end check (no download, ~1 min on CPU).

Generates tone/noise "languages" with fake speakers and pushes them through every stage:
preprocessing -> speaker-disjoint split -> features -> plots -> baselines -> CNN/BiGRU
training with checkpointing -> reload -> ONNX export + onnxruntime -> file inference.
All artefacts are written to a temporary directory, so real results are never touched.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src import config as C

log = logging.getLogger("smoke")


def _synthetic_clips(n_per_lang: int = 24, n_speakers: int = 8) -> pd.DataFrame:
    from src.dataset import preprocess_waveform

    rng = np.random.default_rng(C.SEED)
    rows = []
    for lang, label in C.LABEL2ID.items():
        base = 200 + 150 * label
        for i in range(n_per_lang):
            sr = 22_050 if i % 2 else 16_000           # exercise the resampler
            dur = rng.uniform(1.5, 7.0)
            t = np.arange(int(dur * sr)) / sr
            y = 0.3 * np.sin(2 * np.pi * (base + 10 * (i % n_speakers)) * t)
            y += 0.05 * rng.standard_normal(len(t))
            y = np.concatenate([np.zeros(sr // 3), y, np.zeros(sr // 4)])  # silence to trim
            if i % 3 == 0:
                y = np.stack([y, y], axis=1)               # stereo -> mono path
            wav = preprocess_waveform(y, sr)
            rows.append(dict(clip_id=f"{lang}_{i}", language=lang, label=label,
                             speaker_id=f"spk_{lang}_{i % n_speakers}", gender="na",
                             orig_duration=dur, trimmed_duration=len(wav) / C.SAMPLE_RATE,
                             wave=wav))
    return pd.DataFrame(rows)


def run_smoke_test() -> None:
    from src.dataset import build_segments, speaker_disjoint_split, verify_speaker_disjoint
    from src.evaluate import predict_file, torch_predict_proba
    from src.features import extract_features, make_exploratory_plots
    from src.models import LanguageBiGRU, LanguageCNN
    from src.train import (export_portable, load_checkpoint, plot_training_curves, split_arrays,
                           train_baselines, train_deep_model)

    C.set_seed(C.SEED)
    device = C.get_device()
    tmp = Path(tempfile.mkdtemp(prefix="lid_smoke_"))
    C.PLOTS_DIR = tmp / "plots"
    C.PLOTS_DIR.mkdir()
    log.info("Smoke test on %s, artefacts in %s", device, tmp)

    # 1. data + split
    clips = _synthetic_clips()
    clips["split"] = speaker_disjoint_split(clips)
    waves, meta = build_segments(clips)
    verify_speaker_disjoint(meta)
    assert waves.shape[1] == C.NUM_SAMPLES == 48_000, waves.shape

    # 2. features
    feats = extract_features(waves, n_jobs=2)
    assert feats["logmel"].shape[1:] == (C.N_MELS, C.N_FRAMES), feats["logmel"].shape
    assert feats["mfcc"].shape[1:] == (C.MFCC_FEATURE_DIM, C.N_FRAMES), feats["mfcc"].shape
    assert feats["mfcc_stats"].shape[1] == 4 * C.MFCC_FEATURE_DIM
    make_exploratory_plots(waves, feats, meta)

    # 3. raw model shapes (incl. SpecAugment in train mode)
    for model, x in ((LanguageCNN(), torch.randn(3, C.N_MELS, C.N_FRAMES)),
                     (LanguageBiGRU(), torch.randn(3, C.MFCC_FEATURE_DIM, C.N_FRAMES))):
        model.train()
        out = model(x)
        out.sum().backward()
        assert out.shape == (3, C.NUM_CLASSES), out.shape

    # 4. training + persistence
    data = split_arrays(feats, meta)
    train_baselines(data, save=True, models_dir=tmp)
    histories = {}
    for name in ("cnn", "bigru"):
        ckpt_path = tmp / f"{name}_best.pt"
        _, hist, _ = train_deep_model(name, data, epochs=2, ckpt_path=ckpt_path, device=device,
                                      batch_size=16)
        histories[name] = hist
        model, ckpt = load_checkpoint(ckpt_path, device)
        for key in ("model_state_dict", "optimizer_state_dict", "epoch", "val_accuracy",
                    "label_mapping", "feature_config"):
            assert key in ckpt, key
        p = torch_predict_proba(model, data["test"][ckpt["input_feature"]], device)
        assert np.allclose(p.sum(1), 1, atol=1e-4)
    plot_training_curves(histories)

    # 5. ONNX export + onnxruntime parity, for both architectures
    import onnxruntime as ort
    for name in ("cnn", "bigru"):
        onnx_path = tmp / f"{name}.onnx"
        info = export_portable(tmp / f"{name}_best.pt", onnx_path)
        if info["format"] == "onnx":
            model, ckpt = load_checkpoint(tmp / f"{name}_best.pt", torch.device("cpu"))
            x = data["test"][ckpt["input_feature"]][:5].astype(np.float32)
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            onnx_logits = sess.run(None, {"features": x})[0]
            with torch.no_grad():
                torch_logits = model(torch.from_numpy(x)).numpy()
            assert np.allclose(onnx_logits, torch_logits, atol=1e-3), name
            log.info("ONNX parity OK for %s (max diff %.2e)", name,
                     np.abs(onnx_logits - torch_logits).max())

    # 6. single-file inference (long stereo 44.1 kHz file -> sliding windows)
    sr = 44_100
    t = np.arange(int(7.3 * sr)) / sr
    y = 0.4 * np.sin(2 * np.pi * 350 * t)
    wav_path = tmp / "demo.wav"
    sf.write(wav_path, np.stack([y, y], 1), sr)
    res = predict_file(str(wav_path), tmp / "cnn_best.pt", verbose=True)
    assert abs(sum(res["probabilities"].values()) - 1) < 1e-4
    log.info("SMOKE TEST PASSED - all stages ran without shape/runtime errors (%s)", tmp)
