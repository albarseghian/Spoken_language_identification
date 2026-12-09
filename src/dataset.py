"""Dataset download, clip selection, speaker-disjoint splitting and audio preprocessing.

Pipeline (``prepare_dataset``):
    1. download one parquet shard per language from the Hugging Face Hub (no token needed);
    2. read only the light metadata columns and pick a speaker-balanced subset of clips;
    3. decode + preprocess the selected audio (mono, 16 kHz, silence trim, normalisation);
    4. assign *speakers* (not clips) to train / val / test -> zero speaker overlap;
    5. cut fixed 3.0 s segments (48,000 samples) and cache them to ``data/processed``.
"""
from __future__ import annotations

import io
import json
import logging
from collections import defaultdict

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src import config as C

log = logging.getLogger(__name__)


# ======================================================================================
# Audio preprocessing (shared by training data preparation and live inference)
# ======================================================================================
def to_mono_resampled(y: np.ndarray, sr: int, target_sr: int = C.SAMPLE_RATE) -> np.ndarray:
    """Convert (samples, channels) or (channels, samples) audio to mono float32 @ target_sr."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        # soundfile returns (samples, channels); librosa returns (channels, samples)
        y = y.mean(axis=1) if y.shape[0] > y.shape[1] else y.mean(axis=0)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")
    return y.astype(np.float32)


def normalize_amplitude(y: np.ndarray, method: str = C.NORMALIZATION) -> np.ndarray:
    """Peak (default) or RMS amplitude normalisation."""
    if y.size == 0:
        return y
    if method == "rms":
        rms = float(np.sqrt(np.mean(y ** 2)))
        y = y * (C.RMS_LEVEL / max(rms, 1e-8))
        return np.clip(y, -1.0, 1.0).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    return (y * (C.PEAK_LEVEL / max(peak, 1e-8))).astype(np.float32)


def preprocess_waveform(y: np.ndarray, sr: int) -> np.ndarray:
    """mono + resample -> trim leading/trailing silence -> amplitude normalisation."""
    y = to_mono_resampled(y, sr)
    if y.size > 0:
        y_trim, _ = librosa.effects.trim(y, top_db=C.TRIM_TOP_DB,
                                         frame_length=2048, hop_length=512)
        if y_trim.size >= int(0.25 * C.SAMPLE_RATE):  # keep original if trim removed ~all
            y = y_trim
    return normalize_amplitude(y)


def fix_length_segments(y: np.ndarray, n_segments: int = 1,
                        num_samples: int = C.NUM_SAMPLES) -> list[np.ndarray]:
    """Return fixed-length segments.

    * shorter than ``num_samples`` -> centre zero-padding (one segment);
    * ``n_segments == 1``           -> centre crop;
    * otherwise                     -> up to ``n_segments`` evenly spaced, non-overlapping crops.
    """
    n = len(y)
    if n <= num_samples:
        pad = num_samples - n
        left = pad // 2
        return [np.pad(y, (left, pad - left)).astype(np.float32)]
    k = int(min(n_segments, n // num_samples))
    if k <= 1:
        start = (n - num_samples) // 2
        return [y[start:start + num_samples].astype(np.float32)]
    starts = np.linspace(0, n - num_samples, k).astype(int)
    return [y[s:s + num_samples].astype(np.float32) for s in starts]


def load_audio_file(path: str) -> np.ndarray:
    """Load any WAV/MP3/FLAC/OGG file and apply the standard preprocessing."""
    try:
        y, sr = sf.read(path, always_2d=False)
    except Exception:  # mp3 & exotic formats -> librosa/audioread fallback
        y, sr = librosa.load(path, sr=None, mono=False)
    return preprocess_waveform(y, sr)


def decode_audio_bytes(audio: dict) -> tuple[np.ndarray, int]:
    data = audio.get("bytes")
    if data is None:
        raise ValueError("audio struct contains no bytes")
    y, sr = sf.read(io.BytesIO(data), always_2d=False)
    return y, sr


# ======================================================================================
# Download
# ======================================================================================
def download_language(lang: str) -> list[str]:
    """Download the parquet shard(s) of ``HF_SOURCE_SPLIT`` for one language; return paths."""
    from huggingface_hub import HfApi, hf_hub_download

    prefix = f"{lang}/{C.HF_SOURCE_SPLIT}/"
    files = [f for f in HfApi().list_repo_files(C.HF_DATASET, repo_type="dataset",
                                                revision=C.HF_REVISION)
             if f.startswith(prefix) and f.endswith(".parquet")]
    if not files:
        raise RuntimeError(f"No parquet files found for {C.HF_DATASET}:{prefix}")
    paths = []
    for f in sorted(files):
        log.info("Downloading %s/%s (cached after first run)", C.HF_DATASET, f)
        paths.append(hf_hub_download(C.HF_DATASET, filename=f, repo_type="dataset",
                                     revision=C.HF_REVISION, local_dir=C.RAW_DIR))
    return paths


# ======================================================================================
# Clip selection
# ======================================================================================
def select_clips(meta: pd.DataFrame, max_clips: int, max_per_speaker: int,
                 rng: np.random.Generator) -> pd.DataFrame:
    """Speaker-balanced subset: shuffle, cap clips per speaker, then round-robin speakers.

    Round-robin maximises the number of distinct speakers retained, which in turn
    gives the speaker-disjoint split more groups to work with.
    """
    meta = meta.iloc[rng.permutation(len(meta))]
    per_spk = {spk: list(g.index[:max_per_speaker])
               for spk, g in meta.groupby("speaker_id", sort=True)}
    speakers = sorted(per_spk)
    rng.shuffle(speakers)
    chosen, depth = [], 0
    while len(chosen) < max_clips:
        added = False
        for spk in speakers:
            if depth < len(per_spk[spk]):
                chosen.append(per_spk[spk][depth])
                added = True
                if len(chosen) >= max_clips:
                    break
        if not added:
            break
        depth += 1
    return meta.loc[chosen]


def load_language_clips(lang: str, paths: list[str], n_candidates: int,
                        rng: np.random.Generator) -> pd.DataFrame:
    """Return a DataFrame of preprocessed (variable-length) clips for one language."""
    import pyarrow.parquet as pq

    rows = []
    for shard, path in enumerate(paths):
        pf = pq.ParquetFile(path)
        t = pf.read(columns=["audio_id", "speaker_id", "gender"]).to_pandas()
        t["shard"], t["row"] = shard, np.arange(len(t))
        rows.append(t)
    meta = pd.concat(rows, ignore_index=True)
    meta["speaker_id"] = meta["speaker_id"].astype(str)
    meta = meta[~meta["speaker_id"].isin(["", "None", "nan", "none"])]
    sel = select_clips(meta, n_candidates, C.MAX_CLIPS_PER_SPEAKER, rng)
    wanted = defaultdict(set)
    for s, r in zip(sel["shard"], sel["row"]):
        wanted[s].add(int(r))

    decoded = {}
    for shard, path in enumerate(paths):
        if not wanted[shard]:
            continue
        pf = pq.ParquetFile(path)
        offset = 0
        pbar = tqdm(total=len(wanted[shard]), desc=f"decode {lang}", leave=False)
        for batch in pf.iter_batches(batch_size=64, columns=["audio"]):
            audios = batch.column("audio").to_pylist()
            for i, a in enumerate(audios):
                r = offset + i
                if r in wanted[shard]:
                    try:
                        y, sr = decode_audio_bytes(a)
                        decoded[(shard, r)] = (len(y) / sr, preprocess_waveform(y, sr))
                    except Exception as exc:  # corrupt clip -> skip
                        log.warning("Skipping %s shard %d row %d: %s", lang, shard, r, exc)
                    pbar.update(1)
            offset += len(audios)
        pbar.close()

    out = []
    for _, m in sel.iterrows():  # keep round-robin order
        key = (int(m["shard"]), int(m["row"]))
        if key not in decoded:
            continue
        dur, wav = decoded[key]
        if len(wav) < C.MIN_CLIP_SECONDS * C.SAMPLE_RATE:
            continue
        out.append(dict(clip_id=f"{lang}_{m['audio_id']}", language=lang,
                        label=C.LABEL2ID[lang], speaker_id=f"spk_{m['speaker_id']}",
                        gender=m["gender"], orig_duration=round(dur, 3),
                        trimmed_duration=round(len(wav) / C.SAMPLE_RATE, 3), wave=wav))
    return pd.DataFrame(out)


# ======================================================================================
# Speaker-disjoint split
# ======================================================================================
def speaker_disjoint_split(clips: pd.DataFrame, ratios: dict = C.SPLIT_RATIOS,
                           seed: int = C.SEED) -> pd.Series:
    """Assign every *speaker* to exactly one split; return the split name per clip.

    Speakers are grouped globally (a speaker that appears in several languages still
    lands in a single split). Within each language (speaker's majority language) the
    shuffled speakers are greedily assigned to the split with the largest relative
    deficit w.r.t. its target share of clips, giving close to 70/15/15 clip ratios.
    """
    rng = np.random.default_rng(seed)
    names = list(ratios)
    spk_lang = clips.groupby("speaker_id")["language"].agg(lambda s: s.value_counts().index[0])
    spk_count = clips.groupby("speaker_id").size()
    assignment = {}
    for lang in sorted(spk_lang.unique()):
        speakers = np.array(sorted(spk_lang.index[spk_lang == lang]))
        speakers = speakers[rng.permutation(len(speakers))]
        total = spk_count[speakers].sum()
        current = dict.fromkeys(names, 0)
        for i, spk in enumerate(speakers):
            if i < len(names):          # guarantee >= 1 speaker per split and language
                target = names[i]
            else:
                target = max(names, key=lambda n: (ratios[n] * total - current[n]) / (ratios[n] * total))
            assignment[spk] = target
            current[target] += spk_count[spk]
    return clips["speaker_id"].map(assignment)


def verify_speaker_disjoint(meta: pd.DataFrame) -> dict:
    """Assert zero speaker overlap between all split pairs; return a verification report."""
    spk = {s: set(meta.loc[meta["split"] == s, "speaker_id"]) for s in C.SPLIT_RATIOS}
    train_s, val_s, test_s = spk["train"], spk["val"], spk["test"]
    assert len(train_s & test_s) == 0, "Speaker leakage between train and test!"
    assert len(train_s & val_s) == 0, "Speaker leakage between train and val!"
    assert len(val_s & test_s) == 0, "Speaker leakage between val and test!"
    report = {
        "train_speakers": len(train_s), "val_speakers": len(val_s), "test_speakers": len(test_s),
        "train&val": len(train_s & val_s), "train&test": len(train_s & test_s),
        "val&test": len(val_s & test_s), "speaker_disjoint": True,
    }
    log.info("Speaker-disjoint verification PASSED: len(train & test) = %d, "
             "len(train & val) = %d, len(val & test) = %d",
             report["train&test"], report["train&val"], report["val&test"])
    return report


# ======================================================================================
# Orchestration
# ======================================================================================
def build_segments(clips: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    waves, rows = [], []
    for _, c in clips.iterrows():
        n_seg = C.TRAIN_SEGMENTS_PER_CLIP if c["split"] == "train" else C.EVAL_SEGMENTS_PER_CLIP
        for k, seg in enumerate(fix_length_segments(c["wave"], n_seg)):
            waves.append(seg)
            rows.append({key: c[key] for key in clips.columns if key != "wave"} | {"segment": k})
    meta = pd.DataFrame(rows)
    meta.insert(0, "sample_idx", np.arange(len(meta)))
    return np.stack(waves).astype(np.float32), meta


def summarize_split(meta: pd.DataFrame) -> pd.DataFrame:
    clip_level = meta.drop_duplicates("clip_id")
    s = (meta.groupby(["split", "language"]).agg(segments=("sample_idx", "size"),
                                                 speakers=("speaker_id", "nunique"))
         .join(clip_level.groupby(["split", "language"]).size().rename("clips")))
    return s.reset_index()


def prepare_dataset(max_clips_per_language: int = C.MAX_CLIPS_PER_LANGUAGE,
                    force: bool = False) -> tuple[np.ndarray, pd.DataFrame]:
    """Full data preparation; cached to ``data/processed``."""
    C.ensure_dirs()
    if not force and C.WAVEFORMS_FILE.exists() and C.METADATA_FILE.exists():
        log.info("Using cached processed dataset in %s", C.PROCESSED_DIR)
        return load_processed()

    rng = np.random.default_rng(C.SEED)
    all_clips = []
    for lang in C.LANGUAGE_CODES:
        paths = download_language(lang)
        n_candidates = int(max_clips_per_language * 1.1) + 10  # slack for too-short clips
        df = load_language_clips(lang, paths, n_candidates, rng).head(max_clips_per_language)
        log.info("%-8s %4d clips from %3d speakers", C.LANGUAGES[lang], len(df),
                 df["speaker_id"].nunique())
        all_clips.append(df)
    clips = pd.concat(all_clips, ignore_index=True)

    clips["split"] = speaker_disjoint_split(clips)
    waves, meta = build_segments(clips)
    report = verify_speaker_disjoint(meta)

    np.save(C.WAVEFORMS_FILE, waves)
    meta.to_csv(C.METADATA_FILE, index=False)
    summary = summarize_split(meta)
    summary.to_csv(C.METRICS_DIR / "split_summary.csv", index=False)
    clip_counts = meta.drop_duplicates("clip_id")["split"].value_counts().to_dict()
    report |= {"clips_per_split": clip_counts,
               "segments_per_split": meta["split"].value_counts().to_dict(),
               "clip_ratio": {k: round(v / sum(clip_counts.values()), 3)
                              for k, v in clip_counts.items()}}
    with open(C.METRICS_DIR / "split_verification.json", "w") as f:
        json.dump(report, f, indent=2)
    log.info("Split summary:\n%s", summary.to_string(index=False))
    return waves, meta


def load_processed() -> tuple[np.ndarray, pd.DataFrame]:
    waves = np.load(C.WAVEFORMS_FILE, mmap_mode="r")
    meta = pd.read_csv(C.METADATA_FILE, dtype={"speaker_id": str})
    verify_speaker_disjoint(meta)
    return waves, meta
