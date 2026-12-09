"""Spoken Language Identification - single CLI entry point.

Examples
--------
    python main.py --stage all                 # download -> preprocess -> features -> train -> evaluate
    python main.py --stage prepare             # data download + speaker-disjoint split + plots
    python main.py --stage train --epochs 40   # train baselines, CNN and BiGRU
    python main.py --stage evaluate            # reload models from models/ and evaluate on test
    python main.py --predict path/to/audio.wav # live demo with models/cnn_best.pt
    python main.py --smoke-test                # fast synthetic end-to-end shape/runtime check
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src import config as C


def setup_logging() -> None:
    C.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(C.OUTPUTS_DIR / "run.log", mode="a")])
    for noisy in ("numba", "matplotlib", "urllib3", "httpx", "httpx2", "httpcore",
                  "huggingface_hub", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def stage_prepare(args):
    from src.dataset import prepare_dataset
    from src.features import compute_or_load_features, make_exploratory_plots

    waves, meta = prepare_dataset(args.max_clips, force=args.force)
    feats = compute_or_load_features(waves, force=args.force)
    make_exploratory_plots(waves, feats, meta)
    return waves, meta, feats


def load_all():
    from src.dataset import load_processed
    from src.features import compute_or_load_features

    if not C.METADATA_FILE.exists():
        raise SystemExit("Processed data not found - run `python main.py --stage prepare` first.")
    waves, meta = load_processed()
    return waves, meta, compute_or_load_features(waves)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Spoken Language Identification (EN/FR/DE/ES)")
    p.add_argument("--stage", choices=["prepare", "train", "evaluate", "all"],
                   help="pipeline stage to run")
    p.add_argument("--predict", metavar="AUDIO", help="predict the language of an audio file")
    p.add_argument("--model", choices=["cnn", "bigru"], default="cnn",
                   help="checkpoint used by --predict (default: cnn -> models/cnn_best.pt)")
    p.add_argument("--models", nargs="+", default=["baseline", "cnn", "bigru"],
                   choices=["baseline", "cnn", "bigru"], help="models to train")
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--max-clips", type=int, default=C.MAX_CLIPS_PER_LANGUAGE,
                   help="clips per language to sample")
    p.add_argument("--force", action="store_true", help="recompute cached data/features")
    p.add_argument("--smoke-test", action="store_true",
                   help="synthetic end-to-end check (no download, writes only to a temp dir)")
    args = p.parse_args(argv)

    setup_logging()
    C.set_seed(C.SEED)
    log = logging.getLogger("main")

    if args.smoke_test:
        from tests.smoke_test import run_smoke_test
        run_smoke_test()
        return
    if args.predict:
        from src.evaluate import predict_file
        ckpt = C.CNN_CKPT_PATH if args.model == "cnn" else C.BIGRU_CKPT_PATH
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} not found - train the models first.")
        predict_file(args.predict, ckpt)
        return
    if not args.stage:
        p.print_help()
        return

    log.info("Device: %s | seed %d", C.get_device(), C.SEED)
    if args.stage in ("prepare", "all"):
        waves, meta, feats = stage_prepare(args)
    else:
        waves, meta, feats = load_all()
    if args.stage in ("train", "all"):
        from src.train import run_training
        run_training(feats, meta, epochs=args.epochs, models=tuple(args.models))
    if args.stage in ("evaluate", "all"):
        from src.evaluate import evaluate_all
        evaluate_all(feats, meta, waves)
    log.info("Done. Plots -> %s | metrics -> %s | models -> %s",
             Path(C.PLOTS_DIR).relative_to(C.ROOT_DIR), Path(C.METRICS_DIR).relative_to(C.ROOT_DIR),
             Path(C.MODELS_DIR).relative_to(C.ROOT_DIR))


if __name__ == "__main__":
    main()
