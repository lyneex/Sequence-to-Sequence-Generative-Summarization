"""Download the real corpora (or regenerate the demo samples)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=["indicnlg", "cnn", "samples", "all"], default="indicnlg"
    )
    parser.add_argument("--language", default="hi", help="Indic language code (hi, bn, ta, ...)")
    parser.add_argument(
        "--languages",
        default=None,
        help="Comma-separated languages for indicnlg (overrides --language).",
    )
    parser.add_argument("--splits", default="train,validation,test")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--cnn-dir",
        default=None,
        help="Directory containing CNN/DailyMail train.csv/validation.csv/test.csv.",
    )
    return parser.parse_args()


def download_indicnlg(languages: list[str], splits: list[str], max_rows: int | None) -> None:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise SystemExit(
            f"'datasets' is required: {exc}\nInstall with: pip install -r requirements-ml.txt"
        ) from exc

    for language in languages:
        for split in splits:
            print(f"Downloading IndicSentenceSummarization {language}/{split} ...")
            dataset = load_dataset(
                "ai4bharat/IndicSentenceSummarization", language, split=split
            )
            if max_rows is not None:
                dataset = dataset.select(range(min(max_rows, len(dataset))))
            target_dir = RAW / "indicnlg" / language
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / f"{split}.csv"
            dataset.to_csv(str(target_path))
            print(f"  -> {target_path} ({len(dataset):,} rows)")


def copy_cnn(source_dir: str) -> None:
    source = Path(source_dir)
    if not source.exists():
        raise SystemExit(f"CNN/DailyMail directory not found: {source}")
    target = RAW / "cnn_dailymail"
    target.mkdir(parents=True, exist_ok=True)
    found = 0
    for split in ("train", "validation", "test"):
        candidate = source / f"{split}.csv"
        if candidate.exists():
            shutil.copy2(candidate, target / candidate.name)
            print(f"Copied {candidate} -> {target / candidate.name}")
            found += 1
    if not found:
        raise SystemExit(f"No train/validation/test CSV files found under {source}")
    print("CNN/DailyMail is ready. It is still not used automatically; select it in the UI.")


def main() -> int:
    args = parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    if args.dataset in {"samples", "all"}:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_data.py")], check=True)

    if args.dataset in {"indicnlg", "all"}:
        languages = (
            [code.strip() for code in args.languages.split(",") if code.strip()]
            if args.languages
            else [args.language]
        )
        splits = [split.strip() for split in args.splits.split(",") if split.strip()]
        download_indicnlg(languages, splits, args.max_rows)

    if args.dataset in {"cnn", "all"}:
        if args.cnn_dir:
            copy_cnn(args.cnn_dir)
        else:
            print(
                "CNN/DailyMail requires a manual Kaggle download:\n"
                "  https://www.kaggle.com/datasets/gowrishankarp/newspaper-text-summarization-cnn-dailymail\n"
                "Then run:\n"
                "  python scripts/download_data.py --dataset cnn --cnn-dir /path/to/csv/folder"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
