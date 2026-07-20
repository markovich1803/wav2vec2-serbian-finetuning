from __future__ import annotations

import argparse

from .config import CONFIG
from .data import load_common_voice_split, maybe_limit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--cache-dir")
    parser.add_argument("--cv-data-dir")
    args = parser.parse_args()

    dataset = load_common_voice_split(args.split, cache_dir=args.cache_dir, cv_data_dir=args.cv_data_dir)
    dataset = maybe_limit(dataset, args.max_samples)
    print(
        {
            "dataset": CONFIG.dataset_name,
            "config": CONFIG.dataset_config,
            "split": args.split,
            "samples_checked": len(dataset),
            "columns": dataset.column_names,
            "sampling_rate": CONFIG.sampling_rate,
        }
    )


if __name__ == "__main__":
    main()
