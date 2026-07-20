from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import CONFIG, ensure_dirs
from .data import _resolve_common_voice_paths, clean_common_voice_frame


DEFAULT_SPEAKER_MAP = CONFIG.output_dir.parent / "info_dataset" / "mapa_govornika_pol_ceo_cv_sr_FINAL.csv"


def _read_validated(cv_data_dir: str | Path) -> tuple[pd.DataFrame, Path]:
    tsv_dir, clips_dir = _resolve_common_voice_paths(cv_data_dir)
    validated_path = tsv_dir / "validated.tsv"
    if not validated_path.exists():
        raise FileNotFoundError(f"Nije pronadjen validated.tsv: {validated_path}")
    df = pd.read_csv(validated_path, sep="\t", dtype=str, keep_default_na=False)
    df = clean_common_voice_frame(df, clips_dir)
    return df, clips_dir


def _speaker_counts(validated: pd.DataFrame, speaker_map: pd.DataFrame) -> pd.DataFrame:
    counts = validated.groupby(CONFIG.speaker_column).size().reset_index(name="validated_clips_after_cleaning")
    merged = speaker_map.merge(counts, left_on="ClientId", right_on=CONFIG.speaker_column, how="left")
    merged = merged.drop(columns=[CONFIG.speaker_column], errors="ignore")
    merged["validated_clips_after_cleaning"] = merged["validated_clips_after_cleaning"].fillna(0).astype(int)
    return merged


def _apply_gender_map(df: pd.DataFrame, speaker_map: pd.DataFrame) -> pd.DataFrame:
    gender_by_speaker = dict(zip(speaker_map["ClientId"], speaker_map["Gender"], strict=False))
    out = df.copy()
    out[CONFIG.gender_column] = out[CONFIG.speaker_column].map(gender_by_speaker).fillna(out.get(CONFIG.gender_column, ""))
    return out


def _select_gender(
    counts: pd.DataFrame,
    gender: str,
    n: int,
    min_clips: int,
    max_speaker_clips: int,
    target_clips: int,
) -> pd.DataFrame:
    candidates = counts[
        (counts["Use"].str.lower() == "yes")
        & (counts["Gender"] == gender)
        & (counts["validated_clips_after_cleaning"] >= min_clips)
        & (counts["validated_clips_after_cleaning"] <= max_speaker_clips)
    ].copy()
    if len(candidates) < n:
        raise ValueError(
            f"Nema dovoljno kandidata za gender={gender}: potrebno {n}, dostupno {len(candidates)}. "
            "Smanjite --min-clips ili povecajte --max-speaker-clips."
        )
    candidates["selection_score"] = (candidates["validated_clips_after_cleaning"] - target_clips).abs()
    return candidates.sort_values(["selection_score", "validated_clips_after_cleaning", "ClientId"]).head(n)


def _sample_test_rows(
    validated: pd.DataFrame,
    selected_speakers: pd.DataFrame,
    max_test_clips_per_speaker: int,
    seed: int,
) -> pd.DataFrame:
    selected_ids = set(selected_speakers["ClientId"])
    test_rows = validated[validated[CONFIG.speaker_column].isin(selected_ids)].copy()
    sampled = []
    for offset, (_, group) in enumerate(test_rows.groupby(CONFIG.speaker_column, sort=True)):
        if len(group) > max_test_clips_per_speaker:
            group = group.sample(n=max_test_clips_per_speaker, random_state=seed + offset)
        sampled.append(group)
    return pd.concat(sampled, ignore_index=True) if sampled else test_rows.iloc[0:0].copy()


def _split_remaining_by_speaker(
    remaining: pd.DataFrame,
    dev_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    speaker_counts = remaining.groupby(CONFIG.speaker_column).size().reset_index(name="clips")
    speaker_counts = speaker_counts.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    target_dev = max(1, int(len(remaining) * dev_ratio))
    dev_speakers: set[str] = set()
    dev_total = 0
    for _, row in speaker_counts.iterrows():
        if dev_total >= target_dev:
            break
        dev_speakers.add(str(row[CONFIG.speaker_column]))
        dev_total += int(row["clips"])
    dev = remaining[remaining[CONFIG.speaker_column].isin(dev_speakers)].copy()
    train = remaining[~remaining[CONFIG.speaker_column].isin(dev_speakers)].copy()
    return train, dev


def build_speaker_split(
    cv_data_dir: str | Path,
    output_dir: str | Path,
    speaker_map_csv: str | Path = DEFAULT_SPEAKER_MAP,
    male_count: int = 15,
    female_count: int = 15,
    min_clips: int = 10,
    max_speaker_clips: int = 180,
    target_clips: int = 35,
    max_test_clips_per_speaker: int = 40,
    dev_ratio: float = 0.1,
    seed: int = CONFIG.seed,
) -> dict:
    ensure_dirs()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    validated, clips_dir = _read_validated(cv_data_dir)
    speaker_map = pd.read_csv(speaker_map_csv, dtype=str, keep_default_na=False)
    counts = _speaker_counts(validated, speaker_map)

    selected = pd.concat(
        [
            _select_gender(counts, "male", male_count, min_clips, max_speaker_clips, target_clips),
            _select_gender(counts, "female", female_count, min_clips, max_speaker_clips, target_clips),
        ],
        ignore_index=True,
    )
    selected_ids = set(selected["ClientId"])

    test = _sample_test_rows(validated, selected, max_test_clips_per_speaker, seed)
    remaining = validated[~validated[CONFIG.speaker_column].isin(selected_ids)].copy()
    train, dev = _split_remaining_by_speaker(remaining, dev_ratio=dev_ratio, seed=seed)
    train = _apply_gender_map(train, speaker_map)
    dev = _apply_gender_map(dev, speaker_map)
    test = _apply_gender_map(test, speaker_map)

    selected_test_counts = test.groupby(CONFIG.speaker_column).size().reset_index(name="test_clips")
    selected = selected.merge(selected_test_counts, left_on="ClientId", right_on=CONFIG.speaker_column, how="left")
    selected["test_clips"] = selected["test_clips"].fillna(0).astype(int)
    selected = selected.drop(columns=[CONFIG.speaker_column], errors="ignore")
    selected[CONFIG.speaker_column] = selected["ClientId"]
    selected = selected[
        [
            CONFIG.speaker_column,
            "Gender",
            "Use",
            "Source",
            "validated_clips_after_cleaning",
            "test_clips",
            "TotalClips",
            "Validated",
            "Invalidated",
            "Other",
            "DeclaredValues",
            "ManualValue",
            "Note",
        ]
    ]

    train.to_csv(output_dir / "train.tsv", sep="\t", index=False)
    dev.to_csv(output_dir / "dev.tsv", sep="\t", index=False)
    test.to_csv(output_dir / "test.tsv", sep="\t", index=False)
    selected.to_csv(output_dir / "selected_speakers.csv", index=False)
    (output_dir / "clips_dir.txt").write_text(str(clips_dir), encoding="utf-8")

    summary = {
        "source_cv_data_dir": str(cv_data_dir),
        "clips_dir": str(clips_dir),
        "speaker_map_csv": str(speaker_map_csv),
        "selected_speakers": int(len(selected)),
        "selected_male": int((selected["Gender"] == "male").sum()),
        "selected_female": int((selected["Gender"] == "female").sum()),
        "train_clips": int(len(train)),
        "dev_clips": int(len(dev)),
        "test_clips": int(len(test)),
        "train_speakers": int(train[CONFIG.speaker_column].nunique()),
        "dev_speakers": int(dev[CONFIG.speaker_column].nunique()),
        "test_speakers": int(test[CONFIG.speaker_column].nunique()),
        "min_clips": min_clips,
        "max_speaker_clips": max_speaker_clips,
        "max_test_clips_per_speaker": max_test_clips_per_speaker,
        "dev_ratio": dev_ratio,
        "seed": seed,
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-data-dir", required=True)
    parser.add_argument("--output-dir", default=str(CONFIG.output_dir / "speaker_split"))
    parser.add_argument("--speaker-map-csv", default=str(DEFAULT_SPEAKER_MAP))
    parser.add_argument("--male-count", type=int, default=15)
    parser.add_argument("--female-count", type=int, default=15)
    parser.add_argument("--min-clips", type=int, default=10)
    parser.add_argument("--max-speaker-clips", type=int, default=180)
    parser.add_argument("--target-clips", type=int, default=35)
    parser.add_argument("--max-test-clips-per-speaker", type=int, default=40)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()

    summary = build_speaker_split(
        cv_data_dir=args.cv_data_dir,
        output_dir=args.output_dir,
        speaker_map_csv=args.speaker_map_csv,
        male_count=args.male_count,
        female_count=args.female_count,
        min_clips=args.min_clips,
        max_speaker_clips=args.max_speaker_clips,
        target_clips=args.target_clips,
        max_test_clips_per_speaker=args.max_test_clips_per_speaker,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
