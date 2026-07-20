from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import CONFIG, ensure_dirs
from .data import load_common_voice_split


MALE_VALUES = {"male", "m", "man", "masculine"}
FEMALE_VALUES = {"female", "f", "woman", "feminine"}


def normalize_gender(value: object) -> str:
    raw = str(value or "").strip().lower()
    if raw in MALE_VALUES:
        return "male"
    if raw in FEMALE_VALUES:
        return "female"
    return "unknown"


def select_speakers(
    split: str,
    output: str | Path,
    male_count: int = 15,
    female_count: int = 15,
    total_count: int = 30,
    seed: int = CONFIG.seed,
    manual_csv: str | Path | None = None,
    fallback_any_gender: bool = False,
    selection_unit: str = "speaker",
    cache_dir: str | None = None,
    cv_data_dir: str | Path | None = None,
) -> pd.DataFrame:
    ensure_dirs()
    if manual_csv:
        manual = pd.read_csv(manual_csv)
        required = {CONFIG.speaker_column, CONFIG.gender_column}
        missing = required.difference(manual.columns)
        if missing:
            raise ValueError(f"Rucni CSV nema obavezne kolone: {sorted(missing)}")
        manual.to_csv(output, index=False)
        return manual

    dataset = load_common_voice_split(split, streaming=False, cache_dir=cache_dir, cv_data_dir=cv_data_dir)
    cols = [CONFIG.speaker_column, CONFIG.gender_column, CONFIG.text_column, "path"]
    df = pd.DataFrame({col: dataset[col] if col in dataset.column_names else [""] * len(dataset) for col in cols})
    df[CONFIG.gender_column] = df[CONFIG.gender_column].map(normalize_gender)

    if selection_unit == "clip":
        male = df[df[CONFIG.gender_column] == "male"].sample(
            n=min(male_count, (df[CONFIG.gender_column] == "male").sum()),
            random_state=seed,
        )
        female = df[df[CONFIG.gender_column] == "female"].sample(
            n=min(female_count, (df[CONFIG.gender_column] == "female").sum()),
            random_state=seed + 1,
        )
        selected = pd.concat([male, female], ignore_index=True)
        if len(male) < male_count or len(female) < female_count:
            if fallback_any_gender:
                selected = df.sample(n=min(total_count, len(df)), random_state=seed)
                selected[CONFIG.gender_column] = selected[CONFIG.gender_column].replace("", "unknown")
                selected.attrs["warning"] = (
                    "Common Voice metapodaci ne sadrze dovoljno pouzdane oznake pola. "
                    f"Izabrano je {len(selected)} klipova bez balansiranja po polu."
                )
            else:
                selected.attrs["warning"] = (
                    "Nema dovoljno klipova sa oznakama male/female. "
                    "Pokrenite sa --fallback-any-gender za privremeni izbor klipova bez balansiranja po polu."
                )
        selected = selected[["path", CONFIG.speaker_column, CONFIG.gender_column, CONFIG.text_column]]
        selected.to_csv(output, index=False)
        return selected

    grouped = (
        df.groupby([CONFIG.speaker_column, CONFIG.gender_column])
        .size()
        .reset_index(name="utterance_count")
    )
    grouped = grouped[grouped[CONFIG.speaker_column].astype(str).str.len() > 0]

    male = grouped[grouped[CONFIG.gender_column] == "male"].sample(n=min(male_count, (grouped[CONFIG.gender_column] == "male").sum()), random_state=seed)
    female = grouped[grouped[CONFIG.gender_column] == "female"].sample(n=min(female_count, (grouped[CONFIG.gender_column] == "female").sum()), random_state=seed + 1)
    selected = pd.concat([male, female], ignore_index=True)
    if len(male) < male_count or len(female) < female_count:
        if fallback_any_gender:
            speaker_counts = (
                df.groupby(CONFIG.speaker_column)
                .size()
                .reset_index(name="utterance_count")
            )
            speaker_counts = speaker_counts[speaker_counts[CONFIG.speaker_column].astype(str).str.len() > 0]
            selected = speaker_counts.sample(n=min(total_count, len(speaker_counts)), random_state=seed)
            selected[CONFIG.gender_column] = "unknown"
            selected = selected[[CONFIG.speaker_column, CONFIG.gender_column, "utterance_count"]]
            selected.attrs["warning"] = (
                "Common Voice metapodaci ne sadrze dovoljno pouzdane oznake pola. "
                f"Izabrano je {len(selected)} govornika bez balansiranja po polu; gender je oznacen kao unknown."
            )
        else:
            selected.attrs["warning"] = (
                "Common Voice metapodaci ne sadrze dovoljno pouzdano oznacenih muskih/zenshih govornika. "
                "Pokrenite sa --fallback-any-gender za izbor 30 govornika bez oznake pola ili prosledite rucni CSV."
            )
    selected.to_csv(output, index=False)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default=str(CONFIG.output_dir / "selected_speakers.csv"))
    parser.add_argument("--male-count", type=int, default=15)
    parser.add_argument("--female-count", type=int, default=15)
    parser.add_argument("--total-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    parser.add_argument("--manual-csv")
    parser.add_argument("--fallback-any-gender", action="store_true")
    parser.add_argument("--selection-unit", choices=["speaker", "clip"], default="speaker")
    parser.add_argument("--cache-dir")
    parser.add_argument("--cv-data-dir")
    args = parser.parse_args()

    selected = select_speakers(
        split=args.split,
        output=args.output,
        male_count=args.male_count,
        female_count=args.female_count,
        total_count=args.total_count,
        seed=args.seed,
        manual_csv=args.manual_csv,
        fallback_any_gender=args.fallback_any_gender,
        selection_unit=args.selection_unit,
        cache_dir=args.cache_dir,
        cv_data_dir=args.cv_data_dir,
    )
    print(selected.to_string(index=False))
    if selected.attrs.get("warning"):
        print(selected.attrs["warning"])


if __name__ == "__main__":
    main()
