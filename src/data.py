from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import pandas as pd
from datasets import Audio, Dataset, DatasetDict, IterableDataset, load_dataset
from tqdm.auto import tqdm

from .config import CONFIG


SPLIT_TO_TSV = {
    "train": "train.tsv",
    "validation": "dev.tsv",
    "dev": "dev.tsv",
    "test": "test.tsv",
    "validated": "validated.tsv",
    "other": "other.tsv",
    "invalidated": "invalidated.tsv",
}

MAX_SENTENCE_CHARS = 300


class LocalCommonVoiceDataset:
    def __init__(self, rows: list[dict], sampling_rate: int = CONFIG.sampling_rate):
        self.rows = rows
        self.sampling_rate = sampling_rate
        self.column_names = list(rows[0].keys()) if rows else []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            selected = self.rows[index]
            return {column: [self._materialize(row, column) for row in selected] for column in self.column_names}
        if isinstance(index, str):
            return [row.get(index, "") for row in self.rows]
        row = self.rows[index]
        return {column: self._materialize(row, column) for column in self.column_names}

    def _materialize(self, row: dict, column: str):
        value = row.get(column, "")
        if column == CONFIG.audio_column:
            audio, sr = librosa.load(value, sr=self.sampling_rate, mono=True)
            return {"path": value, "array": np.asarray(audio, dtype=np.float32), "sampling_rate": sr}
        return value

    def select(self, indices: range | list[int]):
        return LocalCommonVoiceDataset([self.rows[i] for i in indices], sampling_rate=self.sampling_rate)

    def filter(self, predicate):
        return LocalCommonVoiceDataset([row for row in self.rows if predicate(row)], sampling_rate=self.sampling_rate)

    def map(self, function, remove_columns: list[str] | None = None, desc: str | None = None):
        mapped = []
        iterator = tqdm(self.rows, desc=desc, unit="klip", file=sys.stdout, dynamic_ncols=True) if desc else self.rows
        for row in iterator:
            materialized = {column: self._materialize(row, column) for column in self.column_names}
            result = function(materialized)
            if remove_columns:
                for column in remove_columns:
                    result.pop(column, None)
            mapped.append(result)
        return LocalCommonVoiceDataset(mapped, sampling_rate=self.sampling_rate)


def _resolve_common_voice_paths(cv_data_dir: str | Path) -> tuple[Path, Path]:
    root = Path(str(cv_data_dir).strip().strip('"')).expanduser().resolve()
    clips_pointer = root / "clips_dir.txt"
    if clips_pointer.exists():
        clips_dir = Path(clips_pointer.read_text(encoding="utf-8").strip().strip('"')).expanduser().resolve()
        if clips_dir.is_dir():
            return root, clips_dir
        raise FileNotFoundError(f"`clips_dir.txt` pokazuje na nepostojeci folder: {clips_dir}")
    if (root / "clips").is_dir():
        return root, root / "clips"
    sr_dir = root / CONFIG.dataset_config
    if (sr_dir / "clips").is_dir():
        return sr_dir, sr_dir / "clips"
    matches = [path for path in root.rglob(CONFIG.dataset_config) if (path / "clips").is_dir()]
    if matches:
        return matches[0], matches[0] / "clips"
    raise FileNotFoundError(
        "Nije pronadjen Common Voice srpski folder. Ocekivana struktura je "
        "`.../sr/clips`, folder koji direktno sadrzi `clips` i TSV fajlove, "
        "ili custom split folder sa fajlom `clips_dir.txt`."
    )


def _load_excluded_clip_names() -> set[str]:
    exclude_file = CONFIG.output_dir.parent / "info_dataset" / "klipovi_za_izbacivanje_no_audio.txt"
    if not exclude_file.exists():
        return set()
    names: set[str] = set()
    for line in exclude_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ".mp3" not in line:
            continue
        names.add(Path(line.split("|")[-1].strip().replace("\\", "/")).name)
    return names


def clean_common_voice_frame(df: pd.DataFrame, clips_dir: Path) -> pd.DataFrame:
    path = df["path"].fillna("").astype(str).str.strip()
    sentence = df[CONFIG.text_column].fillna("").astype(str).str.strip()
    excluded_clip_names = _load_excluded_clip_names()

    invalid = (
        path.eq("")
        | sentence.eq("")
        | sentence.str.contains(".mp3", regex=False)
        | sentence.str.contains("common_voice_", regex=False)
        | sentence.str.contains("\t", regex=False)
        | sentence.str.contains("\n", regex=False)
        | sentence.str.contains("\r", regex=False)
        | sentence.str.len().gt(MAX_SENTENCE_CHARS)
        | sentence.str.contains("client_id", regex=False)
        | sentence.str.contains("up_votes", regex=False)
        | sentence.str.contains("down_votes", regex=False)
        | path.isin(excluded_clip_names)
        | ~path.map(lambda name: (clips_dir / str(name)).exists())
    )
    return df.loc[~invalid].copy()


def load_local_common_voice_split(split: str, cv_data_dir: str | Path) -> LocalCommonVoiceDataset:
    tsv_dir, clips_dir = _resolve_common_voice_paths(cv_data_dir)
    tsv_name = SPLIT_TO_TSV.get(split, f"{split}.tsv")
    tsv_path = tsv_dir / tsv_name
    if not tsv_path.exists():
        available = sorted(path.name for path in tsv_dir.glob("*.tsv"))
        raise FileNotFoundError(f"Nema fajla {tsv_path}. Dostupni TSV fajlovi: {available}")

    df = pd.read_csv(tsv_path, sep="\t", dtype=str, keep_default_na=False)
    required = {"path", CONFIG.text_column}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"TSV fajl {tsv_path} nema obavezne kolone: {sorted(missing)}")

    df = clean_common_voice_frame(df, clips_dir)
    df[CONFIG.audio_column] = df["path"].map(lambda name: str(clips_dir / str(name)))
    for column in (CONFIG.speaker_column, CONFIG.gender_column):
        if column not in df.columns:
            df[column] = ""

    keep_columns = [
        CONFIG.audio_column,
        CONFIG.text_column,
        CONFIG.speaker_column,
        CONFIG.gender_column,
        "path",
    ]
    rows = df[keep_columns].fillna("").to_dict(orient="records")
    return LocalCommonVoiceDataset(rows, sampling_rate=CONFIG.sampling_rate)


def load_common_voice_split(
    split: str,
    streaming: bool = False,
    cache_dir: str | None = None,
    cv_data_dir: str | Path | None = None,
) -> Dataset | IterableDataset:
    local_dir = cv_data_dir or os.environ.get("CV_DATA_DIR")
    if local_dir:
        if streaming:
            raise ValueError("Streaming nije podrzan za lokalno ucitavanje Common Voice TSV fajlova.")
        return load_local_common_voice_split(split, local_dir)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    try:
        dataset = load_dataset(
            CONFIG.dataset_name,
            CONFIG.dataset_config,
            split=split,
            streaming=streaming,
            cache_dir=cache_dir or CONFIG.hf_cache_dir,
            token=token,
        )
    except Exception as exc:
        raise RuntimeError(
            "Dataset nije dostupan preko Hugging Face putanje "
            f"`{CONFIG.dataset_name}`. Za Common Voice 19.0 preporuceni tok je: "
            "preuzeti arhivu sa https://commonvoice.mozilla.org/en/datasets, "
            "raspakovati srpski folder i proslediti `--cv-data-dir putanja/do/cv-corpus-19.0.../sr` "
            "ili podesiti env varijablu `CV_DATA_DIR`."
        ) from exc
    return dataset.cast_column(CONFIG.audio_column, Audio(sampling_rate=CONFIG.sampling_rate))


def load_common_voice_dataset(
    splits: Iterable[str] = ("train", "validation", "test"),
    streaming: bool = False,
    cache_dir: str | None = None,
    cv_data_dir: str | Path | None = None,
) -> DatasetDict:
    return DatasetDict(
        {split: load_common_voice_split(split, streaming=streaming, cache_dir=cache_dir, cv_data_dir=cv_data_dir) for split in splits}
    )


def maybe_limit(dataset: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None:
        return dataset
    return dataset.select(range(min(max_samples, len(dataset))))


def filter_by_selected_speakers(dataset: Dataset, selected_csv: str | Path, keep_selected: bool) -> Dataset:
    import pandas as pd

    selected_df = pd.read_csv(selected_csv)
    if "path" in selected_df.columns:
        selected_paths = set(selected_df["path"].astype(str))

        def path_predicate(row: dict) -> bool:
            is_selected = str(row.get("path", "")) in selected_paths
            return is_selected if keep_selected else not is_selected

        return dataset.filter(path_predicate)

    selected = set(selected_df[CONFIG.speaker_column].astype(str))

    def predicate(row: dict) -> bool:
        is_selected = str(row.get(CONFIG.speaker_column, "")) in selected
        return is_selected if keep_selected else not is_selected

    return dataset.filter(predicate)
