from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class ProjectConfig:
    dataset_name: str = "mozilla-foundation/common_voice_19_0"
    dataset_config: str = "sr"
    text_column: str = "sentence"
    speaker_column: str = "client_id"
    gender_column: str = "gender"
    audio_column: str = "audio"
    sampling_rate: int = 16_000
    seed: int = 42
    baseline_model: str = "facebook/mms-1b-all"
    dev_pretrained_model: str = "facebook/wav2vec2-base"
    final_pretrained_model: str = "facebook/wav2vec2-xls-r-300m"
    target_lang: str = "srp-script_latin"
    output_dir: Path = RESULTS_DIR
    adapted_model_dir: Path = RESULTS_DIR / "adapted_model"
    hf_cache_dir: str | None = None


CONFIG = ProjectConfig()


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
