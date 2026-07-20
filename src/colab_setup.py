from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def mount_drive(mount_point: str = "/content/drive") -> None:
    """Mount Google Drive when running inside Google Colab."""
    try:
        from google.colab import drive  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Ova funkcija je dostupna samo u Google Colab okruzenju.") from exc
    drive.mount(mount_point)


def install_requirements(project_dir: str | Path = ".") -> None:
    requirements = Path(project_dir) / "requirements.txt"
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(requirements)])


def configure_colab_cache(cache_dir: str = "/content/hf_cache") -> None:
    """Use ephemeral Colab disk for HF cache instead of writing large data to Drive."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("HF_DATASETS_CACHE", str(Path(cache_dir) / "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(Path(cache_dir) / "transformers"))

