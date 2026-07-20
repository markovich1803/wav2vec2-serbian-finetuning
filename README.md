# Automatsko prepoznavanje govora pomocu Wav2Vec 2.0 modela

Projekat sadrzi kod, uputstvo, izvestaj i prezentaciju za evaluaciju i adaptaciju Wav2Vec 2.0 modela na Common Voice snimcima srpskog jezika.

Kod je prilagodjen za lokalno pokretanje iz Visual Studio Code-a. Glavni runner je:

```text
notebooks/vscode_runner.ipynb
```

## Modeli

U projektu se koriste dva tipa modela:

```text
BASELINE_ASR_MODEL = facebook/mms-1b-all
```

Ovo je vec ASR model i koristi se za baseline evaluaciju pre adaptacije.

```text
DEV_PRETRAINED_MODEL = facebook/wav2vec2-base
FINAL_PRETRAINED_MODEL = facebook/wav2vec2-xls-r-300m
ACTIVE_PRETRAINED_MODEL = FINAL_PRETRAINED_MODEL
```

Ovo su osnovni pretrained Wav2Vec2 modeli. Oni nemaju gotov srpski ASR tokenizer, pa `src/train_adapt.py` u `--processor-mode ctc` rezimu pravi srpski karakter CTC tokenizer iz train/dev transkripcija, dodaje CTC glavu i zatim radi fine-tuning.

Za smoke test se moze koristiti manji `facebook/wav2vec2-base`, ali trenutna puna adaptacija koristi `facebook/wav2vec2-xls-r-300m` preko `ACTIVE_PRETRAINED_MODEL = FINAL_PRETRAINED_MODEL`.

## Struktura

```text
wav2vec2-serbian-asr/
├── README.md
├── requirements.txt
├── notebooks/
│   └── vscode_runner.ipynb
├── scripts/
│   ├── run_evaluation.ps1
│   ├── run_training.ps1
│   └── run_full_pipeline.ps1
├── src/
│   ├── config.py
│   ├── ctc_processor.py
│   ├── data.py
│   ├── error_analysis.py
│   ├── evaluate_model.py
│   ├── prepare_data.py
│   ├── train_adapt.py
│   └── utils_text.py
├── results/
├── reports/
└── presentation/
```

## Pokretanje

1. Otvoriti folder projekta u VS Code-u.
2. Otvoriti `notebooks/vscode_runner.ipynb`.
3. Izabrati `.venv` kernel.
4. Pokrenuti celije redom.

Notebook ima GPU proveru. Ako celija ne ispise `CUDA dostupna: True`, trening ne treba pokretati dok se ne izabere ispravan kernel.

Za instalaciju zavisnosti:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --upgrade --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install "fsspec==2025.3.0"
```

`requirements.txt` namerno ne instalira `torch`, da ne bi pregazio CUDA verziju obicnim CPU buildom.

## Smoke test

Smoke test fine-tuninga u notebooku koristi:

```text
facebook/wav2vec2-base
max_train_samples = 2
max_eval_samples = 1
skip_save = true
no_eval_during_training = true
```

To je samo provera da data loading, tokenizer, CTC labele, model i GPU trening rade. To nije rezultat za izvestaj.

## Rezultati

Numericki rezultati se ne izmisljaju. Fajlovi u `results/` nastaju tek nakon pokretanja evaluacije i treninga:

```text
metrics_*.json
predictions_*.csv
error_analysis_*.csv
```
