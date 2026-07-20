# Uputstvo za koriscenje koda

## 1. Okruzenje

Kod je prilagodjen za lokalno pokretanje iz Visual Studio Code-a na Windows-u. Za trening je preporucen NVIDIA GPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --upgrade --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install "fsspec==2025.3.0"
```

`requirements.txt` namerno ne instalira `torch`, da ne bi pregazio CUDA verziju obicnim CPU buildom.

Glavni runner je:

```text
notebooks/vscode_runner.ipynb
```

U VS Code-u treba izabrati `.venv` kernel. GPU provera u notebooku mora da ispise `CUDA dostupna: True`.

## 2. Dataset

Common Voice za srpski se koristi iz lokalno raspakovanog Mozilla downloada. Kod radi sa standardnim Common Voice TSV fajlovima i ne zavisi od tacnog broja verzije.

U trenutnom projektu finalni split po govornicima nalazi se u:

```text
results/speaker_split/
```

Taj folder sadrzi:

```text
train.tsv
dev.tsv
test.tsv
selected_speakers.csv
split_summary.json
clips_dir.txt
```

`clips_dir.txt` pokazuje gde su stvarni audio fajlovi.

## 3. Modeli

Koriste se dva tipa modela.

Baseline ASR model:

```text
facebook/mms-1b-all
```

On je vec treniran za ASR i koristi se za baseline evaluaciju pre adaptacije.

Osnovni pretrained modeli za adaptaciju:

```text
facebook/wav2vec2-base
facebook/wav2vec2-xls-r-300m
```

Za smoke test se moze koristiti `facebook/wav2vec2-base`, ali trenutna puna adaptacija koristi `facebook/wav2vec2-xls-r-300m`, jer je multilingual i smisleniji za srpski.

Osnovni pretrained modeli nemaju gotov ASR tokenizer za srpski. Zato `src/train_adapt.py` u `--processor-mode ctc` rezimu pravi srpski karakter CTC vokabular iz train/dev transkripcija pomocu `src/ctc_processor.py`.

## 4. Evaluacija baseline ASR modela

Smoke evaluacija:

```bash
python -m src.evaluate_model --model-name facebook/mms-1b-all --split test --max-samples 4 --batch-size 2 --output-prefix baseline_speaker_smoke --target-lang srp-script_latin --cv-data-dir results/speaker_split --require-cuda
```

Puna baseline evaluacija:

```bash
python -m src.evaluate_model --model-name facebook/mms-1b-all --split test --batch-size 2 --output-prefix baseline_speaker_test --target-lang srp-script_latin --cv-data-dir results/speaker_split --require-cuda
```

Rezultati se cuvaju u:

```text
results/metrics_baseline_speaker_test.json
results/predictions_baseline_speaker_test.csv
results/error_analysis_baseline_speaker_test.csv
```

## 5. Smoke fine-tuning osnovnog Wav2Vec2 modela

Smoke test je samo tehnicka provera da rade:

- ucitavanje train/dev splitova,
- izbacivanje test govornika,
- pravljenje srpskog CTC tokenizera,
- priprema audio ulaza i CTC labela,
- GPU trening.

Komanda:

```bash
python -m src.train_adapt --base-model facebook/wav2vec2-base --processor-mode ctc --selected-speakers results/speaker_split/selected_speakers.csv --train-split train --eval-split validation --max-train-samples 2 --max-eval-samples 1 --num-train-epochs 1 --per-device-train-batch-size 1 --per-device-eval-batch-size 1 --gradient-accumulation-steps 1 --logging-steps 1 --eval-steps 100000 --save-steps 100000 --warmup-steps 0 --cv-data-dir results/speaker_split --output-dir results/adapted_model_smoke --require-cuda --skip-save --no-eval-during-training
```

Smoke test ne cuva model i ne predstavlja rezultat za izvestaj. Mixed precision `fp16` je podrazumevano iskljucen zbog stabilnosti CTC treninga; moze se ukljuciti rucno opcijom `--fp16`.

## 6. Puni fine-tuning

Razvojni trening sa manjim modelom:

```bash
python -m src.train_adapt --base-model facebook/wav2vec2-xls-r-300m --processor-mode ctc --selected-speakers results/speaker_split/selected_speakers.csv --train-split train --eval-split validation --num-train-epochs 10 --per-device-train-batch-size 2 --per-device-eval-batch-size 2 --gradient-accumulation-steps 8 --logging-steps 25 --eval-steps 250 --save-steps 250 --learning-rate 1e-4 --warmup-steps 500 --cv-data-dir results/speaker_split --output-dir results/adapted_model --require-cuda
```

Za veci model promeniti samo:

```text
--base-model facebook/wav2vec2-xls-r-300m
```

Trening izbacuje test govornike preko:

```python
filter_by_selected_speakers(dataset, selected_speakers, keep_selected=False)
```

Sacuvani model i processor nalaze se u:

```text
results/adapted_model/
```

## 7. Evaluacija adaptiranog modela

```bash
python -m src.evaluate_model --model-name results/adapted_model --split test --batch-size 8 --output-prefix adapted_speaker_test --target-lang "" --cv-data-dir results/speaker_split --require-cuda
```

Ovo evaluira adaptirani model na test splitu koji sadrzi izabranih 30 govornika.

## 8. Veza arhitekture i implementacije

| Teorijski deo | Implementacija |
|---|---|
| Feature encoder `f: X -> Z` | konvolucioni feature extractor unutar `Wav2Vec2Model` |
| Transformer context network `g: Z -> C` | encoder slojevi unutar `Wav2Vec2Model` |
| Kvantizacija | `Wav2Vec2ForPreTraining`, koristi se u self-supervised pretraining fazi |
| Kontrastivni loss | `Wav2Vec2ForPreTraining` |
| Diversity loss | deo pretraining ciljne funkcije |
| ASR linearni izlaz | `lm_head` u `Wav2Vec2ForCTC` |
| CTC loss | racuna se u `Wav2Vec2ForCTC.forward` kada postoje `labels` |
| Srpski tokenizer | `src/ctc_processor.py` |
| Trening petlja | `Trainer` u `src/train_adapt.py` |

Za osnovni pretrained model kod pravi novi karakter CTC vokabular. Zatim se model inicijalizuje kao:

```python
model = Wav2Vec2ForCTC.from_pretrained(
    base_model,
    vocab_size=len(processor.tokenizer),
    pad_token_id=processor.tokenizer.pad_token_id,
    ctc_loss_reduction="mean",
    ignore_mismatched_sizes=True,
)
```

Data collator postavlja padding labela na `-100`, sto CTC loss ignorise.

## 9. Generisani fajlovi

Nakon pokretanja ocekuju se:

```text
results/metrics_*.json
results/predictions_*.csv
results/error_analysis_*.csv
results/adapted_model/
```

Numericke rezultate u izvestaj unositi tek nakon stvarnog izvrsavanja evaluacije.
