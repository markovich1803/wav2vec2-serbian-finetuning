param(
  [string]$SelectedSpeakers = "results/speaker_split/selected_speakers.csv",
  [string]$BaseModel = "facebook/wav2vec2-xls-r-300m",
  [string]$CvDataDir = "results/speaker_split",
  [string]$OutputDir = "results/adapted_model"
)

python -u -m src.train_adapt `
  --base-model $BaseModel `
  --processor-mode ctc `
  --selected-speakers $SelectedSpeakers `
  --train-split train `
  --eval-split validation `
  --num-train-epochs 10 `
  --per-device-train-batch-size 2 `
  --per-device-eval-batch-size 2 `
  --gradient-accumulation-steps 8 `
  --logging-steps 25 `
  --eval-steps 250 `
  --save-steps 250 `
  --learning-rate 1e-4 `
  --warmup-steps 500 `
  --cv-data-dir $CvDataDir `
  --output-dir $OutputDir `
  --require-cuda
