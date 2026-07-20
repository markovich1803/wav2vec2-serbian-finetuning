param(
  [int]$SmokeSamples = 4,
  [string]$CvDataDir = "results/speaker_split",
  [string]$SelectedSpeakers = "results/speaker_split/selected_speakers.csv",
  [string]$BaselineModel = "facebook/mms-1b-all",
  [string]$BaseModel = "facebook/wav2vec2-xls-r-300m"
)

python -u -m src.evaluate_model `
  --model-name $BaselineModel `
  --split test `
  --max-samples $SmokeSamples `
  --batch-size 2 `
  --output-prefix baseline_smoke `
  --target-lang srp-script_latin `
  --cv-data-dir $CvDataDir `
  --require-cuda

python -u -m src.train_adapt `
  --base-model $BaseModel `
  --processor-mode ctc `
  --selected-speakers $SelectedSpeakers `
  --train-split train `
  --eval-split validation `
  --max-train-samples 2 `
  --max-eval-samples 1 `
  --num-train-epochs 1 `
  --per-device-train-batch-size 1 `
  --per-device-eval-batch-size 1 `
  --gradient-accumulation-steps 1 `
  --logging-steps 1 `
  --eval-steps 100000 `
  --save-steps 100000 `
  --warmup-steps 0 `
  --cv-data-dir $CvDataDir `
  --output-dir results/adapted_model_smoke `
  --require-cuda `
  --skip-save `
  --no-eval-during-training

if (Test-Path "results/adapted_model/config.json") {
  python -u -m src.evaluate_model `
    --model-name results/adapted_model `
    --split test `
    --max-samples $SmokeSamples `
    --batch-size 8 `
    --output-prefix adapted_smoke `
    --target-lang "" `
    --cv-data-dir $CvDataDir `
    --require-cuda
} else {
  Write-Host "Preskacem evaluaciju adaptiranog modela: results/adapted_model jos nije sacuvan."
}
