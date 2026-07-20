param(
  [string]$ModelName = "facebook/mms-1b-all",
  [string]$Split = "test",
  [string]$OutputPrefix = "baseline",
  [int]$MaxSamples = 0
)

if ($MaxSamples -gt 0) {
  python -m src.evaluate_model --model-name $ModelName --split $Split --output-prefix $OutputPrefix --max-samples $MaxSamples
} else {
  python -m src.evaluate_model --model-name $ModelName --split $Split --output-prefix $OutputPrefix
}

