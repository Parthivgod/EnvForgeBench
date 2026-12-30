$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot

$models = @(
    "openai/gpt-5.4-nano-2026-03-17",
    "google/gemini-3.1-flash-lite-preview",
    "google/gemini-3-flash-preview"
)

foreach ($model in $models) {
    Write-Output "START model=$model timestamp=$([DateTime]::UtcNow.ToString('o'))"
    & python experiments/five_seed_reeval.py run --model $model --execute
    if ($LASTEXITCODE -ne 0) {
        throw "five-seed PPO batch failed for $model with exit code $LASTEXITCODE"
    }
    Write-Output "COMPLETE model=$model timestamp=$([DateTime]::UtcNow.ToString('o'))"
}

& python experiments/five_seed_reeval.py report
if ($LASTEXITCODE -ne 0) {
    throw "five-seed PPO report failed with exit code $LASTEXITCODE"
}
Write-Output "COMPLETE report timestamp=$([DateTime]::UtcNow.ToString('o'))"
