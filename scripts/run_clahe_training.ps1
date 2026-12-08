# run_clahe_training.ps1
# ======================
# Wait for the original-image retrain to finish, then train the CLAHE model.
#
# Both runs write into "models/" and "outputs/", so they must not overlap:
# the training script writes the *shared* "models/preprocessing_config.json"
# at the end of a run, and a second run would overwrite it mid-flight.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/run_clahe_training.ps1

param(
    [int]$OrigRunPid = 0,
    [int]$Epochs = 24,
    [int]$BatchSize = 8,
    [double]$LearningRate = 0.001,
    [int]$EarlyStopping = 6,
    [int]$Seed = 42,
    [string]$RunName = "unet_clahe",
    [string]$Processed = "clahe_dataset"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "The virtual environment was not found at $Python"
}

# ---------------------------------------------------------------------------
# 1. Wait for the original retrain
# ---------------------------------------------------------------------------
if ($OrigRunPid -gt 0) {
    Write-Output "Waiting for the original retrain (PID $OrigRunPid) ..."
    while (Get-Process -Id $OrigRunPid -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 20
    }
    Write-Output "The original retrain has finished."
}

# The CLAHE training reads the enhanced frames from disk - they must not be
# enhanced a second time by the loader.
$TrainArgs = @(
    "src\train.py",
    "--run-name", $RunName,
    "--processed", $Processed,
    "--epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--image-size", "128", "128",
    "--learning-rate", "$LearningRate",
    "--early-stopping", "$EarlyStopping",
    "--seed", "$Seed",
    "--enhancement", "clahe",
    "--enhancement-preapplied"
)

$OutLog = Join-Path $Root "outputs\logs\${RunName}_out.log"
$ErrLog = Join-Path $Root "outputs\logs\${RunName}_err.log"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutLog) | Out-Null

Write-Output "Starting the CLAHE training: $RunName"
$process = Start-Process -FilePath $Python -ArgumentList $TrainArgs `
    -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog `
    -PassThru -WindowStyle Hidden
Write-Output "PID=$($process.Id)"
Write-Output "log: $OutLog"
