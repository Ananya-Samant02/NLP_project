# run.ps1 — convenience launcher
# Usage from project root (venv activated):
#   .\run.ps1 train_baseline
#   .\run.ps1 train_distilbert
#   .\run.ps1 evaluate
#   .\run.ps1 download
#   .\run.ps1 prepare
#   .\run.ps1 app

param([string]$cmd)

$py = ".\.venv\Scripts\python.exe"

switch ($cmd) {
    "download"        { & $py scripts/download_data.py }
    "prepare"         { & $py scripts/prepare_data.py }
    "train_baseline"  { & $py scripts/train_baseline.py }
    "train_distilbert"{ & $py scripts/train_distilbert.py }
    "evaluate"        { & $py scripts/evaluate.py }
    "app"             { & .\.venv\Scripts\streamlit.exe run frontend/app.py }
    "test"            { & $py -m pytest tests/ -v }
    default {
        Write-Host "Commands: download | prepare | train_baseline | train_distilbert | evaluate | app | test"
    }
}
