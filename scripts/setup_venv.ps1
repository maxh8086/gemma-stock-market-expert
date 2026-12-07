<#
.SYNOPSIS
Create or update the local .venv with Modal, Hugging Face Hub, audit, and telemetry UIs (TensorBoard, MLflow, Netron).
#>
param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoDir

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    & $PythonExe -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
Write-Host "Local LLMOps .venv ready (Modal + HF Hub + TensorBoard + MLflow + Netron)."
