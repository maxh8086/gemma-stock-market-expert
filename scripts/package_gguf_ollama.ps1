<#
.SYNOPSIS
Section 4 SOP: Convert trained LoRA / merged model to GGUF using local llama.cpp,
quantize to Q4_K_M or IQ4_XS, and package into local Ollama.
#>
param(
    [string]$LlamaCppDir = "C:\Users\vaibh\Downloads\Projects\llama.cpp",
    [string]$BaseHfDir = "",
    [string]$LoraDir = ".\weights\gemma4_e4b_r16_lora",
    [string]$MergedDir = ".\weights\gemma4_e4b_merged",
    [string]$OutDir = ".\weights",
    [string]$ModelPrefix = "gemma-4-e4b-it-market-expert",
    [ValidateSet("Q4_K_M", "IQ4_XS")]
    [string]$Quant = "IQ4_XS",
    [string]$OllamaModelName = "gemma-4-e4b-it-market-expert:v1.0-iq4_xs",
    [string]$ImatrixFile = "",
    [string]$HfUser = "maxh8086",
    [string]$DatasetRev = "55cfb528becd22259ed4be7f0385c549356b66e4",
    [switch]$AdapterOnly,
    [switch]$PushToHf
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$QuantExe = Join-Path $LlamaCppDir "llama-b11712-bin-win-cuda-12.4-x64\llama-quantize.exe"
if (-not (Test-Path $QuantExe)) {
    throw "llama-quantize.exe not found at $QuantExe"
}

if ($AdapterOnly) {
    if (-not $BaseHfDir) {
        throw "Pass -BaseHfDir when using -AdapterOnly so convert_lora_to_gguf.py can read base config."
    }
    $LoraGguf = Join-Path $OutDir "$ModelPrefix-r16.gguf"
    python (Join-Path $LlamaCppDir "convert_lora_to_gguf.py") $LoraDir --base $BaseHfDir --outtype f16 --outfile $LoraGguf
    Write-Host "Exported LoRA GGUF: $LoraGguf"
    $ModelfileBody = @"
FROM hf.co/unsloth/gemma-4-E4B-it-GGUF:$Quant
ADAPTER $LoraGguf
PARAMETER num_gpu 99
PARAMETER temperature 0.0
"@
} else {
    $F16Gguf = Join-Path $OutDir "$ModelPrefix-f16.gguf"
    $QuantGguf = Join-Path $OutDir "$ModelPrefix-$Quant.gguf"
    python (Join-Path $LlamaCppDir "convert_hf_to_gguf.py") $MergedDir --outtype f16 --outfile $F16Gguf
    if ($ImatrixFile -and (Test-Path $ImatrixFile)) {
        & $QuantExe --imatrix $ImatrixFile $F16Gguf $QuantGguf $Quant
    } else {
        & $QuantExe $F16Gguf $QuantGguf $Quant
    }
    Write-Host "Quantized GGUF: $QuantGguf"
    $ModelfileBody = @"
FROM $QuantGguf
PARAMETER num_gpu 99
PARAMETER temperature 0.0
"@
}

$ModelfilePath = Join-Path $OutDir "Modelfile.generated"
Set-Content -Path $ModelfilePath -Value $ModelfileBody -Encoding UTF8

$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_NUM_PARALLEL = "1"

ollama create $OllamaModelName -f $ModelfilePath
Write-Host "Created Ollama model: $OllamaModelName"

if ($PushToHf) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    python (Join-Path $ScriptDir "hf_sync.py") model --hf-user $HfUser --path $OutDir --dataset-rev $DatasetRev --message "feat(weights): upload $ModelPrefix $Quant GGUF"
}
