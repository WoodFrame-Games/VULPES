# Builds the full VULPES pipeline: tokenizer -> train -> GGUF -> sample -> llama.cpp check.
param(
    [int]$Steps = 0,
    [switch]$F32,
    [switch]$SkipLlamaCheck
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

cargo build --release -p vulpes-cli
$v = Join-Path $root "target\release\vulpes.exe"
New-Item -ItemType Directory -Force models | Out-Null

& $v tokenizer train --data data\ru_chat.txt --vocab 1024 --out models\ru.vbt

$trainArgs = @(
    "train", "--config", "configs\tiny-ru.kv",
    "--data", "data\ru_chat.txt",
    "--tokenizer", "models\ru.vbt",
    "--out", "models\tiny-ru.vpm"
)
if ($Steps -gt 0) { $trainArgs += @("--steps", "$Steps") }
& $v @trainArgs

$expArgs = @(
    "export-gguf",
    "--model", "models\tiny-ru.vpm",
    "--tokenizer", "models\ru.vbt",
    "--out", "models\tiny-ru.gguf"
)
if ($F32) { $expArgs += "--f32" }
& $v @expArgs

& $v generate --model models\tiny-ru.vpm --tokenizer models\ru.vbt --prompt "Привет! Кто ты?" --tokens 80

if (-not $SkipLlamaCheck -and (Test-Path "C:\Work\llama.cpp\build\bin\llama-cli.exe")) {
    Write-Host "`n--- llama.cpp loads the exported GGUF ---"
    cmd /c "chcp 65001 >nul && C:\Work\llama.cpp\build\bin\llama-cli.exe -m models\tiny-ru.gguf -p Привет! -n 40 --temp 0.2 --top-k 20 -st --no-warmup > models\llama_check.txt 2>&1"
    Get-Content models\llama_check.txt -Encoding UTF8 | Select-Object -Last 12
    Remove-Item models\llama_check.txt -ErrorAction SilentlyContinue
}
