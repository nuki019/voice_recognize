param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,
    [Parameter(Mandatory = $true)]
    [string]$InputJsonl,
    [string]$Output = "results\test_result_v36.json",
    [string]$RuntimeReport = "results\test_runtime_v36.json",
    [string]$WorkDir = "work\v36_submission",
    [string]$Python = "$env:USERPROFILE\.conda\envs\voice-recognize\python.exe",
    [int]$Limit = 0
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:MODELSCOPE_OFFLINE = "1"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$packageRoot = $PSScriptRoot
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python"
}

$arguments = @(
    "-m", "src.submission_v36_end_to_end",
    "--data-root", $DataRoot,
    "--input-jsonl", $InputJsonl,
    "--output", $Output,
    "--runtime-report", $RuntimeReport,
    "--work-dir", $WorkDir,
    "--sensevoice-model", (Join-Path $packageRoot "models\v5\SenseVoiceSmall"),
    "--vad-model", (Join-Path $packageRoot "models\v5\speech_fsmn_vad_zh-cn-16k-common-pytorch"),
    "--campp-model", (Join-Path $packageRoot "models\v5\speech_campplus_sv_zh-cn_16k-common"),
    "--firered-code-root", (Join-Path $packageRoot "third_party\FireRedASR2S"),
    "--firered-model", (Join-Path $packageRoot "models\firered"),
    "--qwen-model", (Join-Path $packageRoot "models\qwen\Qwen3.5-2B"),
    "--v5-calibrated-config", (Join-Path $packageRoot "configs\speaker_aware_v4_calibrated.yaml"),
    "--domain-entity-file", (Join-Path $packageRoot "configs\domain_entities.yaml"),
    "--device", "cuda:0"
)

if ($Limit -gt 0) {
    $arguments += @("--limit", "$Limit")
}

Push-Location $packageRoot
try {
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
