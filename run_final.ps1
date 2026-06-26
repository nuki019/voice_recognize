param(
    [string]$DataRoot = "datasetA",
    [Parameter(Mandatory = $true)]
    [string]$InputJsonl,
    [string]$Output = "outputs\submission.json",
    [string]$ErrorCsv = "",
    [string]$Python = "$env:USERPROFILE\.conda\envs\voice-recognize\python.exe",
    [double]$RejectThreshold = 0.28,
    [bool]$UseLexicon = $true,
    [int]$Limit = 0,
    [switch]$WithLabel
)

$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$arguments = @(
    "-m", "src.infer",
    "--data-root", $DataRoot,
    "--input-jsonl", $InputJsonl,
    "--output", $Output,
    "--asr-backend", "funasr",
    "--asr-model", "iic/SenseVoiceSmall",
    "--speaker-backend", "funasr_campp",
    "--device", "cuda",
    "--vad-model", "fsmn-vad",
    "--merge-vad", "true",
    "--batch-size-s", "60",
    "--language", "zh",
    "--use-itn", "true",
    "--reject-threshold", "$RejectThreshold"
)

if ($ErrorCsv) {
    $arguments += @("--error-csv", $ErrorCsv)
}

if ($Limit -gt 0) {
    $arguments += @("--limit", "$Limit")
}

if ($UseLexicon) {
    $arguments += @("--command-lexicon-file", "configs\commands_from_dev.txt")
}

if ($WithLabel) {
    $arguments += "--with-label"
}

& $Python @arguments
