param(
    [string]$DataRoot = "datasetA",
    [Parameter(Mandatory = $true)]
    [string]$InputJsonl,
    [string]$Output = "outputs\submission.json",
    [string]$ErrorCsv = "",
    [string]$MetricFailureCsv = "",
    [string]$RuntimeReport = "",
    [string]$Python = "$env:USERPROFILE\.conda\envs\voice-recognize\python.exe",
    [ValidateSet("v5_post_block", "v42_balanced", "v2_safe", "v15_conditional_denoise_online", "static_threshold")]
    [string]$Profile = "v5_post_block",
    [double]$RejectThreshold = 0.28,
    [bool]$UseLexicon = $true,
    [int]$Limit = 0,
    [switch]$WithLabel,
    [switch]$ValidateSubmission,
    [string]$ValidationReport = "",
    [string]$PackageManifest = ""
)

$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$defaultPython = "$env:USERPROFILE\.conda\envs\voice-recognize\python.exe"
if (-not (Test-Path $Python)) {
    if ($Python -eq $defaultPython) {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) {
            Write-Error "Default Python not found at $defaultPython and no python command is available on PATH."
            exit 2
        }
        $Python = $pythonCommand.Source
    } else {
        Write-Error "Python executable not found: $Python"
        exit 2
    }
}

if ($PackageManifest) {
    if ($WithLabel) {
        Write-Error "-PackageManifest cannot be combined with -WithLabel; final package manifests require strict final JSON without local labels."
        exit 2
    }
    if (-not $RuntimeReport) {
        Write-Error "-PackageManifest requires -RuntimeReport."
        exit 2
    }
    if (-not $ValidationReport) {
        Write-Error "-PackageManifest requires -ValidationReport."
        exit 2
    }
    $ValidateSubmission = $true
}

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
    "--use-itn", "true"
)

switch ($Profile) {
    "v5_post_block" {
        $arguments += @(
            "--decision-policy", "calibrated_model",
            "--calibrated-model-config", "configs\speaker_aware_v4_calibrated.yaml",
            "--gray-zone-low", "0.22",
            "--gray-zone-high", "0.38",
            "--dynamic-gray-domain-threshold", "0.30",
            "--dynamic-high-domain-threshold", "0.0",
            "--dynamic-low-domain-threshold", "0.65",
            "--dynamic-allow-low-score-rescue", "true",
            "--dynamic-low-rescue-min-speaker-score", "0.14",
            "--dynamic-max-command-chars", "60",
            "--dynamic-min-unique-char-ratio", "0.30",
            "--segment-evidence", "true",
            "--audio-quality-features", "true",
            "--domain-grammar-correction", "true",
            "--domain-entity-file", "configs\domain_entities.yaml",
            "--post-asr-block-rule", "text_len>=11 AND segment_mean_score<=0.28"
        )
    }
    "v15_conditional_denoise_online" {
        $arguments += @(
            "--decision-policy", "calibrated_model",
            "--calibrated-model-config", "configs\speaker_aware_v4_calibrated.yaml",
            "--gray-zone-low", "0.22",
            "--gray-zone-high", "0.38",
            "--dynamic-gray-domain-threshold", "0.30",
            "--dynamic-high-domain-threshold", "0.0",
            "--dynamic-low-domain-threshold", "0.65",
            "--dynamic-allow-low-score-rescue", "true",
            "--dynamic-low-rescue-min-speaker-score", "0.14",
            "--dynamic-max-command-chars", "60",
            "--dynamic-min-unique-char-ratio", "0.30",
            "--segment-evidence", "true",
            "--audio-quality-features", "true",
            "--domain-grammar-correction", "true",
            "--domain-entity-file", "configs\domain_entities.yaml",
            "--post-asr-block-rule", "text_len>=11 AND segment_mean_score<=0.28",
            "--conditional-denoise-rerun", "true",
            "--conditional-denoise-rule", "post_blocked_snr_le",
            "--conditional-denoise-snr-threshold", "10",
            "--conditional-denoise-mode", "wiener_agc",
            "--conditional-denoise-output-dir", "outputs\conditional_denoise_online"
        )
    }
    "v42_balanced" {
        $arguments += @(
            "--decision-policy", "calibrated_model",
            "--calibrated-model-config", "configs\speaker_aware_v4_calibrated.yaml",
            "--gray-zone-low", "0.22",
            "--gray-zone-high", "0.38",
            "--dynamic-gray-domain-threshold", "0.30",
            "--dynamic-high-domain-threshold", "0.0",
            "--dynamic-low-domain-threshold", "0.65",
            "--dynamic-allow-low-score-rescue", "true",
            "--dynamic-low-rescue-min-speaker-score", "0.14",
            "--dynamic-max-command-chars", "60",
            "--dynamic-min-unique-char-ratio", "0.30",
            "--segment-evidence", "true",
            "--audio-quality-features", "true",
            "--domain-grammar-correction", "true",
            "--domain-entity-file", "configs\domain_entities.yaml"
        )
    }
    "v2_safe" {
        $arguments += @(
            "--decision-policy", "calibrated_dynamic",
            "--gray-zone-low", "0.22",
            "--gray-zone-high", "0.38",
            "--dynamic-gray-domain-threshold", "0.30",
            "--dynamic-high-domain-threshold", "0.0",
            "--dynamic-low-domain-threshold", "0.65",
            "--dynamic-allow-low-score-rescue", "true",
            "--dynamic-low-rescue-min-speaker-score", "0.14",
            "--dynamic-max-command-chars", "60",
            "--dynamic-min-unique-char-ratio", "0.30"
        )
    }
    "static_threshold" {
        $arguments += @("--reject-threshold", "$RejectThreshold")
    }
}

if ($UseLexicon) {
    $arguments += @(
        "--command-lexicon-file", "configs\commands_from_dev.txt",
        "--lexicon-apply-stage", "after_decision"
    )
}

if ($ErrorCsv) {
    $arguments += @("--error-csv", $ErrorCsv)
}

if ($WithLabel -and $ErrorCsv -and -not $MetricFailureCsv) {
    $errorDir = Split-Path -Parent $ErrorCsv
    $errorName = [System.IO.Path]::GetFileNameWithoutExtension($ErrorCsv)
    $failureName = "${errorName}_metric_failures.csv"
    if ($errorDir) {
        $MetricFailureCsv = Join-Path $errorDir $failureName
    } else {
        $MetricFailureCsv = $failureName
    }
}

if ($MetricFailureCsv) {
    $arguments += @("--metric-failure-csv", $MetricFailureCsv)
}

if ($RuntimeReport) {
    $arguments += @("--runtime-report", $RuntimeReport)
}

if ($Limit -gt 0) {
    $arguments += @("--limit", "$Limit")
}

if ($WithLabel) {
    $arguments += "--with-label"
}

& $Python @arguments

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if ($ValidateSubmission) {
    $validationArguments = @(
        "-m", "src.validate_submission",
        "--data-root", $DataRoot,
        "--input-jsonl", $InputJsonl,
        "--submission", $Output
    )

    if (-not $WithLabel) {
        $validationArguments += "--strict-final"
    }

    if ($Limit -gt 0) {
        $validationArguments += @("--limit", "$Limit")
    }

    if ($ValidationReport) {
        $validationArguments += @("--summary-output", $ValidationReport)
    }

    & $Python @validationArguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if ($PackageManifest) {
    $packageArguments = @(
        "-m", "src.package_submission",
        "--submission", $Output,
        "--runtime-report", $RuntimeReport,
        "--validation-report", $ValidationReport,
        "--output", $PackageManifest,
        "--profile", $Profile,
        "--data-root", $DataRoot,
        "--input-jsonl", $InputJsonl
    )

    & $Python @packageArguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
