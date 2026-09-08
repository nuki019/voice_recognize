param(
    [switch]$SkipGpu,
    [switch]$FinalizeOnly,
    [string]$Python = $(if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "C:\Users\wfy\.conda\envs\voice-recognize\python.exe" })
)

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python"
}

if ($FinalizeOnly) {
    & $Python "tools\r2g3_failover_campaign.py" --ingest-known --finalize-docker
    if ($LASTEXITCODE -ne 0) { throw "finalize-docker failed: $LASTEXITCODE" }
    exit 0
}

& $Python "tools\r2g3_failover_campaign.py" --ingest-known
if ($LASTEXITCODE -ne 0) { throw "ingest-known failed: $LASTEXITCODE" }

if (-not $SkipGpu) {
    & $Python "tools\r2g3_failover_campaign.py" --run
    if ($LASTEXITCODE -ne 0) { throw "campaign run failed: $LASTEXITCODE" }
}

& $Python "tools\r2g3_failover_campaign.py" --finalize-docker
if ($LASTEXITCODE -ne 0) { throw "finalize-docker failed: $LASTEXITCODE" }
