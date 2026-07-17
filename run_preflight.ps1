param(
    [string]$Python = "$env:USERPROFILE\.conda\envs\voice-recognize\python.exe",
    [string]$AuditOutput = "outputs\final_readiness_static_audit.json"
)

$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$preflightTemp = "C:\tmp\voice_recognize_preflight"
New-Item -ItemType Directory -Force -Path $preflightTemp > $null
$env:TEMP = $preflightTemp
$env:TMP = $preflightTemp
$env:TMPDIR = $preflightTemp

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

Write-Host "[1/6] compileall src"
& $Python -m compileall src
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[2/6] parse run_final.ps1"
$tokens = $null
$errors = $null
[System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path .\run_final.ps1),
    [ref]$tokens,
    [ref]$errors
) > $null
if ($errors.Count) {
    $errors | Format-List
    exit 1
}

Write-Host "[3/6] final submission schema smoke"
& $Python -m src.final_submission_schema_smoke
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[4/6] final package manifest smoke"
& $Python -m src.final_package_manifest_smoke
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[5/6] V23 FAQ compliance no-model smoke"
& $Python -m src.v23_faq_compliance smoke
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[6/6] final readiness static audit"
& $Python -m src.final_readiness_audit --output $AuditOutput
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "preflight ok: $AuditOutput"
