param(
    [string]$Python = "$env:USERPROFILE\.conda\envs\voice-recognize\python.exe",
    [string]$Output = "outputs\cuda_diagnostics.json",
    [switch]$MatmulSmoke,
    [switch]$AllowCpu
)

$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

if (-not (Test-Path $Python)) {
    Write-Error "Project Python executable not found: $Python. Create the voice-recognize env or pass -Python <PYTHON_EXE> explicitly."
    exit 2
}

$arguments = @("-m", "src.cuda_diagnostics", "--output", $Output)
if ($MatmulSmoke) {
    $arguments += "--matmul-smoke"
}
if ($AllowCpu) {
    $arguments += "--allow-cpu"
}

& $Python @arguments
exit $LASTEXITCODE
