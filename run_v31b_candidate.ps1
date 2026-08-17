param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,
    [Parameter(Mandatory = $true)]
    [string]$InputJsonl,
    [Parameter(Mandatory = $true)]
    [string]$Output,
    [string]$WorkDir = "outputs\v31b_joint_runtime",
    [string]$Python = "$env:USERPROFILE\.conda\envs\voice-recognize\python.exe",
    [int]$Limit = 0,
    [switch]$VerifyFireRedHashes
)

$arguments = @(
    "-m", "src.v31b_joint_infer",
    "--data-root", $DataRoot,
    "--input-jsonl", $InputJsonl,
    "--output", $Output,
    "--work-dir", $WorkDir,
    "--python", $Python
)

if ($Limit -gt 0) {
    $arguments += @("--limit", "$Limit")
}

if ($VerifyFireRedHashes) {
    $arguments += "--verify-firered-hashes"
}

& $Python @arguments
exit $LASTEXITCODE
