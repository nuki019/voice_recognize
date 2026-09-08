$ErrorActionPreference = "Stop"
$Root = (Resolve-Path $PSScriptRoot).Path
$required = @("README.md", "demo_run_test.sh", "demo.sh", "run_test.py", "runtime/r2g4_runtime.py", "generate_model_inventory.py", "config/submission_r2g4.json", "model/model_manifest.json", "model/model_inventory.generated.json", "compatibility/r2g3_selection_receipt.json", "compatibility/r2g3_online_shadow_status.json", "compatibility/r2g3_gpu_smoke_receipt.json", "compatibility/package_verification_receipt.json", "Dockerfile", "requirements-lock.txt")
foreach ($name in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $Root $name) -PathType Leaf)) { throw "missing package file: $name" }
}
$requiredPdfs = @("参赛方案说明.pdf", "参赛报名表.pdf")
foreach ($name in $requiredPdfs) {
    if (-not (Test-Path -LiteralPath (Join-Path $Root ("doc/" + $name)) -PathType Leaf)) {
        throw "missing package PDF: doc/$name"
    }
}
$pdfs = @(Get-ChildItem -LiteralPath (Join-Path $Root "doc") -File -Filter "*.pdf")
if ($pdfs.Count -ne $requiredPdfs.Count) {
    throw "expected exactly $($requiredPdfs.Count) PDFs under doc/; found $($pdfs.Count)"
}
$modelDirs = @("clearvoice_runtime", "campp", "eres2netv2", "sensevoice", "paraformer", "firered_code", "firered_model")
foreach ($name in $modelDirs) {
    if (-not (Test-Path -LiteralPath (Join-Path $Root ("model/" + $name)) -PathType Container)) { throw "missing staged model directory: $name" }
}
$metadataDirs = @(Get-ChildItem -LiteralPath (Join-Path $Root "model") -Recurse -Directory -Force | Where-Object { $_.Name -in @(".git", "__pycache__") })
if ($metadataDirs.Count -gt 0) { throw "model staging contains excluded metadata/cache directories: $($metadataDirs[0].FullName)" }
$inventory = Get-Content -Raw -LiteralPath (Join-Path $Root "model/model_inventory.generated.json") | ConvertFrom-Json
if ([int]$inventory.file_count -le 0 -or [int64]$inventory.total_bytes -le 0) { throw "model inventory is empty" }
$inventoryRoot = Join-Path $Root "model"
$actualBytes = [int64]0
foreach ($entry in @($inventory.files)) {
    $relative = ([string]$entry.path).Replace('/', [System.IO.Path]::DirectorySeparatorChar)
    $modelFile = Join-Path $inventoryRoot $relative
    if (-not (Test-Path -LiteralPath $modelFile -PathType Leaf)) { throw "missing inventory file: $relative" }
    $actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $modelFile).Hash.ToUpperInvariant()
    if ($actualHash -ne ([string]$entry.sha256).ToUpperInvariant()) { throw "model SHA256 mismatch: $relative" }
    $actualBytes += [int64](Get-Item -LiteralPath $modelFile).Length
}
if ($actualBytes -ne [int64]$inventory.total_bytes) { throw "model inventory byte total drift" }
if (@($inventory.files).Count -ne [int]$inventory.file_count) { throw "model inventory file count drift" }
$excludedInventoryFiles = @($inventory.files | Where-Object {
    $path = ([string]$_.path).Replace('\', '/')
    $path -match "(^|/)\.git(/|$)" -or $path -match "(^|/)__pycache__(/|$)" -or
    $path -match "(^|/)model_manifest\.json$" -or $path -match "(^|/)model_inventory\.generated\.json$"
})
if ($excludedInventoryFiles.Count -gt 0) {
    throw "model inventory contains excluded cache metadata"
}
$forbidden = @("commands_from_dev.txt")
foreach ($name in @("run_test.py", "runtime/r2g4_runtime.py", "config/submission_r2g4.json", "Dockerfile")) {
    $text = Get-Content -Raw -LiteralPath (Join-Path $Root $name)
    foreach ($token in $forbidden) { if ($text.Contains($token)) { throw "forbidden token $token in $name" } }
}
$python = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }
& $python -m py_compile (Join-Path $Root "run_test.py") (Join-Path $Root "runtime/r2g4_runtime.py")
if ($LASTEXITCODE -ne 0) { throw "py_compile failed" }
Push-Location $Root
try {
    # Git Bash does not understand a raw PowerShell C:\ path.  Run all shell
    # checks from the package directory and pass relative paths.
    & bash -n "demo_run_test.sh"
    if ($LASTEXITCODE -ne 0) { throw "demo_run_test.sh syntax failed" }
    & bash -n "build_image.sh"
    if ($LASTEXITCODE -ne 0) { throw "build_image.sh syntax failed" }
    & bash -n "verify_package.sh"
    if ($LASTEXITCODE -ne 0) { throw "verify_package.sh syntax failed" }
    & bash "demo_run_test.sh" "--smoke"
    if ($LASTEXITCODE -ne 0) { throw "demo smoke failed" }
} finally { Pop-Location }
Write-Host "package verification passed"
