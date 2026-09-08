param(
    [string]$ApplicantName = $(if ($env:APPLICANT_NAME) { $env:APPLICANT_NAME } else { "applicant" }),
    [string]$ModelRoot = $(if ($env:MODEL_ROOT) { $env:MODEL_ROOT } else { "" }),
    [string]$ImageTag = $(if ($env:IMAGE_TAG) { $env:IMAGE_TAG } else { "r2g3-track:20260825" }),
    [switch]$SkipSave
)

$ErrorActionPreference = "Stop"
$PackageRoot = (Resolve-Path (Join-Path $PSScriptRoot ".")).Path
$required = @("clearvoice_runtime", "campp", "eres2netv2", "sensevoice", "paraformer", "firered_code", "firered_model")
$stageRoot = Join-Path $PackageRoot "model"
$stageRootFull = [System.IO.Path]::GetFullPath($stageRoot).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
$reuseStaged = [string]::IsNullOrWhiteSpace($ModelRoot)
if ($reuseStaged) {
    $ModelRoot = $stageRootFull
} else {
    $ModelRoot = (Resolve-Path $ModelRoot).Path
}
$modelRootFull = [System.IO.Path]::GetFullPath($ModelRoot).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
$inventoryPath = Join-Path $stageRoot "model_inventory.generated.json"
if (Test-Path -LiteralPath $inventoryPath) { Remove-Item -LiteralPath $inventoryPath -Force }
foreach ($name in $required) {
    $source = Join-Path $ModelRoot $name
    if (-not (Test-Path -LiteralPath $source -PathType Container)) {
        throw "Missing staged model directory: $source"
    }
    if (-not $reuseStaged) {
        $destination = Join-Path $stageRoot $name
        $destinationFull = [System.IO.Path]::GetFullPath($destination)
        if (-not $destinationFull.StartsWith($stageRootFull + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove a path outside model staging root: $destinationFull"
        }
        if ($modelRootFull -eq $stageRootFull -or $modelRootFull.StartsWith($stageRootFull + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "MODEL_ROOT must not be the package model directory when explicit staging is requested"
        }
        if (Test-Path -LiteralPath $destination) { Remove-Item -LiteralPath $destination -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $destination | Out-Null
        robocopy $source $destination /E /COPY:DAT /DCOPY:DAT /XD .git __pycache__ /R:1 /W:1 /NFL /NDL /NJH /NJS | Out-Null
        if ($LASTEXITCODE -gt 7) { throw "robocopy failed for ${name}: $LASTEXITCODE" }
    }
}

$python = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }
& $python (Join-Path $PackageRoot "generate_model_inventory.py") $stageRoot
if ($LASTEXITCODE -ne 0) { throw "model inventory generation failed" }

docker build --pull=false -t $ImageTag $PackageRoot
if ($LASTEXITCODE -ne 0) { throw "docker build failed with exit code $LASTEXITCODE" }
if (-not $SkipSave) {
    $tarPath = Join-Path $PackageRoot ("{0}.tar" -f $ApplicantName)
    docker save -o $tarPath $ImageTag
    if ($LASTEXITCODE -ne 0) { throw "docker save failed with exit code $LASTEXITCODE" }
    Write-Host "saved=$tarPath"
}
Write-Host "image=$ImageTag"
Write-Host ("docker save -o {0}.tar {1}" -f $ApplicantName, $ImageTag)
