<#
.SYNOPSIS
    One-command self-contained Windows release & Velopack installer builder for Wardex.

.DESCRIPTION
    1. Publishes Wardex.Desktop as --self-contained true -r win-x64.
    2. Stages ai_engine/, models/, apex_vision/ + plugins/theft_recognition_plugin/
       (from sibling ApexVision or VMClone), runtime_data/cameras.example.json,
       tools/record_training_data.py, and requirements.txt.
    3. Stages a relocatable portable Python runtime (embeddable Python + pip +
       onnxruntime-directml / onnxruntime / onnxruntime-gpu) so end users do not
       need Python, pip, or .NET installed.
    4. Runs `vpk pack` to produce Setup.exe, RELEASES, and .nupkg assets ready
       for GitHub Releases (https://github.com/kwincheah/wardex).

.EXAMPLE
    .\build_release.ps1 -RuntimeFlavor directml
    .\build_release.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [ValidateSet("directml", "cpu", "cuda")]
    [string]$RuntimeFlavor = "directml",
    [string]$ApexVisionDir = "",
    [string]$OutputDir = "dist\releases",
    [string]$StageDir = "dist\stage",
    [string]$PythonEmbedVersion = "3.12.10",
    [switch]$SkipPythonEnv,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Get-Location).Path
}
$DesktopCsproj = Join-Path $RepoRoot "src\Wardex.Desktop\Wardex.Desktop.csproj"

if ([string]::IsNullOrWhiteSpace($Version)) {
    [xml]$csprojXml = Get-Content -Path $DesktopCsproj -Raw
    $Version = ($csprojXml.Project.PropertyGroup.Version | Select-Object -First 1)
    if ([string]::IsNullOrWhiteSpace($Version)) {
        $Version = "1.0.0"
    }
}
$Version = $Version.Trim()

if ([string]::IsNullOrWhiteSpace($ApexVisionDir)) {
    $parentDir = Split-Path -Parent $RepoRoot
    foreach ($candidateName in @("ApexVision", "VMClone")) {
        $cand = Join-Path $parentDir $candidateName
        if ((Test-Path (Join-Path $cand "apex_vision\sdk\__init__.py")) -or (Test-Path (Join-Path $cand "apex_vision\__init__.py"))) {
            $ApexVisionDir = $cand
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($ApexVisionDir) -or (-not (Test-Path (Join-Path $ApexVisionDir "apex_vision\sdk\__init__.py")) -and -not (Test-Path (Join-Path $ApexVisionDir "apex_vision\__init__.py")))) {
    throw "Could not locate ApexVision (expected apex_vision\sdk\__init__.py in -ApexVisionDir or sibling ApexVision / VMClone)."
}

$PluginSrc = Join-Path $ApexVisionDir "plugins\theft_recognition_plugin"
if (-not (Test-Path $PluginSrc)) {
    throw "Could not locate theft_recognition_plugin at '$PluginSrc'."
}

$StageFull = if ([System.IO.Path]::IsPathRooted($StageDir)) { $StageDir } else { Join-Path $RepoRoot $StageDir }
$OutputFull = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $RepoRoot $OutputDir }
$CacheDir = Join-Path $RepoRoot "dist\cache"

Write-Host "=== Wardex Release Build ===" -ForegroundColor Cyan
Write-Host "Version       : $Version"
Write-Host "RuntimeFlavor : $RuntimeFlavor"
Write-Host "ApexVisionDir : $ApexVisionDir"
Write-Host "StageDir      : $StageFull"
Write-Host "OutputDir     : $OutputFull"
Write-Host "DryRun        : $DryRun"

# 1. Clean & prepare stage directory
if (Test-Path $StageFull) {
    Remove-Item -Path $StageFull -Recurse -Force
}
New-Item -ItemType Directory -Path $StageFull -Force | Out-Null
New-Item -ItemType Directory -Path $OutputFull -Force | Out-Null

# 2. Publish Wardex.Desktop self-contained win-x64
Write-Host "`n[1/4] Publishing Wardex.Desktop (self-contained win-x64)..." -ForegroundColor Yellow
$publishArgs = @(
    "publish", $DesktopCsproj,
    "-c", "Release",
    "-r", "win-x64",
    "--self-contained", "true",
    "-p:Version=$Version",
    "-p:InformationalVersion=$Version",
    "-o", $StageFull
)
& dotnet @publishArgs
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish failed with exit code $LASTEXITCODE"
}

# 3. Stage ai_engine/, models/, apex_vision/, plugins/, example config, tools
Write-Host "`n[2/4] Staging AI engine, models, ApexVision SDK & plugin..." -ForegroundColor Yellow

function Copy-CleanTree {
    param([string]$Source, [string]$Destination)
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    & robocopy $Source $Destination /E /XD __pycache__ .pytest_cache .git /XF *.pyc *.pyo | Out-Null
    if ($LASTEXITCODE -gt 7) {
        throw "robocopy failed ($LASTEXITCODE) copying '$Source' -> '$Destination'"
    }
}

Copy-CleanTree -Source (Join-Path $RepoRoot "ai_engine") -Destination (Join-Path $StageFull "ai_engine")
Copy-CleanTree -Source (Join-Path $RepoRoot "models") -Destination (Join-Path $StageFull "models")
Copy-CleanTree -Source (Join-Path $ApexVisionDir "apex_vision") -Destination (Join-Path $StageFull "apex_vision")
Copy-CleanTree -Source $PluginSrc -Destination (Join-Path $StageFull "plugins\theft_recognition_plugin")

$StageRuntimeDir = Join-Path $StageFull "runtime_data"
New-Item -ItemType Directory -Path $StageRuntimeDir -Force | Out-Null
$ExampleCamSrc = Join-Path $RepoRoot "runtime_data\cameras.example.json"
if (Test-Path $ExampleCamSrc) {
    Copy-Item -Path $ExampleCamSrc -Destination (Join-Path $StageRuntimeDir "cameras.example.json") -Force
}

$ReqSrc = Join-Path $RepoRoot "requirements.txt"
if (Test-Path $ReqSrc) {
    Copy-Item -Path $ReqSrc -Destination (Join-Path $StageFull "requirements.txt") -Force
}

$RecorderSrc = Join-Path $RepoRoot "tools\record_training_data.py"
if (Test-Path $RecorderSrc) {
    New-Item -ItemType Directory -Path (Join-Path $StageFull "tools") -Force | Out-Null
    Copy-Item -Path $RecorderSrc -Destination (Join-Path $StageFull "tools\record_training_data.py") -Force
}

# Safety guard: never leak live user data, secrets, DBs, or evidence into packaged installer
$forbidden = @(
    "runtime_data\cameras.json",
    "runtime_data\wardex.db",
    "runtime_data\wardex.apex",
    "runtime_data\evidence",
    "runtime_data\logs",
    "runtime_data\vlm_audit"
)
foreach ($rel in $forbidden) {
    $checkPath = Join-Path $StageFull $rel
    if (Test-Path $checkPath) {
        throw "SECURITY GUARD FAILURE: Mutable user data '$rel' was staged into '$StageFull'!"
    }
}

# 4. Stage relocatable portable Python runtime
Write-Host "`n[3/4] Preparing relocatable Python runtime ($RuntimeFlavor)..." -ForegroundColor Yellow
$ortPkg = switch ($RuntimeFlavor) {
    "directml" { "onnxruntime-directml>=1.18.0" }
    "cuda"     { "onnxruntime-gpu>=1.18.0" }
    default    { "onnxruntime>=1.18.0" }
}

$reqLines = Get-Content -Path $ReqSrc | Where-Object { $_ -notmatch '^\s*#' -and $_ -notmatch '^\s*pytest' -and $_.Trim() -ne '' }
$bundleReqLines = foreach ($line in $reqLines) {
    if ($line -match '^\s*onnxruntime') { $ortPkg } else { $line }
}
$BundleReqPath = Join-Path $StageFull "requirements.bundle.txt"
$bundleReqLines | Set-Content -Path $BundleReqPath -Encoding UTF8

$PythonStageDir = Join-Path $StageFull "python"
if ($DryRun -or $SkipPythonEnv) {
    Write-Host "  Skipping embeddable Python download/pip install (DryRun=$DryRun, SkipPythonEnv=$SkipPythonEnv)." -ForegroundColor DarkGray
    Write-Host "  Target portable runtime: $PythonStageDir\python.exe ($ortPkg)" -ForegroundColor DarkGray
}
else {
    New-Item -ItemType Directory -Path $CacheDir -Force | Out-Null
    $embedZipName = "python-$PythonEmbedVersion-embed-amd64.zip"
    $embedZipPath = Join-Path $CacheDir $embedZipName
    if (-not (Test-Path $embedZipPath)) {
        $embedUrl = "https://www.python.org/ftp/python/$PythonEmbedVersion/$embedZipName"
        Write-Host "  Downloading $embedUrl..."
        Invoke-WebRequest -Uri $embedUrl -OutFile $embedZipPath
    }

    New-Item -ItemType Directory -Path $PythonStageDir -Force | Out-Null
    Expand-Archive -Path $embedZipPath -DestinationPath $PythonStageDir -Force

    # Enable site-packages and parent app root in python3xx._pth
    $pthFile = Get-ChildItem -Path $PythonStageDir -Filter "python*._pth" | Select-Object -First 1
    if ($null -eq $pthFile) {
        throw "Could not find python*._pth inside $PythonStageDir"
    }
    $pthContent = Get-Content -Path $pthFile.FullName
    $pthUpdated = $pthContent | ForEach-Object { $_ -replace '^\s*#\s*import site', 'import site' }
    if ($pthUpdated -notcontains "..") {
        $pthUpdated = @("..") + $pthUpdated
    }
    $pthUpdated | Set-Content -Path $pthFile.FullName -Encoding ASCII

    $getPipPath = Join-Path $CacheDir "get-pip.py"
    if (-not (Test-Path $getPipPath)) {
        Write-Host "  Downloading get-pip.py..."
        Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPipPath
    }

    $pyExe = Join-Path $PythonStageDir "python.exe"
    $prevNoUserSite = $env:PYTHONNOUSERSITE
    $env:PYTHONNOUSERSITE = "1"
    try {
        & $pyExe -s $getPipPath --no-warn-script-location
        if ($LASTEXITCODE -ne 0) { throw "get-pip.py failed ($LASTEXITCODE)" }

        & $pyExe -s -m pip install --no-cache-dir --no-warn-script-location --ignore-installed -r $BundleReqPath
        if ($LASTEXITCODE -ne 0) { throw "pip install failed ($LASTEXITCODE)" }

        Get-ChildItem -Path $PythonStageDir -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

        & $pyExe -s -c "import fastapi, uvicorn, cv2, onnxruntime, ultralytics, ai_engine.config, apex_vision.sdk; print('Portable Python OK:', onnxruntime.get_available_providers(), 'ultralytics:', ultralytics.__file__)"
        if ($LASTEXITCODE -ne 0) { throw "Portable Python smoke check failed ($LASTEXITCODE)" }
    }
    finally {
        $env:PYTHONNOUSERSITE = $prevNoUserSite
    }
}

# 5. Validate critical staged artifacts & run Velopack vpk pack
Write-Host "`n[4/4] Packaging with Velopack (vpk pack)..." -ForegroundColor Yellow

$requiredStaged = @(
    "Wardex.Desktop.exe",
    "ai_engine\main.py",
    "models\yolo11n-pose.onnx",
    "models\yolo11n.onnx",
    "apex_vision\sdk\__init__.py",
    "plugins\theft_recognition_plugin\__init__.py",
    "runtime_data\cameras.example.json",
    "requirements.bundle.txt"
)
foreach ($req in $requiredStaged) {
    $full = Join-Path $StageFull $req
    if (-not (Test-Path $full)) {
        throw "Missing required staged artifact: $full"
    }
}

$stagedFiles = Get-ChildItem -Path $StageFull -Recurse -File
$totalMb = [Math]::Round(($stagedFiles | Measure-Object -Property Length -Sum).Sum / 1MB, 2)
Write-Host "  Staged $($stagedFiles.Count) files ($totalMb MB total)."

$vpkArgs = @(
    "pack",
    "--packId", "Wardex",
    "--packVersion", $Version,
    "--packDir", $StageFull,
    "--mainExe", "Wardex.Desktop.exe",
    "--outputDir", $OutputFull,
    "--runtime", "win-x64",
    "--packTitle", "Wardex",
    "--icon", (Join-Path $RepoRoot "src\Wardex.Desktop\Assets\wardex.ico"),
    "--packAuthors", "Wardex"
)

if ($DryRun) {
    Write-Host "  [DRY RUN] Verified self-contained publish & staging layout." -ForegroundColor Green
    Write-Host "  [DRY RUN] Command: vpk $($vpkArgs -join ' ')" -ForegroundColor Green
    Write-Host "  [DRY RUN] Expected GitHub Release assets: Wardex-win-Setup.exe, RELEASES, Wardex-$Version-full.nupkg" -ForegroundColor Green
    exit 0
}

$vpkCmd = Get-Command vpk -ErrorAction SilentlyContinue
if ($null -eq $vpkCmd) {
    Write-Host "  'vpk' CLI not found on PATH; installing globally via dotnet tool..." -ForegroundColor Yellow
    & dotnet tool install -g vpk
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install vpk CLI. Install manually with: dotnet tool install -g vpk"
    }
}

& vpk @vpkArgs
if ($LASTEXITCODE -ne 0) {
    throw "vpk pack failed with exit code $LASTEXITCODE"
}

Write-Host "`nRelease assets created in: $OutputFull" -ForegroundColor Green
Get-ChildItem -Path $OutputFull | Format-Table Name, Length, LastWriteTime -AutoSize
