# Install pre-built fast-llama.cpp binaries from GitHub Releases.
# Usage:
#   irm https://raw.githubusercontent.com/pmeenan/llama.cpp/fast/scripts/fast/install.ps1 | iex
#   $env:LLAMA_VERSION="fast-p2.5"; $env:LLAMA_BACKEND="cuda"; irm https://raw.githubusercontent.com/pmeenan/llama.cpp/fast/scripts/fast/install.ps1 | iex

param(
    [string]$Version = $env:LLAMA_VERSION,
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$Backend = $(if ($env:LLAMA_BACKEND) { $env:LLAMA_BACKEND } else { "auto" }),
    [ValidateSet("auto", "13.5", "12.4")]
    [string]$CudaVersion = $(if ($env:LLAMA_CUDA_VERSION) { $env:LLAMA_CUDA_VERSION } else { "auto" }),
    [string]$InstallDir = $(if ($env:LLAMA_INSTALL_DIR) { $env:LLAMA_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "fast-llama.cpp" }),
    [string]$Repo = $(if ($env:LLAMA_REPO) { $env:LLAMA_REPO } else { "pmeenan/llama.cpp" }),
    [switch]$NoCudart,
    [switch]$SkipChecksum,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Resolve-LatestVersion {
    param([string]$Repository)
    $url = "https://github.com/$Repository/releases/latest"
    $request = [System.Net.HttpWebRequest]::Create($url)
    $request.AllowAutoRedirect = $true
    $request.UserAgent = "fast-llama-installer"
    $response = $request.GetResponse()
    try {
        $finalUrl = $response.ResponseUri.AbsoluteUri
    } finally {
        $response.Close()
    }
    if ($finalUrl -match "/releases/tag/([^/?#]+)$") {
        return $Matches[1]
    }
    throw "Could not determine latest release for $Repository. Set -Version or `$env:LLAMA_VERSION explicitly."
}

function Get-Arch {
    $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant()
    switch ($arch) {
        "x64" { return "x64" }
        "arm64" { return "arm64" }
        default { throw "Unsupported Windows architecture: $arch" }
    }
}

function Get-NvidiaCudaVersion {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { return $null }
    $output = & $smi.Source 2>$null | Out-String
    if ($output -match "CUDA Version:\s*(\d+)\.(\d+)") {
        return [version]"$($Matches[1]).$($Matches[2])"
    }
    return $null
}

function Verify-Checksum {
    param(
        [string]$SumsPath,
        [string]$AssetName,
        [string]$FilePath
    )
    $expected = $null
    foreach ($line in Get-Content $SumsPath) {
        if ($line -match "^([0-9a-fA-F]{64})\s+\*?(.+)$") {
            if ($Matches[2].Trim() -eq $AssetName) {
                $expected = $Matches[1].ToLowerInvariant()
                break
            }
        }
    }
    if (-not $expected) {
        throw "Checksum for $AssetName not found in SHA256SUMS.txt"
    }
    $actual = (Get-FileHash -Path $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "Checksum mismatch for $AssetName (expected $expected, got $actual)"
    }
}

$arch = Get-Arch

if (-not $Version) {
    $Version = Resolve-LatestVersion -Repository $Repo
}

$driverCuda = Get-NvidiaCudaVersion
$resolvedBackend = $Backend
if ($resolvedBackend -eq "auto") {
    if ($driverCuda) {
        $resolvedBackend = "cuda"
    } else {
        $resolvedBackend = "cpu"
    }
}

$asset = $null
$cudartAsset = $null

if ($resolvedBackend -eq "cuda") {
    $resolvedCuda = $CudaVersion
    if ($resolvedCuda -eq "auto") {
        if ($arch -eq "arm64") {
            $resolvedCuda = "13.5"
        } elseif ($driverCuda -and $driverCuda -ge [version]"13.5") {
            $resolvedCuda = "13.5"
        } else {
            $resolvedCuda = "12.4"
        }
    } elseif ($arch -eq "arm64" -and $resolvedCuda -ne "13.5") {
        throw "Windows arm64 CUDA releases only support -CudaVersion 13.5"
    }

    $asset = "llama-$Version-bin-win-cuda-$resolvedCuda-$arch.zip"
    if (-not $NoCudart) {
        $cudartAsset = "cudart-llama-$Version-bin-win-cuda-$resolvedCuda-$arch.zip"
    }
} else {
    $asset = "llama-$Version-bin-win-cpu-$arch.zip"
}

$baseUrl = "https://github.com/$Repo/releases/download/$Version"
$assetUrl = "$baseUrl/$asset"
$cudartUrl = if ($cudartAsset) { "$baseUrl/$cudartAsset" } else { $null }

Write-Host "Repository:  $Repo"
Write-Host "Release:     $Version"
Write-Host "Platform:    windows/$arch ($resolvedBackend)"
Write-Host "Archive:     $assetUrl"
if ($cudartUrl) {
    Write-Host "CUDA DLLs:   $cudartUrl"
}
Write-Host "Install dir: $InstallDir"

if ($DryRun) {
    return
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("fast-llama-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    $assetPath = Join-Path $tmpDir $asset
    Write-Host "Downloading $asset..."
    Invoke-WebRequest -Uri $assetUrl -OutFile $assetPath -UseBasicParsing

    $cudartPath = $null
    if ($cudartAsset) {
        $cudartPath = Join-Path $tmpDir $cudartAsset
        Write-Host "Downloading $cudartAsset..."
        Invoke-WebRequest -Uri $cudartUrl -OutFile $cudartPath -UseBasicParsing
    }

    if (-not $SkipChecksum) {
        Write-Host "Verifying SHA-256 checksums..."
        $sumsPath = Join-Path $tmpDir "SHA256SUMS.txt"
        Invoke-WebRequest -Uri "$baseUrl/SHA256SUMS.txt" -OutFile $sumsPath -UseBasicParsing
        Verify-Checksum -SumsPath $sumsPath -AssetName $asset -FilePath $assetPath
        if ($cudartAsset) {
            Verify-Checksum -SumsPath $sumsPath -AssetName $cudartAsset -FilePath $cudartPath
        }
    }

    $stageDir = Join-Path $tmpDir "stage"
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    Expand-Archive -Path $assetPath -DestinationPath $stageDir -Force
    if ($cudartPath) {
        Expand-Archive -Path $cudartPath -DestinationPath $stageDir -Force
    }

    if (Test-Path $InstallDir) {
        Remove-Item -Recurse -Force $InstallDir
    }
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item -Path (Join-Path $stageDir "*") -Destination $InstallDir -Recurse -Force

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $pathEntries = if ($userPath) { $userPath -split ";" } else { @() }
    if ($pathEntries -notcontains $InstallDir) {
        $newPath = if ($userPath) { "$userPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Host ""
        Write-Host "Added $InstallDir to your User PATH. Open a new terminal to use llama-cli / llama-server."
    }

    Write-Host ""
    Write-Host "Installed fast-llama.cpp ($Version) to $InstallDir"
} finally {
    if (Test-Path $tmpDir) {
        Remove-Item -Recurse -Force $tmpDir
    }
}
