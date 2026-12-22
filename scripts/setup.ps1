# Quick setup script for Prometheus / gintools on Windows 10/11 (PowerShell)
param(
    [switch]$Configure,
    [switch]$Defaults,
    [switch]$Refresh,
    [switch]$Models,
    [switch]$Whisper,
    [switch]$Online,
    [switch]$Vault
)
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

function Find-Python311 {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in @("-3.13", "-3.12", "-3.11", "-3")) {
            try {
                $v = & py $ver -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
                if ($v -and ([version]$v -ge [version]"3.11")) {
                    return @{ Exe = "py"; Prefix = @($ver) }
                }
            } catch {}
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $v = & python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
        if ($v -and ([version]$v -ge [version]"3.11")) {
            return @{ Exe = "python"; Prefix = @() }
        }
    }
    throw "Python 3.11+ is required. Install Python 3.11+ from python.org or winget first."
}

$PyInfo = Find-Python311
Write-Host ("Using " + $PyInfo.Exe + " " + ($PyInfo.Prefix -join " "))

$VenvDir = Join-Path $RootDir ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "Creating virtual environment in $VenvDir ..."
    & $PyInfo.Exe @($PyInfo.Prefix + @("-m", "venv", $VenvDir))
}

& $VenvPy -m pip install --upgrade pip | Out-Null
try {
    & $VenvPy -m pip install --no-build-isolation -e . | Out-Null
} catch {
    try {
        & $VenvPy -m pip install -e . | Out-Null
    } catch {
        & $VenvPy -m pip install "rich>=13.0" | Out-Null
    }
}
# cryptography is REQUIRED for AES-256-GCM vaults (the default). Install it
# unconditionally so a succeeded editable install can't leave it missing.
& $VenvPy -m pip install "cryptography>=42.0" | Out-Null

$InitArgs = @()
if ($Configure) { $InitArgs += "--configure" }
elseif ($Defaults) { $InitArgs += "--defaults" }
else { $InitArgs += "--auto" }
if ($Refresh) { $InitArgs += "--refresh" }
& $VenvPy (Join-Path $RootDir "scripts\init_env.py") @InitArgs

if ($Models) { & $VenvPy (Join-Path $RootDir "cli.py") --setup-models }
if ($Whisper) { & $VenvPy (Join-Path $RootDir "cli.py") --setup-whisper }
if ($Online) { & $VenvPy (Join-Path $RootDir "cli.py") --setup-online }
if ($Vault) { & $VenvPy (Join-Path $RootDir "cli.py") --setup-vault }

$BinDir = Join-Path $HOME ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
foreach ($CmdName in @("gin", "prometheus")) {
    $ShimPath = Join-Path $BinDir "$CmdName.cmd"
    "@echo off`r`n`"$VenvPy`" `"$RootDir\cli.py`" %*`r`n" | Set-Content -Path $ShimPath -Encoding ASCII
}

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @()
if ($UserPath) {
    $PathEntries = $UserPath -split ";" | ForEach-Object { $_.Trim() } | Where-Object { $_ }
}
if ($PathEntries -notcontains $BinDir) {
    $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "Added $BinDir to User PATH (open a new terminal to use 'gin' / 'prometheus' globally)."
}

Write-Host ""
& $VenvPy (Join-Path $RootDir "cli.py") --doctor
Write-Host ""
Write-Host "Installed shortcuts: $BinDir\gin.cmd , $BinDir\prometheus.cmd"
Write-Host "Setup complete! Launch from any directory with: gin   (or: prometheus)"
