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

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][scriptblock]$Command
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $Command 2>&1 | ForEach-Object { "$_" }
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    if ($exitCode -ne 0) {
        if ($output) {
            Write-Host ($output -join "`n")
        }
        throw "$Label failed (exit $exitCode)"
    }
    return $output
}

function Find-Python311 {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in @("-3.14", "-3.13", "-3.12", "-3.11", "-3")) {
            try {
                $v = & py $ver -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
                if ($LASTEXITCODE -eq 0 -and $v -and ([version]$v -ge [version]"3.11")) {
                    return @{ Exe = "py"; Prefix = @($ver) }
                }
            } catch {}
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $v = & python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v -and ([version]$v -ge [version]"3.11")) {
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
    $VenvCmdArgs = $PyInfo.Prefix + @("-m", "venv", $VenvDir)
    Invoke-Native "venv creation" { & $PyInfo.Exe @VenvCmdArgs } | Out-Null
}

# Python 3.12-3.14 venvs omit setuptools/wheel; bootstrap them before editable install.
Invoke-Native "pip and build tooling upgrade" { & $VenvPy -m pip install --upgrade pip "setuptools>=77" wheel } | Out-Null
try {
    Invoke-Native "editable install (--no-build-isolation)" { & $VenvPy -m pip install --no-build-isolation -e . } | Out-Null
} catch {
    Invoke-Native "editable install" { & $VenvPy -m pip install -e . } | Out-Null
}
# cryptography is REQUIRED for AES-256-GCM vaults (the default).
Invoke-Native "cryptography install" { & $VenvPy -m pip install "cryptography>=42.0" } | Out-Null

# Clean, interactive-friendly check for scripts/wizards: streams stdout/stderr live.
function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][scriptblock]$Command
    )
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed (exit $LASTEXITCODE)"
    }
}

$InitArgs = @()
if ($Configure) { $InitArgs += "--configure" }
elseif ($Defaults) { $InitArgs += "--defaults" }
else { $InitArgs += "--auto" }
if ($Refresh) { $InitArgs += "--refresh" }
Invoke-Checked "environment setup (init_env.py)" { & $VenvPy (Join-Path $RootDir "scripts\init_env.py") @InitArgs }

if ($Models) { Invoke-Checked "model setup" { & $VenvPy (Join-Path $RootDir "cli.py") --setup-models } }
if ($Whisper) { Invoke-Checked "whisper setup" { & $VenvPy (Join-Path $RootDir "cli.py") --setup-whisper } }
if ($Online) { Invoke-Checked "online setup" { & $VenvPy (Join-Path $RootDir "cli.py") --setup-online } }
if ($Vault) { Invoke-Checked "vault setup" { & $VenvPy (Join-Path $RootDir "cli.py") --setup-vault } }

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
if ($LASTEXITCODE -ne 0) {
    throw "Preflight diagnostics (--doctor) failed (exit $LASTEXITCODE)"
}
Write-Host ""
if (Get-Alias gin -ErrorAction SilentlyContinue) {
    Write-Warning "PowerShell's built-in 'gin' alias (Get-ComputerInfo) shadows gin.cmd in PowerShell."
    Write-Host "  Use 'prometheus', run 'gin.cmd', or add the one-line fix to your PowerShell profile:"
    Write-Host '  Add-Content $PROFILE "Remove-Item Alias:gin -Force -ErrorAction SilentlyContinue"'
    Write-Host ""
}
Write-Host "Installed shortcuts: $BinDir\gin.cmd , $BinDir\prometheus.cmd"
Write-Host "Setup complete! Launch from any directory with: prometheus   (or: gin)"
