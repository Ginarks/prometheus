# Quick setup script for gintools on Windows 10/11 (PowerShell)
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
        & $VenvPy -m pip install "rich>=13.0"
    }
}

$EnvFile = Join-Path $RootDir ".env"
$EnvExample = Join-Path $RootDir ".env.example"
if ((-not (Test-Path $EnvFile)) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
    Write-Host "Created .env from .env.example (edit .env if customizing models or Tor)."
} else {
    Write-Host "Keeping existing .env untouched."
}

Write-Host ""
Write-Host "Detected local runtimes:"
$Llama = Get-Command llama-server -ErrorAction SilentlyContinue
if ($Llama) {
    Write-Host "  - llama-server: $($Llama.Source)"
} else {
    Write-Host "  - llama-server: not on PATH (set GIN_LLAMA_CMD in .env or point GIN_LLAMA_SERVER_URL at Ollama/LM Studio)"
}
$Ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($Ollama) {
    Write-Host "  - ollama: $($Ollama.Source) (set GIN_LLAMA_SERVER_URL=http://127.0.0.1:11434 in .env)"
}

$BinDir = Join-Path $HOME ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$ShimPath = Join-Path $BinDir "gin.cmd"
"@echo off`r`n`"$VenvPy`" `"$RootDir\cli.py`" %*`r`n" | Set-Content -Path $ShimPath -Encoding ASCII

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @()
if ($UserPath) {
    $PathEntries = $UserPath -split ";" | ForEach-Object { $_.Trim() } | Where-Object { $_ }
}
if ($PathEntries -notcontains $BinDir) {
    $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "Added $BinDir to User PATH (open a new terminal to use 'gin' globally)."
}

Write-Host ""
Write-Host "Installed shortcut: $ShimPath"
Write-Host "Setup complete! Launch gintools from any directory with:"
Write-Host "  gin"
