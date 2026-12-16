# One-step setup for Windows. Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# It uses the virtual environment's own python.exe, so nothing has to be
# "activated" and the PowerShell execution-policy problem never comes up.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $py = Get-Command py -ErrorAction SilentlyContinue }
if (-not $py) {
    Write-Error 'Python was not found. Install Python 3.12 from python.org (tick "Add python.exe to PATH"), reopen the terminal and rerun.'
}
& $py.Source --version
if ($LASTEXITCODE -ne 0) {
    Write-Error 'That python is only the Microsoft Store stub. Install Python from python.org or run: winget install Python.Python.3.12'
}

if (-not (Test-Path '.venv')) {
    & $py.Source -m venv .venv
}
$venvPy = Join-Path (Get-Location) '.venv\Scripts\python.exe'

& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements.txt
& $venvPy scripts\download_data.py
if ($LASTEXITCODE -ne 0) {
    Write-Error 'The dataset download or its check failed. Read the lines above.'
}

Write-Host ''
Write-Host 'Setup finished. Open the notebook server with:'
Write-Host '  .\.venv\Scripts\python.exe -m jupyter lab'
