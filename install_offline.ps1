param(
    [string]$PythonCommand = "python",
    [string]$WheelDirectory = "$PSScriptRoot\wheels"
)
$ErrorActionPreference = "Stop"
if (!(Test-Path $WheelDirectory)) {
    throw "No wheels folder found. See README.md for preparing matching Windows/Python wheels."
}
& $PythonCommand -m venv "$PSScriptRoot\.venv"
if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed." }
& "$PSScriptRoot\.venv\Scripts\python.exe" -m pip install --no-index --find-links "$WheelDirectory" -r "$PSScriptRoot\requirements.txt"
if ($LASTEXITCODE -ne 0) { throw "Offline dependency installation failed." }
Write-Host 'Ready. Run .\.venv\Scripts\python.exe .\wafer_insight.py gui'
