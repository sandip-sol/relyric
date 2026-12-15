$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Setup command failed: $LASTEXITCODE" } }
py -3.10 -m venv .venv
Check-Exit
& .venv\Scripts\python.exe -m pip install -r requirements.lock
Check-Exit
& .venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
Check-Exit
& .venv\Scripts\relyric.exe doctor
Check-Exit
