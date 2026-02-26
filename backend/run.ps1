param(
  [string]$HostName = "0.0.0.0",
  [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
  throw "Python venv not found at backend/.venv. Create it first and install requirements."
}

& .\.venv\Scripts\python.exe -m uvicorn main:app --host $HostName --port $Port --reload
