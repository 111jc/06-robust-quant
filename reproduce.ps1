param(
    [ValidateSet('run','verify','tables','proof')][string]$Mode='run',
    [ValidateSet('pilot','confirmatory')][string]$Profile='pilot'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    $env:UV_LINK_MODE = 'copy'
    if (-not (Test-Path '.venv/Scripts/python.exe')) {
        uv venv --python 3.13.13 --seed .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed' }
    }
    uv pip install --python .venv/Scripts/python.exe -r requirements.lock
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    if ($Mode -eq 'proof') {
        & .venv/Scripts/python.exe scripts/setup.py
        if ($LASTEXITCODE -ne 0) { throw 'Toolchain setup failed' }
        & ./scripts/prove.ps1
    } else {
        & .venv/Scripts/python.exe scripts/workflow.py $Mode $Profile
        if ($LASTEXITCODE -ne 0) { throw "Experiment stage failed ($Mode, $Profile)" }
        if ($Mode -eq 'run') { & ./scripts/prove.ps1 }
    }
} finally { Pop-Location }
