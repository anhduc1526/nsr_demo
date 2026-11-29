# Keep this file ASCII-only: Windows PowerShell 5.1 reads BOM-less scripts as ANSI.
param(
    [switch]$Install,
    [switch]$WithModel,
    [int]$Port = 8501,
    [switch]$Headless
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $demoPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $demoPython)) {
        if (Get-Command uv -ErrorAction SilentlyContinue) {
            $basePython = & uv python find 3.12
            if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required. Install it with: uv python install 3.12' }
            & $basePython -m venv .venv
        } else {
            & python -m venv .venv
        }
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. See README.md.' }
        $Install = $true
    }
    # Avoid nested quotes in native arguments; PS 5.1 strips them differently.
    & $demoPython -c 'import importlib.util, sys; sys.exit(not all(map(importlib.util.find_spec, sys.argv[1:])))' streamlit numpy
    if ($LASTEXITCODE -ne 0) { $Install = $true }
    if ($Install -or $WithModel) {
        $demoRequirements = if ($WithModel) { 'requirements-model.txt' } else { 'requirements.txt' }
        & $demoPython -m pip install -r $demoRequirements
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check your connection and retry with -Install.' }
    }
    $demoArguments = @('-m', 'streamlit', 'run', 'app.py', '--server.address', '127.0.0.1', '--server.port', "$Port")
    if ($Headless) { $demoArguments += @('--server.headless', 'true') }
    & $demoPython @demoArguments
} finally {
    Pop-Location
}
