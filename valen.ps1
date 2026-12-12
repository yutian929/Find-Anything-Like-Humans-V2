# Run data commands from the checkout without changing the active environment.
$ErrorActionPreference = 'Stop'
$runtime = Join-Path $HOME '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$venv = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$exe = 'python'
if ($env:VALEN_PYTHON) {
    $exe = $env:VALEN_PYTHON
} elseif ($args[0] -notin @('train', 'merge')) {
    if (Test-Path -LiteralPath $venv) { $exe = $venv }
    elseif (Test-Path -LiteralPath $runtime) { $exe = $runtime }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $work = if ($env:VALEN_WORK) { $env:VALEN_WORK } else { 'outputs/valen-scene' }
    & $exe -B -X utf8 -m falhv2.valen_scene --work $work @args
    if ($LASTEXITCODE -ne 0) { throw "valen_scene exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
