param(
    [string]$Tag = "",
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
if (-not $Python) {
    if (Test-Path -LiteralPath ".venv-benchmark\Scripts\python.exe") {
        $Python = (Resolve-Path -LiteralPath ".venv-benchmark\Scripts\python.exe").Path
    } else {
        $Python = (Get-Command python -ErrorAction Stop).Source
    }
}
& $Python -c "import struct,sys; assert sys.platform == 'win32' and struct.calcsize('P') == 8 and sys.version_info[:2] == (3,12), 'Release builds require Windows x64 Python 3.12'"
if ($LASTEXITCODE) { throw "Unsupported build environment." }
$versionArgs = @("scripts\release.py", "validate")
if ($Tag) { $versionArgs += @("--tag", $Tag) }
& $Python @versionArgs
if ($LASTEXITCODE) { throw "Release version validation failed." }
& $Python -m pip check
if ($LASTEXITCODE) { throw "Release dependencies are inconsistent." }
& $Python -m pytest
if ($LASTEXITCODE) { throw "Tests failed." }

$executable = [IO.Path]::GetFullPath((Join-Path $root "dist\DOSBox Voice\DOSBox Voice.exe"))
$running = @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath -ieq $executable })
foreach ($process in $running) {
    $live = Get-CimInstance Win32_Process -Filter "ProcessId=$($process.ProcessId)"
    if ($live -and $live.ExecutablePath -ieq $executable) {
        Write-Host "Stopping portable instance $($process.ProcessId): $executable"
        Stop-Process -Id $process.ProcessId -ErrorAction Stop
        Wait-Process -Id $process.ProcessId -Timeout 15 -ErrorAction SilentlyContinue
        if (Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue) {
            throw "Portable instance $($process.ProcessId) did not exit; cannot rebuild."
        }
    }
}
$env:DOSBOX_VOICE_BENCHMARK_RUNTIMES = "rumble,moonshine"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& $Python -m PyInstaller --noconfirm --clean --log-level WARN dosbox-voice.spec
if ($LASTEXITCODE) { throw "Portable build failed. Resolve file locks in the existing drop; do not move it." }
$packageArgs = @("scripts\release.py", "package")
if ($Tag) { $packageArgs += @("--tag", $Tag) }
& $Python @packageArgs
if ($LASTEXITCODE) { throw "Release packaging or extracted-app verification failed." }
