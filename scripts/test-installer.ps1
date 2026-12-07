param(
    [Parameter(Mandatory = $true)][string]$Setup,
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
# Install only on a disposable CI runner, never over a developer's installation.
if ($env:GITHUB_ACTIONS -ne "true" -or $env:RUNNER_ENVIRONMENT -ne "github-hosted") {
    throw "Installer lifecycle verification requires a disposable GitHub-hosted runner."
}
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$Setup = (Resolve-Path -LiteralPath $Setup).Path
$app = Join-Path $env:LOCALAPPDATA "Programs\DOSBox Voice"
$group = Join-Path ([Environment]::GetFolderPath("Programs")) "DOSBox Voice"
$desktop = Join-Path ([Environment]::GetFolderPath("DesktopDirectory")) "DOSBox Voice.lnk"
$registry = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{B5D66F6D-7A2B-4C46-8EF6-62853DAAC4B5}_is1"
if ((Test-Path -LiteralPath $app) -or (Test-Path -LiteralPath $group) -or
    (Test-Path -LiteralPath $desktop) -or (Test-Path -LiteralPath $registry)) {
    throw "Installer verification requires a clean runner without an existing DOSBox Voice installation."
}
$sentinels = @(
    (Join-Path $env:APPDATA "dosbox-voice\installer-test.txt"),
    (Join-Path $env:LOCALAPPDATA "dosbox-voice\failure-recordings\installer-test.txt"),
    (Join-Path $env:LOCALAPPDATA "dosbox-voice\benchmarks\installer-test.txt")
)
foreach ($path in $sentinels) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $path) | Out-Null
    Set-Content -LiteralPath $path -Value "preserve user data"
}
function Assert-UserData {
    foreach ($path in $sentinels) {
        if (-not (Test-Path -LiteralPath $path) -or
            (Get-Content -LiteralPath $path -Raw).Trim() -ne "preserve user data") {
            throw "Installer changed user data: $path"
        }
    }
}
foreach ($pass in 1..2) {
    $process = Start-Process -FilePath $Setup -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/TASKS=desktopicon" -Wait -PassThru
    if ($process.ExitCode -ne 0) { throw "Installer failed with exit code $($process.ExitCode)." }
    if ((Get-ItemProperty -LiteralPath $registry).DisplayVersion -ne $Version) {
        throw "Installed version does not match the release."
    }
    $shell = New-Object -ComObject WScript.Shell
    foreach ($shortcut in @((Join-Path $group "DOSBox Voice.lnk"), $desktop)) {
        if (-not (Test-Path -LiteralPath $shortcut)) { throw "Missing shortcut: $shortcut" }
        $link = $shell.CreateShortcut($shortcut)
        if ($link.TargetPath -ine (Join-Path $app "DOSBox Voice.exe") -or $link.WorkingDirectory -ine $app) {
            throw "Shortcut does not target the stable installed location: $shortcut"
        }
    }
    & $Python -c "import sys; from pathlib import Path; from scripts.release import smoke; smoke(Path(sys.argv[1]), sys.argv[2])" $app $Version
    if ($LASTEXITCODE) { throw "Installed application smoke checks failed." }
    Assert-UserData
}
$process = Start-Process -FilePath (Join-Path $app "unins000.exe") -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART" -Wait -PassThru
if ($process.ExitCode -ne 0) { throw "Uninstaller failed with exit code $($process.ExitCode)." }
if ((Test-Path -LiteralPath (Join-Path $app "DOSBox Voice.exe")) -or
    (Test-Path -LiteralPath $group) -or (Test-Path -LiteralPath $desktop) -or
    (Test-Path -LiteralPath $registry)) {
    throw "Uninstaller left application files, shortcuts, or registration."
}
Assert-UserData
foreach ($path in $sentinels) { Remove-Item -LiteralPath $path }
Write-Host "Verified stable installation, shortcuts, reinstall, and user-data retention."
