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
$diagnostics = Join-Path (Get-Location).Path "build\installer-test"
New-Item -ItemType Directory -Force -Path $diagnostics | Out-Null
function Invoke-InstallerProcess {
    param(
        [string]$Phase,
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$LogPath,
        [ValidateRange(1, 3600)][int]$TimeoutSeconds = 300
    )
    Write-Host "[$(Get-Date -Format o)] Starting $Phase (timeout ${TimeoutSeconds}s). Log: $LogPath"
    $process = New-Object Diagnostics.Process
    $process.StartInfo.FileName = $FilePath
    $process.StartInfo.Arguments = $Arguments -join " "
    # ShellExecute can block before returning a PID, outside the bounded wait.
    $process.StartInfo.UseShellExecute = $false
    $process.StartInfo.CreateNoWindow = $true
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $started = $false
    try {
        $started = $process.Start()
        if (-not $started) { throw "Cannot start $Phase." }
        Write-Host "[$(Get-Date -Format o)] Started $Phase (PID $($process.Id))."
        while (-not $process.HasExited) {
            $remaining = $TimeoutSeconds * 1000 - $timer.ElapsedMilliseconds
            if ($remaining -le 0) {
                throw "$Phase timed out after ${TimeoutSeconds}s (PID $($process.Id))."
            }
            if (-not $process.WaitForExit([int][Math]::Min(15000, $remaining))) {
                Write-Host "[$(Get-Date -Format o)] Waiting for $Phase (PID $($process.Id), $([int]$timer.Elapsed.TotalSeconds)s elapsed)."
            }
        }
        if ($process.ExitCode -ne 0) {
            throw "$Phase failed with exit code $($process.ExitCode)."
        }
        Write-Host "[$(Get-Date -Format o)] Completed $Phase in $([int]$timer.Elapsed.TotalSeconds)s."
    } catch {
        if ($started -and -not $process.HasExited) {
            Stop-Process -Id $process.Id -ErrorAction Stop
            if (-not $process.WaitForExit(15000)) {
                throw "$Phase timed out and PID $($process.Id) did not exit after termination. Log: $LogPath"
            }
        }
        if (Test-Path -LiteralPath $LogPath) {
            Write-Host "Last 60 lines of ${LogPath}:"
            Get-Content -LiteralPath $LogPath -Tail 60 | Out-Host
        }
        throw
    } finally {
        $process.Dispose()
    }
}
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
    $phase = if ($pass -eq 1) { "initial installation" } else { "reinstall/upgrade" }
    $log = Join-Path $diagnostics "install-$pass.log"
    Invoke-InstallerProcess -Phase $phase -FilePath $Setup -LogPath $log -Arguments @(
        "/SP-", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/TASKS=desktopicon", "/LOG=`"$log`""
    )
    Write-Host "[$(Get-Date -Format o)] Checking installed version and shortcuts after $phase."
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
    Write-Host "[$(Get-Date -Format o)] Starting installed offline smoke checks after $phase."
    & $Python -u -c "import sys; from pathlib import Path; from scripts.release import smoke; smoke(Path(sys.argv[1]), sys.argv[2])" $app $Version
    if ($LASTEXITCODE) { throw "Installed application smoke checks failed." }
    Assert-UserData
    Write-Host "[$(Get-Date -Format o)] Completed installed checks and user-data verification after $phase."
}
$log = Join-Path $diagnostics "uninstall.log"
Invoke-InstallerProcess -Phase "uninstallation" -FilePath (Join-Path $app "unins000.exe") -LogPath $log -Arguments @(
    "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/LOG=`"$log`""
)
Write-Host "[$(Get-Date -Format o)] Checking application removal and user-data retention."
if ((Test-Path -LiteralPath (Join-Path $app "DOSBox Voice.exe")) -or
    (Test-Path -LiteralPath $group) -or (Test-Path -LiteralPath $desktop) -or
    (Test-Path -LiteralPath $registry)) {
    throw "Uninstaller left application files, shortcuts, or registration."
}
Assert-UserData
foreach ($path in $sentinels) { Remove-Item -LiteralPath $path }
Write-Host "Verified stable installation, shortcuts, reinstall, and user-data retention."
