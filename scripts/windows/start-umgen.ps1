# Starts umgen on Windows and opens its page in your browser.
#
# umgen's physics engine, MatterSim, is published for Linux and Mac only, so on Windows umgen runs inside
# Windows' own Linux (WSL, the Windows Subsystem for Linux, with Ubuntu). Everything else happens in your
# normal browser. The first start installs what is missing; later starts take a few seconds.
#
# Where things go: the Python environment and the downloaded databases live inside Ubuntu (~/.umgen), which
# keeps them fast; the runs are written to the "results" folder next to this script, so you can open them
# from Windows.

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

function Say([string]$Text) { Write-Host ""; Write-Host "== $Text" -ForegroundColor Cyan }

function Get-Distros {
    try {
        $raw = & wsl.exe --list --quiet 2>$null
    } catch {
        return @()
    }
    if ($LASTEXITCODE -ne 0) { return @() }
    # wsl.exe writes UTF-16; PowerShell reads it with a NUL after every letter
    return @($raw | ForEach-Object { ($_ -replace "`0", "").Trim() } | Where-Object { $_ })
}

Say "Starting umgen from $Repo"

$distro = Get-Distros | Where-Object { $_ -like "Ubuntu*" } | Select-Object -First 1
if (-not $distro) {
    Say "umgen needs Linux, which Windows can add for you"
    Write-Host "MatterSim, the physics engine umgen relies on, only exists for Linux and Mac."
    Write-Host "Windows can run Linux next to itself: the Windows Subsystem for Linux, from Microsoft."
    Write-Host "Installing it asks for administrator permission, downloads about 1 GB, and needs a restart."
    Write-Host ""
    $answer = Read-Host "Install it now? Type y and press Enter (anything else cancels)"
    if ($answer -notmatch '^[yY]') {
        Write-Host "Nothing was installed. Another way to use umgen, with nothing to install: open the"
        Write-Host "project on GitHub and choose Code > Codespaces (see the README)."
        exit 1
    }
    Start-Process -FilePath "wsl.exe" -ArgumentList "--install", "-d", "Ubuntu" -Verb RunAs -Wait
    Write-Host ""
    Write-Host "When the installation window has finished:"
    Write-Host "  1. If Ubuntu asks for a user name and password, choose any (they are only for Linux)."
    Write-Host "  2. Restart Windows if it asks you to."
    Write-Host "  3. Double-click 'Start umgen (Windows)' again."
    exit 0
}

Say "Using $distro (Windows Subsystem for Linux)"
$winPath = $Repo -replace '\\', '/'
$linuxRepo = (& wsl.exe -d $distro -e wslpath -a $winPath | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxRepo) {
    Write-Host "Could not find this folder from Linux ($winPath)." -ForegroundColor Red
    exit 1
}
if ($linuxRepo.Contains("'")) {
    Write-Host "Please move this folder to a path without an apostrophe (') and start again." -ForegroundColor Red
    exit 1
}

Say "Installing or checking umgen inside Linux (the first time takes about 10 minutes)"
Write-Host "Keep this window open while you use the page. To stop umgen, press Ctrl+C here or close the window."
# No double quotes inside: Windows PowerShell 5.1 does not escape them when it passes arguments to wsl.exe.
$command = "cd '$linuxRepo' && UMGEN_VENV=`$HOME/.umgen/venv bash scripts/setup.sh && " +
           "exec `$HOME/.umgen/venv/bin/umgen --cache-dir `$HOME/.umgen/cache serve --results '$linuxRepo/results' --open"
& wsl.exe -d $distro -e bash -lc $command
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "umgen stopped with an error (code $LASTEXITCODE). The lines above say why." -ForegroundColor Red
    exit $LASTEXITCODE
}
