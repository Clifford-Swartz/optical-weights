<#
.SYNOPSIS
  Overnight driver (PowerShell / Task Scheduler): run the owc sweep queue for at most -MaxHours hours, then
  write the morning report.

.DESCRIPTION
  1. python -m owc.queue run --max-hours H --no-report   pending sweeps in configs\queue\ (lexicographic);
                                                          no new run starts after H hours
  2. python -m owc.report                                 reports\<YYYY-MM-DD>_summary.md (+ csv, png)
  Both run inside WSL (Ubuntu-24.04, venv /root/venvs/owc) through scripts\wsl.ps1. Output is shown and
  appended (UTF-8) to runs\overnight_<timestamp>.log. Interrupting is safe: the next run resumes.

  Registering a nightly Windows Task Scheduler job. This script does NOT register anything; run these lines
  once, by hand, in a PowerShell window of your own account:

    $repo = "C:\Users\Black Mamba\Desktop\Projects\Light\optical-weights"
    $action = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $repo `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$repo\scripts\overnight.ps1`" -MaxHours 7.5"
    $trigger = New-ScheduledTaskTrigger -Daily -At 11:00PM
    $settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Hours 9)
    Register-ScheduledTask -TaskName "owc-overnight" -Action $action -Trigger $trigger -Settings $settings `
        -Description "optical-weights: overnight sweep queue + morning report"

  Inspect / start now / remove:
    Get-ScheduledTask -TaskName owc-overnight | Get-ScheduledTaskInfo
    Start-ScheduledTask -TaskName owc-overnight
    Unregister-ScheduledTask -TaskName owc-overnight -Confirm:$false

  Notes. Register it under your own account ("Run only when user is logged on", the default without
  -User/-Password): WSL distributions belong to a Windows user, and a task running as SYSTEM or another account
  does not see Ubuntu-24.04. -WakeToRun needs wake timers enabled in the power plan. Pick -MaxHours so the
  last run started still ends before you need the GPU (the longest single runs are ~1 h, see the
  configs\*.yaml headers).

.PARAMETER MaxHours
  Do not start new runs after this many hours (default 8).

.EXAMPLE
  .\scripts\overnight.ps1 -MaxHours 6
#>
param([double]$MaxHours = 8)

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8      # WSL writes UTF-8
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Force -Path (Join-Path $repo "runs") | Out-Null
$log = Join-Path $repo ("runs\overnight_{0:yyyyMMdd_HHmmss}.log" -f (Get-Date))
$wsl = Join-Path $PSScriptRoot "wsl.ps1"
$hours = $MaxHours.ToString([System.Globalization.CultureInfo]::InvariantCulture)

function Write-Log([string]$Message) {
    $line = "[overnight] {0:s} {1}" -f (Get-Date), $Message
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

function Invoke-InWsl([string]$Command) {
    # stderr is merged inside WSL, so PowerShell 5.1 never wraps it into error records
    & $wsl bash -c "$Command 2>&1" | ForEach-Object {
        Write-Host $_
        Add-Content -LiteralPath $log -Value $_ -Encoding UTF8
    }
    return $LASTEXITCODE
}

Write-Log "start: queue for at most $hours h"
$queueRc = Invoke-InWsl "python -m owc.queue run --max-hours $hours --no-report"
$reportRc = Invoke-InWsl "python -m owc.report"
Write-Log "done: queue exit $queueRc, report exit $reportRc"
if ($queueRc -ne 0) { exit $queueRc }
exit $reportRc
